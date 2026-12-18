"""Classic FJSP dispatching rules over valid action-mask entries."""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from envs.batched_fjsp_env import BatchedFJSPEnv, compute_earliest_insertion_batch

# (minimize?, scorer name)
RuleSpec = Tuple[bool, str]

OPERATION_PRIMARY_RULES: Tuple[str, ...] = (
    "MWKR",
    "LWKR",
    "MOR",
    "LOR",
    "CP",
    "FIFO",
    "MFE",
    "LFE",
)

PAIR_RULES: Tuple[str, ...] = (
    "SPT",
    "LPT",
    "ECT",
    "EST_GAP",
    "LWQM",
    "SQ",
    "CR_ECT",
)

RULES: Dict[str, RuleSpec] = {
    "SPT": (True, "proc"),
    "LPT": (False, "proc"),
    "MWKR": (False, "work"),
    "LWKR": (True, "work"),
    "MOR": (False, "ops"),
    "LOR": (True, "ops"),
    "CP": (False, "cp"),
    "FIFO": (True, "fifo"),
    "MFE": (False, "flex"),
    "LFE": (True, "flex"),
    "SQ": (True, "queue"),
    "LWQM": (True, "workload"),
    "ECT": (True, "ect"),
    "EST_GAP": (True, "est_gap"),
    "CR_ECT": (False, "cr_ect"),
}


def _narrow_min(mask: torch.Tensor, values: torch.Tensor, tol: float) -> torch.Tensor:
    """Keep entries in ``mask`` within ``tol`` of the per-env minimum."""
    inf_t = torch.full_like(values, float("inf"))
    masked = torch.where(mask, values, inf_t)
    best = masked.reshape(values.size(0), -1).min(dim=1).values.view(-1, 1, 1)
    return mask & (values <= best + tol)


def _narrow_max(mask: torch.Tensor, values: torch.Tensor, tol: float) -> torch.Tensor:
    """Keep entries in ``mask`` within ``tol`` of the per-env maximum."""
    ninf_t = torch.full_like(values, float("-inf"))
    masked = torch.where(mask, values, ninf_t)
    best = masked.reshape(values.size(0), -1).max(dim=1).values.view(-1, 1, 1)
    return mask & (values >= best - tol)


def _first_flat_index(cand_mn: torch.Tensor) -> torch.Tensor:
    """Deterministically pick lowest flat action ``m * N + op`` among True entries."""
    bsz, n_mach, n_ops = cand_mn.shape
    n_act = n_mach * n_ops
    flat_cand = cand_mn.reshape(bsz, n_act)
    flat_idx = torch.arange(n_act, device=cand_mn.device, dtype=torch.int64).unsqueeze(0)
    return torch.where(flat_cand, flat_idx, n_act).argmin(dim=1)


def select_heuristic_actions_batched(
    env: BatchedFJSPEnv,
    rule: str,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Pick one valid flat action per env in ``BatchedFJSPEnv``.

    Operation-primary rules (``MWKR``, ``LWKR``, ``MOR``, ``LOR``, ``CP``,
    ``FIFO``, ``MFE``, ``LFE``) are two-stage: they rank ready operations
    first and break ties among eligible machines by minimum gap-inserted
    earliest completion time ``E_{i,m}``, then minimum machine load, then
    lowest flat action index ``machine * n_operations + operation``.
    """
    key = rule.upper()
    if key not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from {sorted(RULES)}")

    minimize, kind = RULES[key]
    bsz = env.n_envs
    n_mach = env.n_machines
    n_ops = env.n_operations
    dev = env.device
    dtype = env._sched_dtype
    tol = float(env._tol)

    ready = env.ready_ops_mask()  # (B, N)
    # valid_mn: (B, M, N) matching flat layout m * N + op
    cand = (env.elig_mask & ready.unsqueeze(-1)).transpose(1, 2)
    if validate and not bool(torch.all(cand.any(dim=(1, 2)))):
        raise ValueError("empty action mask")

    proc_mn = env.proc_times.transpose(1, 2)  # (B, M, N)
    est_mn = env.op_est.unsqueeze(1).expand(bsz, n_mach, n_ops)
    ms_exp = env.mach_start.unsqueeze(2).expand(bsz, n_mach, n_ops, n_ops)
    me_exp = env.mach_end.unsqueeze(2).expand(bsz, n_mach, n_ops, n_ops)
    mc_exp = env.mach_count.unsqueeze(2).expand(bsz, n_mach, n_ops)
    start_mn, _, _ = compute_earliest_insertion_batch(
        ms_exp, me_exp, mc_exp, est_mn, proc_mn, tol=tol
    )
    ect_mn = start_mn + proc_mn
    mach_load_mn = env.mach_load.unsqueeze(-1).expand(bsz, n_mach, n_ops)

    if kind == "proc":
        cand = _narrow_min(cand, proc_mn, tol) if minimize else _narrow_max(cand, proc_mn, tol)
        cand = _narrow_min(cand, ect_mn, tol)
        cand = _narrow_min(cand, mach_load_mn, tol)
        return _first_flat_index(cand)

    if kind == "ect":
        cand = _narrow_min(cand, ect_mn, tol)
        cand = _narrow_min(cand, proc_mn, tol)
        cand = _narrow_min(cand, mach_load_mn, tol)
        return _first_flat_index(cand)

    if kind == "est_gap":
        is_hole = (
            cand
            & (ect_mn <= env.mach_free.unsqueeze(-1) + tol)
            & (env.mach_count.unsqueeze(-1) > 0)
        )
        has_hole = is_hole.any(dim=(1, 2), keepdim=True)
        cand = torch.where(has_hole, is_hole, cand)
        cand = _narrow_min(cand, start_mn, tol)
        cand = _narrow_min(cand, ect_mn, tol)
        cand = _narrow_min(cand, mach_load_mn, tol)
        return _first_flat_index(cand)

    if kind == "workload":
        cand = _narrow_min(cand, mach_load_mn, tol)
        cand = _narrow_min(cand, ect_mn, tol)
        return _first_flat_index(cand)

    if kind == "queue":
        q_mn = env.mach_count.to(dtype).unsqueeze(-1).expand(bsz, n_mach, n_ops)
        cand = _narrow_min(cand, q_mn, tol=0.0)
        cand = _narrow_min(cand, ect_mn, tol)
        cand = _narrow_min(cand, mach_load_mn, tol)
        return _first_flat_index(cand)

    if kind == "cr_ect":
        cr_ect = env.cp_min.unsqueeze(1).expand(bsz, n_mach, n_ops) - ect_mn
        cand = _narrow_max(cand, cr_ect, tol)
        cand = _narrow_min(cand, ect_mn, tol)
        cand = _narrow_min(cand, mach_load_mn, tol)
        return _first_flat_index(cand)

    # Two-stage operation-primary rules
    if kind == "work":
        unsched = (~env.scheduled).to(dtype)
        job_work = torch.zeros((bsz, env.n_jobs), dtype=dtype, device=dev)
        job_work.scatter_add_(1, env.job_id, env.p_min * unsched)
        op_scores = job_work.gather(1, env.job_id).unsqueeze(1).expand(bsz, n_mach, n_ops)
        cand = _narrow_max(cand, op_scores, tol) if not minimize else _narrow_min(cand, op_scores, tol)
    elif kind == "ops":
        unsched = (~env.scheduled).to(dtype)
        job_ops = torch.zeros((bsz, env.n_jobs), dtype=dtype, device=dev)
        job_ops.scatter_add_(1, env.job_id, unsched)
        op_scores = job_ops.gather(1, env.job_id).unsqueeze(1).expand(bsz, n_mach, n_ops)
        cand = _narrow_max(cand, op_scores, tol) if not minimize else _narrow_min(cand, op_scores, tol)
    elif kind == "cp":
        op_scores = env.cp_min.unsqueeze(1).expand(bsz, n_mach, n_ops)
        cand = _narrow_max(cand, op_scores, tol)
    elif kind == "fifo":
        cand = _narrow_min(cand, est_mn, tol)
        op_idx = env._op_arange.to(dtype).view(1, 1, n_ops).expand(bsz, n_mach, n_ops)
        cand = _narrow_min(cand, op_idx, tol=0.0)
    elif kind == "flex":
        flex = env.elig_mask.sum(dim=2).to(dtype).unsqueeze(1).expand(bsz, n_mach, n_ops)
        cand = _narrow_max(cand, flex, tol) if not minimize else _narrow_min(cand, flex, tol)
    else:
        raise ValueError(f"unknown score kind: {kind}")

    # Stage 2: break ties among eligible machines by min gap-inserted ECT, then load, then flat index.
    cand = _narrow_min(cand, ect_mn, tol)
    cand = _narrow_min(cand, mach_load_mn, tol)
    return _first_flat_index(cand)


__all__ = [
    "OPERATION_PRIMARY_RULES",
    "PAIR_RULES",
    "RULES",
    "select_heuristic_actions_batched",
]
