"""Eval-only dynamic machine FJSP benchmark via piecewise-static epoch commitment.

Zero edits to static core modules. All machine dropouts, joins, and recoveries
are modeled as physical wall-clock checkpoints 0 = t_0 < t_1 < ... < t_K over
Committed-Prefix State (full N ops with committed ops pre-marked scheduled and
mach_load = remaining busy time) sliced strictly to active machine columns.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import math
import time
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from config import EnvConfig
from envs.batched_fjsp_env import BatchedFJSPEnv, BatchedObs
from envs.instance_gen import StaticInstanceData, generate_instance
from heuristics.dispatch_rules import select_heuristic_actions_batched
from models.actor_critic import FJSPActorCritic

REGIMES: Tuple[str, ...] = (
    "static_control",
    "perm_dropout",
    "unanticipated_join",
    "temp_outage",
    "mixed_churn",
)

_EVENT_GROUP_TOL = 1e-9
_COMMIT_TOL = 1e-12
_REGIME_JOIN_SALT: Dict[str, int] = {
    "unanticipated_join": 7919,
    "mixed_churn": 104729,
}
_REGIME_EVENT_SALT: Dict[str, int] = {
    "perm_dropout": 1009,
    "unanticipated_join": 2017,
    "temp_outage": 3023,
    "mixed_churn": 4049,
}


class InProgressPolicy(str, Enum):
    """How to handle operations running on a machine transitioning DOWN at t_{k+1}."""

    PREEMPT_RESTART = "PREEMPT_RESTART"
    FINISH_IN_PROGRESS = "FINISH_IN_PROGRESS"


@dataclass(frozen=True)
class MachineEvent:
    """Single machine availability transition at physical wall-clock time."""

    timestamp: float
    machine_id: int
    kind: Literal["DOWN", "UP"]


@dataclass(frozen=True)
class DynamicScenario:
    """Deterministic dynamic machine benchmark scenario for one instance seed."""

    base_instance: StaticInstanceData
    initial_active_machines: Tuple[int, ...]
    events: Tuple[MachineEvent, ...]
    c_ref: float
    regime: str = "custom"


@dataclass(frozen=True)
class DynamicScheduleResult:
    """Global realized schedule produced by rolling piecewise-static epochs."""

    makespan: float
    op_machine: Tuple[int, ...]
    op_start: Tuple[float, ...]
    op_end: Tuple[float, ...]
    n_epochs: int
    n_preemptions: int
    n_starvation_fast_forwards: int
    solve_time_s: float


def _sort_events(events: Sequence[MachineEvent]) -> Tuple[MachineEvent, ...]:
    return tuple(
        sorted(
            events,
            key=lambda e: (float(e.timestamp), int(e.machine_id), 0 if e.kind == "DOWN" else 1),
        )
    )


def _group_events_by_time(
    events: Sequence[MachineEvent],
    *,
    tol: float = _EVENT_GROUP_TOL,
) -> List[Tuple[float, List[MachineEvent]]]:
    """Group sorted events whose timestamps lie within ``tol`` of the group anchor."""
    groups: List[Tuple[float, List[MachineEvent]]] = []
    for ev in _sort_events(events):
        ts = float(ev.timestamp)
        if not groups or ts - groups[-1][0] > tol:
            groups.append((ts, [ev]))
        else:
            groups[-1][1].append(ev)
    return groups


def build_epoch_static_instance(
    base_inst: StaticInstanceData,
    active_machines: Sequence[int],
    *,
    fallback_inst: Optional[StaticInstanceData] = None,
    stale_stats: bool = False,
) -> StaticInstanceData:
    """Slice ``base_inst`` strictly to ``active_machines`` and refresh per-op stats.

    When an operation has zero eligible machines in ``active_machines`` (either
    already committed or temporarily starved during an outage), ``elig_mask``
    stays all-False and ``elig_frac`` is 0.0, while ``p_min``/``p_mean``/``p_std``
    fall back to ``fallback_inst`` (or ``base_inst``) so ``p_bar``, ``cp_min``,
    ``cp_mean``, and ``dist_pmin`` remain strictly finite.
    """
    active = tuple(int(m) for m in active_machines)
    n_ops = int(base_inst.n_operations)
    m_active = len(active)

    if (
        not stale_stats
        and m_active == int(base_inst.n_machines)
        and active == tuple(range(int(base_inst.n_machines)))
    ):
        return base_inst

    ref_inst = fallback_inst if fallback_inst is not None else base_inst
    idx = np.asarray(active, dtype=np.int64)
    if m_active == 0:
        proc_s = np.zeros((n_ops, 0), dtype=np.float64)
        elig_s = np.zeros((n_ops, 0), dtype=bool)
        eff_s = np.zeros((n_ops, 0), dtype=np.float32)
    else:
        proc_s = np.ascontiguousarray(base_inst.proc_times[:, idx], dtype=np.float64)
        elig_s = np.ascontiguousarray(base_inst.elig_mask[:, idx], dtype=bool)
        eff_s = np.ascontiguousarray(base_inst.efficiency[:, idx], dtype=np.float32)

    if stale_stats and fallback_inst is not None:
        return StaticInstanceData(
            seed=int(base_inst.seed),
            n_operations=n_ops,
            n_machines=m_active,
            n_jobs=int(base_inst.n_jobs),
            time_step=float(base_inst.time_step),
            base_times=base_inst.base_times,
            efficiency=eff_s,
            proc_times=proc_s,
            elig_mask=elig_s,
            adj_pred=base_inst.adj_pred,
            dep_type=base_inst.dep_type,
            job_id=base_inst.job_id,
            same_job=base_inst.same_job,
            job_sequences=base_inst.job_sequences,
            precedences=base_inst.precedences,
            topo_order=base_inst.topo_order,
            p_min=fallback_inst.p_min,
            p_mean=fallback_inst.p_mean,
            p_std=fallback_inst.p_std,
            p_bar=float(fallback_inst.p_bar),
            cp_min=fallback_inst.cp_min,
            cp_mean=fallback_inst.cp_mean,
            in_deg=base_inst.in_deg,
            in_deg_by_type=base_inst.in_deg_by_type,
            out_deg=base_inst.out_deg,
            elig_frac=fallback_inst.elig_frac,
            dist_pmin=fallback_inst.dist_pmin,
            o2o_rel_id=base_inst.o2o_rel_id,
        )

    if m_active == 0:
        elig_count = np.zeros(n_ops, dtype=np.float64)
        has_any = np.zeros(n_ops, dtype=bool)
        p_min = ref_inst.p_min.copy()
        p_mean = ref_inst.p_mean.copy()
        p_std = ref_inst.p_std.copy()
        elig_frac = np.zeros(n_ops, dtype=np.float32)
    else:
        elig_count = elig_s.sum(axis=1).astype(np.float64)
        has_any = elig_count > 0.0
        p_masked_inf = np.where(elig_s, proc_s, np.inf)
        p_min_raw = np.min(p_masked_inf, axis=1)
        p_sum = np.where(elig_s, proc_s, 0.0).sum(axis=1)
        p_mean_raw = p_sum / np.maximum(elig_count, 1.0)
        diff_sq = np.where(elig_s, (proc_s - p_mean_raw[:, None]) ** 2, 0.0)
        p_std_raw = np.sqrt(diff_sq.sum(axis=1) / np.maximum(elig_count, 1.0))

        p_min = np.where(has_any, p_min_raw, ref_inst.p_min)
        p_mean = np.where(has_any, p_mean_raw, ref_inst.p_mean)
        p_std = np.where(has_any, p_std_raw, ref_inst.p_std)
        elig_frac = (elig_count / float(max(m_active, 1))).astype(np.float32)

    p_bar = max(float(p_min.mean()) if n_ops > 0 else 1.0, 1e-6)

    # Recompute reverse-topological critical paths and all-pairs dist_pmin
    preds: List[List[int]] = [[] for _ in range(n_ops)]
    succs: List[List[int]] = [[] for _ in range(n_ops)]
    for u, v in base_inst.precedences:
        preds[v].append(u)
        succs[u].append(v)

    topo = base_inst.topo_order.tolist()
    cp_min = p_min.copy()
    cp_mean = p_mean.copy()
    for u in reversed(topo):
        s_list = succs[u]
        if s_list:
            cp_min[u] = p_min[u] + float(cp_min[s_list].max())
            cp_mean[u] = p_mean[u] + float(cp_mean[s_list].max())

    dist_pmin = np.full((n_ops, n_ops), -np.inf, dtype=np.float64)
    np.fill_diagonal(dist_pmin, 0.0)
    for v in topo:
        p_list = preds[v]
        if p_list:
            cand = dist_pmin[:, p_list] + p_min[p_list][None, :]
            dist_pmin[:, v] = np.maximum(dist_pmin[:, v], cand.max(axis=1))

    return StaticInstanceData(
        seed=int(base_inst.seed),
        n_operations=n_ops,
        n_machines=m_active,
        n_jobs=int(base_inst.n_jobs),
        time_step=float(base_inst.time_step),
        base_times=base_inst.base_times,
        efficiency=eff_s,
        proc_times=proc_s,
        elig_mask=elig_s,
        adj_pred=base_inst.adj_pred,
        dep_type=base_inst.dep_type,
        job_id=base_inst.job_id,
        same_job=base_inst.same_job,
        job_sequences=base_inst.job_sequences,
        precedences=base_inst.precedences,
        topo_order=base_inst.topo_order,
        p_min=p_min,
        p_mean=p_mean,
        p_std=p_std,
        p_bar=p_bar,
        cp_min=cp_min,
        cp_mean=cp_mean,
        in_deg=base_inst.in_deg,
        in_deg_by_type=base_inst.in_deg_by_type,
        out_deg=base_inst.out_deg,
        elig_frac=elig_frac,
        dist_pmin=dist_pmin,
        o2o_rel_id=base_inst.o2o_rel_id,
    )


def _append_join_machines(
    init_inst: StaticInstanceData,
    env_cfg: EnvConfig,
    n_join: int,
    seed: int,
    salt: int,
) -> StaticInstanceData:
    """Append ``n_join`` machine columns to ``init_inst`` without altering cols 0..M_init-1."""
    if n_join <= 0:
        return init_inst
    n_ops = int(init_inst.n_operations)
    m_total = int(init_inst.n_machines) + int(n_join)
    join_seed = (int(seed) * 1000003 + int(salt)) & 0x7FFFFFFF
    rng = torch.Generator(device="cpu")
    rng.manual_seed(join_seed)

    keep_prob = 1.0 - float(env_cfg.connection_drop_prob)
    join_elig = torch.rand((n_ops, n_join), generator=rng, device="cpu") < keep_prob
    # Guarantee each join machine serves at least one op so joins are meaningful
    for j in range(n_join):
        if not bool(join_elig[:, j].any().item()):
            op_pick = int(torch.randint(0, n_ops, (1,), generator=rng).item())
            join_elig[op_pick, j] = True

    join_eff = torch.normal(
        mean=torch.ones((n_ops, n_join), dtype=torch.float32, device="cpu"),
        std=float(env_cfg.compatible_efficiency_std)
        * torch.ones((n_ops, n_join), dtype=torch.float32, device="cpu"),
        generator=rng,
    ).clamp(min=0.5, max=1.5)

    join_elig_np = join_elig.numpy()
    join_eff_np = join_eff.numpy().astype(np.float32, copy=False)
    join_proc_np = init_inst.base_times[:, None] * join_eff_np.astype(np.float64)

    elig_all = np.concatenate([init_inst.elig_mask, join_elig_np], axis=1)
    eff_all = np.concatenate([init_inst.efficiency, join_eff_np], axis=1)
    proc_all = np.concatenate([init_inst.proc_times, join_proc_np], axis=1)

    # Full base_inst stats over all M_pool columns
    elig_count = elig_all.sum(axis=1).astype(np.float64)
    p_masked_inf = np.where(elig_all, proc_all, np.inf)
    p_min = np.min(p_masked_inf, axis=1)
    p_mean = np.where(elig_all, proc_all, 0.0).sum(axis=1) / np.maximum(elig_count, 1.0)
    diff_sq = np.where(elig_all, (proc_all - p_mean[:, None]) ** 2, 0.0)
    p_std = np.sqrt(diff_sq.sum(axis=1) / np.maximum(elig_count, 1.0))
    p_bar = max(float(p_min.mean()) if n_ops > 0 else 1.0, 1e-6)
    elig_frac = (elig_count / float(max(m_total, 1))).astype(np.float32)

    preds: List[List[int]] = [[] for _ in range(n_ops)]
    succs: List[List[int]] = [[] for _ in range(n_ops)]
    for u, v in init_inst.precedences:
        preds[v].append(u)
        succs[u].append(v)
    topo = init_inst.topo_order.tolist()
    cp_min = p_min.copy()
    cp_mean = p_mean.copy()
    for u in reversed(topo):
        if succs[u]:
            cp_min[u] = p_min[u] + float(cp_min[succs[u]].max())
            cp_mean[u] = p_mean[u] + float(cp_mean[succs[u]].max())

    dist_pmin = np.full((n_ops, n_ops), -np.inf, dtype=np.float64)
    np.fill_diagonal(dist_pmin, 0.0)
    for v in topo:
        if preds[v]:
            cand = dist_pmin[:, preds[v]] + p_min[preds[v]][None, :]
            dist_pmin[:, v] = np.maximum(dist_pmin[:, v], cand.max(axis=1))

    return StaticInstanceData(
        seed=int(init_inst.seed),
        n_operations=n_ops,
        n_machines=m_total,
        n_jobs=int(init_inst.n_jobs),
        time_step=float(init_inst.time_step),
        base_times=init_inst.base_times,
        efficiency=eff_all,
        proc_times=proc_all,
        elig_mask=elig_all,
        adj_pred=init_inst.adj_pred,
        dep_type=init_inst.dep_type,
        job_id=init_inst.job_id,
        same_job=init_inst.same_job,
        job_sequences=init_inst.job_sequences,
        precedences=init_inst.precedences,
        topo_order=init_inst.topo_order,
        p_min=p_min,
        p_mean=p_mean,
        p_std=p_std,
        p_bar=p_bar,
        cp_min=cp_min,
        cp_mean=cp_mean,
        in_deg=init_inst.in_deg,
        in_deg_by_type=init_inst.in_deg_by_type,
        out_deg=init_inst.out_deg,
        elig_frac=elig_frac,
        dist_pmin=dist_pmin,
        o2o_rel_id=init_inst.o2o_rel_id,
    )


def _env_cfg_for_instance(base_cfg: EnvConfig, inst: StaticInstanceData) -> EnvConfig:
    avg_ops = max(1, math.ceil(int(inst.n_operations) / max(int(inst.n_jobs), 1)))
    return replace(
        base_cfg,
        n_machines=int(inst.n_machines),
        n_jobs=int(inst.n_jobs),
        avg_operations_per_job=avg_ops,
        time_step=float(inst.time_step),
    )


def compute_reference_cmax(
    init_inst: StaticInstanceData,
    env_cfg: EnvConfig,
    rule: str = "MOR",
    device: Union[str, torch.device] = "cpu",
) -> float:
    """Compute policy-independent wall-clock anchor ``C_ref`` on ``M_active(0)``."""
    cfg_m = _env_cfg_for_instance(env_cfg, init_inst)
    env = BatchedFJSPEnv(
        cfg_m,
        n_envs=1,
        seed=int(init_inst.seed),
        device=device,
        auto_reset=False,
        use_prefetcher=False,
        n_operations=int(init_inst.n_operations),
    )
    try:
        env.reset(instances=[init_inst])
        done = False
        while not done:
            act = select_heuristic_actions_batched(env, rule, validate=True)
            _obs, _rew, dones, _info = env.step(act)
            done = bool(dones[0].item())
        return float(env.cmax_partial[0].item())
    finally:
        env.close()


def check_scenario_feasibility(scenario: DynamicScenario) -> bool:
    """Verify ``M_active(0)`` and final ``M_active`` after all events can execute every op."""
    elig = scenario.base_instance.elig_mask
    m_pool = int(scenario.base_instance.n_machines)
    init_set = set(int(m) for m in scenario.initial_active_machines)
    if not init_set or any(m < 0 or m >= m_pool for m in init_set):
        return False
    init_cols = sorted(init_set)
    if not bool(elig[:, init_cols].any(axis=1).all()):
        return False

    active = set(init_set)
    for _t, group in _group_events_by_time(scenario.events):
        for ev in group:
            if ev.machine_id < 0 or ev.machine_id >= m_pool:
                return False
            if ev.kind == "DOWN":
                active.discard(int(ev.machine_id))
            else:
                active.add(int(ev.machine_id))
    if not active:
        return False
    final_cols = sorted(active)
    if not bool(elig[:, final_cols].any(axis=1).all()):
        return False
    return True


def _sample_safe_dropout_machines(
    elig_mask: np.ndarray,
    candidate_machines: Sequence[int],
    n_drop: int,
    rng: np.random.RandomState,
    *,
    max_attempts: int = 200,
) -> List[int]:
    """Sample up to ``n_drop`` machines whose permanent removal keeps every op feasible."""
    cands = [int(m) for m in candidate_machines]
    if n_drop <= 0 or not cands:
        return []
    n_drop = min(n_drop, len(cands) - 1)
    if n_drop <= 0:
        return []

    cand_set = set(cands)
    all_cols = list(range(elig_mask.shape[1]))
    fixed_cols = [m for m in all_cols if m not in cand_set]

    for _ in range(max_attempts):
        chosen = rng.choice(cands, size=n_drop, replace=False).tolist()
        dropped = set(int(m) for m in chosen)
        remain = fixed_cols + [m for m in cands if m not in dropped]
        if remain and bool(elig_mask[:, remain].any(axis=1).all()):
            return sorted(dropped)

    # Greedy safe fallback: add drops one by one while keeping feasibility
    perm = list(cands)
    rng.shuffle(perm)
    dropped_g: Set[int] = set()
    for m in perm:
        if len(dropped_g) >= n_drop:
            break
        trial = dropped_g | {m}
        remain = fixed_cols + [x for x in cands if x not in trial]
        if remain and bool(elig_mask[:, remain].any(axis=1).all()):
            dropped_g.add(m)
    return sorted(dropped_g)


def generate_dynamic_scenario(
    env_cfg: EnvConfig,
    seed: int,
    regime: str,
    *,
    init_inst: Optional[StaticInstanceData] = None,
    c_ref: Optional[float] = None,
    device: Union[str, torch.device] = "cpu",
) -> DynamicScenario:
    """Build a deterministic dynamic scenario sharing ``M_active(0)`` across regimes."""
    if regime not in REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; choose from {REGIMES}")

    base_init = init_inst if init_inst is not None else generate_instance(env_cfg, int(seed))
    ref = float(c_ref) if c_ref is not None else compute_reference_cmax(base_init, env_cfg, device=device)
    m_init = int(base_init.n_machines)
    init_active = tuple(range(m_init))

    if regime == "static_control":
        return DynamicScenario(
            base_instance=base_init,
            initial_active_machines=init_active,
            events=(),
            c_ref=ref,
            regime=regime,
        )

    ev_seed = (int(seed) * 1000033 + _REGIME_EVENT_SALT[regime]) & 0x7FFFFFFF
    rng = np.random.RandomState(ev_seed)
    events: List[MachineEvent] = []

    if regime == "perm_dropout":
        n_drop = max(1, round(0.2 * m_init))
        drop_machines = _sample_safe_dropout_machines(
            base_init.elig_mask, init_active, n_drop, rng
        )
        split = (len(drop_machines) + 1) // 2
        alpha_1 = float(rng.uniform(0.20, 0.35))
        for m in drop_machines[:split]:
            events.append(MachineEvent(timestamp=alpha_1 * ref, machine_id=m, kind="DOWN"))
        if len(drop_machines) > split:
            alpha_2 = float(rng.uniform(0.40, 0.55))
            for m in drop_machines[split:]:
                events.append(MachineEvent(timestamp=alpha_2 * ref, machine_id=m, kind="DOWN"))
        base_inst = base_init

    elif regime == "unanticipated_join":
        n_join = max(1, round(0.2 * m_init))
        base_inst = _append_join_machines(
            base_init, env_cfg, n_join, int(seed), _REGIME_JOIN_SALT[regime]
        )
        split = (n_join + 1) // 2
        alpha_1 = float(rng.uniform(0.20, 0.35))
        for j in range(split):
            events.append(
                MachineEvent(timestamp=alpha_1 * ref, machine_id=m_init + j, kind="UP")
            )
        if n_join > split:
            alpha_2 = float(rng.uniform(0.40, 0.55))
            for j in range(split, n_join):
                events.append(
                    MachineEvent(timestamp=alpha_2 * ref, machine_id=m_init + j, kind="UP")
                )

    elif regime == "temp_outage":
        n_out = max(1, round(0.24 * m_init))
        n_out = min(n_out, max(1, m_init - 1))
        out_machines = sorted(int(m) for m in rng.choice(m_init, size=n_out, replace=False))
        split = (len(out_machines) + 1) // 2
        alpha_d1 = float(rng.uniform(0.18, 0.30))
        alpha_u1 = min(0.88, alpha_d1 + float(rng.uniform(0.20, 0.30)))
        for m in out_machines[:split]:
            events.append(MachineEvent(timestamp=alpha_d1 * ref, machine_id=m, kind="DOWN"))
            events.append(MachineEvent(timestamp=alpha_u1 * ref, machine_id=m, kind="UP"))
        if len(out_machines) > split:
            alpha_d2 = float(rng.uniform(0.32, 0.45))
            alpha_u2 = min(0.88, alpha_d2 + float(rng.uniform(0.20, 0.30)))
            for m in out_machines[split:]:
                events.append(MachineEvent(timestamp=alpha_d2 * ref, machine_id=m, kind="DOWN"))
                events.append(MachineEvent(timestamp=alpha_u2 * ref, machine_id=m, kind="UP"))
        base_inst = base_init

    elif regime == "mixed_churn":
        n_join = max(1, round(0.16 * m_init))
        base_inst = _append_join_machines(
            base_init, env_cfg, n_join, int(seed), _REGIME_JOIN_SALT[regime]
        )
        n_perm = max(1, round(0.12 * m_init))
        perm_machines = _sample_safe_dropout_machines(
            base_inst.elig_mask, init_active, n_perm, rng
        )
        perm_set = set(perm_machines)
        remaining_init = [m for m in init_active if m not in perm_set]
        n_temp = max(1, round(0.12 * m_init))
        n_temp = min(n_temp, len(remaining_init))
        temp_machines = (
            sorted(int(m) for m in rng.choice(remaining_init, size=n_temp, replace=False))
            if n_temp > 0
            else []
        )

        alpha_p = float(rng.uniform(0.20, 0.35))
        for m in perm_machines:
            events.append(MachineEvent(timestamp=alpha_p * ref, machine_id=m, kind="DOWN"))
        if temp_machines:
            alpha_d = float(rng.uniform(0.25, 0.40))
            alpha_u = min(0.88, alpha_d + float(rng.uniform(0.20, 0.28)))
            for m in temp_machines:
                events.append(MachineEvent(timestamp=alpha_d * ref, machine_id=m, kind="DOWN"))
                events.append(MachineEvent(timestamp=alpha_u * ref, machine_id=m, kind="UP"))
        alpha_j = float(rng.uniform(0.35, 0.55))
        for j in range(n_join):
            events.append(
                MachineEvent(timestamp=alpha_j * ref, machine_id=m_init + j, kind="UP")
            )
    else:  # pragma: no cover - guarded above
        raise ValueError(f"Unhandled regime {regime!r}")

    scenario = DynamicScenario(
        base_instance=base_inst,
        initial_active_machines=init_active,
        events=_sort_events(events),
        c_ref=ref,
        regime=regime,
    )
    if not check_scenario_feasibility(scenario):
        raise RuntimeError(f"Generated infeasible scenario for seed={seed}, regime={regime}")
    return scenario


class DynamicEnvPool:
    """Cache of ``BatchedFJSPEnv`` instances keyed by ``(B, N, M_k, J, device)``."""

    def __init__(self) -> None:
        self._envs: Dict[Tuple[int, int, int, int, str], BatchedFJSPEnv] = {}

    def get(
        self,
        env_cfg: EnvConfig,
        inst: StaticInstanceData,
        batch_size: int,
        device: Union[str, torch.device],
    ) -> BatchedFJSPEnv:
        dev = torch.device(device)
        key = (
            int(batch_size),
            int(inst.n_operations),
            int(inst.n_machines),
            int(inst.n_jobs),
            str(dev),
        )
        env = self._envs.get(key)
        if env is None:
            cfg_m = _env_cfg_for_instance(env_cfg, inst)
            env = BatchedFJSPEnv(
                cfg_m,
                n_envs=int(batch_size),
                seed=0,
                device=dev,
                auto_reset=False,
                use_prefetcher=False,
                n_operations=int(inst.n_operations),
            )
            self._envs[key] = env
        return env

    def close(self) -> None:
        for env in self._envs.values():
            env.close()
        self._envs.clear()


class EpochPolicy:
    """Interface for policies rolling out a single piecewise-static epoch."""

    name: str = "policy"
    num_samples: int = 1

    def begin_epoch(self, seed: int, epoch_idx: int) -> None:
        """Reset deterministic per-epoch sampling state if needed."""

    def select_actions(self, env: BatchedFJSPEnv, obs: BatchedObs) -> torch.Tensor:
        """Return valid flat actions ``(B,)`` assuming every env row has >=1 valid action."""
        raise NotImplementedError


class PPOEpochPolicy(EpochPolicy):
    """Frozen ``FJSPActorCritic`` wrapper for greedy (K=1) or Best-of-K decoding."""

    def __init__(
        self,
        model: FJSPActorCritic,
        *,
        num_samples: int = 1,
        temperature: float = 0.7,
        name: Optional[str] = None,
    ) -> None:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        self.model = model
        self.model.eval()
        self.num_samples = int(num_samples)
        self.temperature = max(float(temperature), 1e-4)
        self.device = next(model.parameters()).device
        self.name = name if name is not None else (
            "PPO-Greedy" if self.num_samples == 1 else f"PPO-Bo{self.num_samples}"
        )
        self._gen = torch.Generator(device=self.device)
        self._replica_ids: Optional[List[int]] = None

    def begin_epoch(self, seed: int, epoch_idx: int) -> None:
        g_seed = (int(seed) * 1000003 + int(epoch_idx) * 9176 + 17) & 0x7FFFFFFF
        self._gen.manual_seed(g_seed)
        self._replica_ids = list(range(self.num_samples))

    def set_active_replicas(self, replica_ids: List[int]) -> None:
        self._replica_ids = replica_ids

    @torch.no_grad()
    def select_actions(self, env: BatchedFJSPEnv, obs: BatchedObs) -> torch.Tensor:
        if self.num_samples == 1:
            flat_actions, _, _, _ = self.model.act(obs, deterministic=True)
            return flat_actions

        bsz = obs.batch_size
        h_mach, h_op = self.model.encoder(obs)
        cand_logits, _cand_mask = self.model._actor_cand_logits(h_mach, h_op, obs)
        rep_ids = self._replica_ids if self._replica_ids is not None else list(range(bsz))

        cand_out = torch.empty((bsz,), dtype=torch.long, device=cand_logits.device)
        greedy_rows: List[int] = []
        sample_rows: List[int] = []
        for row, rid in enumerate(rep_ids):
            if rid == 0:
                greedy_rows.append(row)
            else:
                sample_rows.append(row)

        if greedy_rows:
            g_idx = torch.as_tensor(greedy_rows, dtype=torch.long, device=cand_logits.device)
            cand_out[g_idx] = cand_logits[g_idx].argmax(dim=-1)
        if sample_rows:
            s_idx = torch.as_tensor(sample_rows, dtype=torch.long, device=cand_logits.device)
            probs = F.softmax(cand_logits[s_idx] / self.temperature, dim=-1)
            sampled = torch.multinomial(probs, num_samples=1, generator=self._gen).squeeze(-1)
            cand_out[s_idx] = sampled

        return self.model.cand_to_flat(cand_out, obs)


class HeuristicEpochPolicy(EpochPolicy):
    """Adapter for any of the 15 dispatching rules in ``heuristics.dispatch_rules``."""

    def __init__(self, rule: str) -> None:
        self.rule = rule.upper()
        self.name = self.rule
        self.num_samples = 1

    def select_actions(self, env: BatchedFJSPEnv, obs: BatchedObs) -> torch.Tensor:
        return select_heuristic_actions_batched(env, self.rule, validate=False)


class MaskedRandomEpochPolicy(EpochPolicy):
    """Uniform random policy over valid ``obs.action_mask`` entries."""

    def __init__(self, base_seed: int = 42, *, name: str = "Random") -> None:
        self.base_seed = int(base_seed)
        self.name = name
        self.num_samples = 1
        self._rng = np.random.default_rng(self.base_seed)

    def begin_epoch(self, seed: int, epoch_idx: int) -> None:
        s = (self.base_seed * 1009 + int(seed) * 1000003 + int(epoch_idx) * 31337) & 0x7FFFFFFF
        self._rng = np.random.default_rng(s)

    def select_actions(self, env: BatchedFJSPEnv, obs: BatchedObs) -> torch.Tensor:
        mask_np = obs.action_mask.detach().cpu().numpy()
        chosen = np.empty(mask_np.shape[0], dtype=np.int64)
        for i in range(mask_np.shape[0]):
            valid = np.flatnonzero(mask_np[i])
            chosen[i] = int(valid[int(self._rng.integers(0, valid.size))])
        return torch.as_tensor(chosen, dtype=torch.long, device=obs.action_mask.device)


def _inject_committed_prefix(
    env: BatchedFJSPEnv,
    epoch_inst: StaticInstanceData,
    active_list: Tuple[int, ...],
    committed: np.ndarray,
    comm_mach: np.ndarray,
    comm_start: np.ndarray,
    comm_end: np.ndarray,
    t_k: float,
) -> BatchedObs:
    """Inject Committed-Prefix state shifted to relative time ``t' = t - t_k``."""
    bsz = env.n_envs
    env.reset(instances=[epoch_inst] * bsz)
    comm_ops = np.flatnonzero(committed)
    if comm_ops.size == 0:
        return env.build_obs()

    g2l = {int(gm): li for li, gm in enumerate(active_list)}
    dtype = env._sched_dtype
    dev = env.device

    # 1. Mark committed ops as scheduled with assigned_mach >= 0 (required by encoder/critic)
    comm_ops_t = torch.as_tensor(comm_ops, dtype=torch.long, device=dev)
    local_m_list = [g2l.get(int(comm_mach[op]), 0) for op in comm_ops]
    env.scheduled[:, comm_ops_t] = True
    env.assigned_mach[:, comm_ops_t] = torch.as_tensor(local_m_list, dtype=torch.long, device=dev)
    env.op_start[:, comm_ops_t] = torch.as_tensor(
        comm_start[comm_ops] - t_k, dtype=dtype, device=dev
    )
    env.op_end[:, comm_ops_t] = torch.as_tensor(
        comm_end[comm_ops] - t_k, dtype=dtype, device=dev
    )
    env.rem_preds[:, comm_ops_t] = 0
    env.rem_preds_by_type[:, comm_ops_t, :] = 0.0

    # 2. Propagate committed predecessors onto unscheduled frontier ops
    n_ops = int(epoch_inst.n_operations)
    rem_pred_dec = np.zeros(n_ops, dtype=np.int32)
    rem_type_dec = np.zeros((n_ops, 3), dtype=np.float32)
    est_floor = np.zeros(n_ops, dtype=np.float64)
    dep_type = epoch_inst.dep_type
    for u, v in epoch_inst.precedences:
        if committed[u] and not committed[v]:
            rem_pred_dec[v] += 1
            dt = int(dep_type[u, v])
            if 1 <= dt <= 3:
                rem_type_dec[v, dt - 1] += 1.0
            rem_u = max(0.0, float(comm_end[u] - t_k))
            if rem_u > est_floor[v]:
                est_floor[v] = rem_u

    env.rem_preds -= torch.as_tensor(rem_pred_dec, dtype=torch.int32, device=dev).unsqueeze(0)
    env.rem_preds_by_type = (
        env.rem_preds_by_type
        - torch.as_tensor(rem_type_dec, dtype=torch.float32, device=dev).unsqueeze(0)
    ).clamp(min=0.0)
    env.op_est = torch.maximum(
        env.op_est,
        torch.as_tensor(est_floor, dtype=dtype, device=dev).unsqueeze(0),
    )

    # 3. Residual busy interval [0, rem_busy] on active machines currently mid-operation
    # Newly joined/recovered idle machines keep reset defaults (mach_count=0, mach_load=0).
    rem_busy_by_local: Dict[int, float] = {}
    for op in comm_ops:
        gm = int(comm_mach[op])
        if gm in g2l:
            rem = float(comm_end[op] - t_k)
            if rem > _COMMIT_TOL:
                li = g2l[gm]
                prev = rem_busy_by_local.get(li, 0.0)
                if rem > prev:
                    rem_busy_by_local[li] = rem

    for li, rem_busy in rem_busy_by_local.items():
        env.mach_start[:, li, 0] = 0.0
        env.mach_end[:, li, 0] = rem_busy
        env.mach_count[:, li] = 1
        env.mach_free[:, li] = rem_busy
        env.mach_load[:, li] = rem_busy

    # 4. Partial makespan and frontier lower bound
    cmax_p = max(0.0, float(np.max(comm_end[comm_ops] - t_k)))
    env.cmax_partial[:] = cmax_p
    env.lb_current = env._compute_lb()
    return env.build_obs()


def _has_ready_candidate(
    base_inst: StaticInstanceData,
    committed: np.ndarray,
    active_set: Set[int],
) -> bool:
    """Return True iff at least one unscheduled ready op has an active eligible machine."""
    if not active_set:
        return False
    active_cols = sorted(active_set)
    n_ops = int(base_inst.n_operations)
    rem_preds = np.zeros(n_ops, dtype=np.int32)
    for u, v in base_inst.precedences:
        if not committed[u] and not committed[v]:
            rem_preds[v] += 1
    ready_ops = np.flatnonzero((~committed) & (rem_preds == 0))
    if ready_ops.size == 0:
        return False
    return bool(base_inst.elig_mask[np.ix_(ready_ops, active_cols)].any())


def _apply_checkpoint_transitions(
    group: Sequence[MachineEvent],
    t_cp: float,
    active_set: Set[int],
    committed: np.ndarray,
    comm_mach: np.ndarray,
    comm_start: np.ndarray,
    comm_end: np.ndarray,
    in_progress_policy: InProgressPolicy,
) -> int:
    """Apply simultaneous checkpoint events and handle in-progress ops on DOWN machines."""
    down_machines: Set[int] = set()
    for ev in group:
        mid = int(ev.machine_id)
        if ev.kind == "DOWN":
            active_set.discard(mid)
            down_machines.add(mid)
        else:
            active_set.add(mid)

    n_preempted = 0
    if down_machines and in_progress_policy == InProgressPolicy.PREEMPT_RESTART:
        # Safe without cascading rollback: end_r > t_cp implies zero started successors
        for op in np.flatnonzero(committed):
            if int(comm_mach[op]) in down_machines and comm_end[op] > t_cp + _COMMIT_TOL:
                committed[op] = False
                comm_mach[op] = -1
                comm_start[op] = 0.0
                comm_end[op] = 0.0
                n_preempted += 1
    return n_preempted


def _rollout_epoch_batch(
    env: BatchedFJSPEnv,
    policy: EpochPolicy,
    epoch_inst: StaticInstanceData,
    active_list: Tuple[int, ...],
    committed: np.ndarray,
    comm_mach: np.ndarray,
    comm_start: np.ndarray,
    comm_end: np.ndarray,
    t_k: float,
    seed: int,
    epoch_idx: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Roll out epoch ``k`` and return the winning tentative schedule in global time.

    Safely stops any replica immediately when it finishes or hits an empty
    ``action_mask`` (partial starvation during temporary outages) so the actor
    never raises ``ValueError("Empty candidate action mask")``.
    """
    k_rep = int(policy.num_samples)
    n_ops = int(epoch_inst.n_operations)
    active_arr = np.asarray(active_list, dtype=np.int64)

    policy.begin_epoch(seed, epoch_idx)
    obs = _inject_committed_prefix(
        env, epoch_inst, active_list, committed, comm_mach, comm_start, comm_end, t_k
    )

    if k_rep == 1:
        while bool(obs.action_mask[0].any().item()):
            act = policy.select_actions(env, obs)
            obs, _rew, dones, _info = env.step(act)
            if bool(dones[0].item()):
                break
        tent_sched = env.scheduled[0].detach().cpu().numpy().copy()
        local_m = env.assigned_mach[0].detach().cpu().numpy()
        tent_s = t_k + env.op_start[0].detach().cpu().numpy()
        tent_e = t_k + env.op_end[0].detach().cpu().numpy()
        tent_m = np.full(n_ops, -1, dtype=np.int64)
        new_ops = tent_sched & (~committed)
        tent_m[new_ops] = active_arr[local_m[new_ops]]
        tent_m[committed] = comm_mach[committed]
        tent_s[committed] = comm_start[committed]
        tent_e[committed] = comm_end[committed]
        return tent_sched, tent_m, tent_s, tent_e

    # Best-of-K rollout with per-replica freeze on completion or partial starvation
    snap_sched: List[Optional[np.ndarray]] = [None] * k_rep
    snap_local_m: List[Optional[np.ndarray]] = [None] * k_rep
    snap_s: List[Optional[np.ndarray]] = [None] * k_rep
    snap_e: List[Optional[np.ndarray]] = [None] * k_rep
    finished = [False] * k_rep

    def _snapshot(b: int) -> None:
        snap_sched[b] = env.scheduled[b].detach().cpu().numpy().copy()
        snap_local_m[b] = env.assigned_mach[b].detach().cpu().numpy().copy()
        snap_s[b] = t_k + env.op_start[b].detach().cpu().numpy()
        snap_e[b] = t_k + env.op_end[b].detach().cpu().numpy()
        finished[b] = True

    while True:
        can_step = obs.action_mask.any(dim=1).detach().cpu().tolist()
        all_done = env.scheduled.all(dim=1).detach().cpu().tolist()
        for b in range(k_rep):
            if not finished[b] and (all_done[b] or not can_step[b]):
                _snapshot(b)
        active_reps = [b for b in range(k_rep) if not finished[b]]
        if not active_reps:
            break

        if len(active_reps) == k_rep:
            if isinstance(policy, PPOEpochPolicy):
                policy.set_active_replicas(list(range(k_rep)))
            act = policy.select_actions(env, obs)
            obs, _rew, _dones, _info = env.step(act)
        else:
            # At least one replica hit starvation/completion early; snapshot and
            # step only still-active rows safely by passing a valid dummy action
            # for frozen rows? No — avoid mutating frozen rows: step active rows
            # via a single-row dummy mask? Easier: finish active rows sequentially
            # inside a dedicated single-row sub-rollout would lose exact state.
            # Instead, save frozen rows in snap_* and ignore them from here on!
            # We only need valid dummy actions on frozen rows that still have a
            # valid action; if a frozen row has NO valid action, finish each
            # remaining active row from its cloned tensor state on n_envs=1.
            all_frozen_can_dummy = all(bool(can_step[b]) for b in range(k_rep) if finished[b])
            if all_frozen_can_dummy:
                if isinstance(policy, PPOEpochPolicy):
                    policy.set_active_replicas(list(range(k_rep)))
                act = policy.select_actions(env, obs)
                obs, _rew, _dones, _info = env.step(act)
            else:
                # Copy each still-active replica into a 1-env clone and finish it
                sub_env = BatchedFJSPEnv(
                    env.env_cfg,
                    n_envs=1,
                    seed=0,
                    device=env.device,
                    auto_reset=False,
                    use_prefetcher=False,
                    n_operations=n_ops,
                )
                try:
                    for b in active_reps:
                        sub_env.reset(instances=[epoch_inst])
                        for attr in (
                            "scheduled",
                            "assigned_mach",
                            "op_start",
                            "op_end",
                            "op_est",
                            "rem_preds",
                            "rem_preds_by_type",
                            "mach_start",
                            "mach_end",
                            "mach_count",
                            "mach_free",
                            "mach_load",
                            "cmax_partial",
                            "lb_current",
                        ):
                            getattr(sub_env, attr)[0].copy_(getattr(env, attr)[b])
                        sub_obs = sub_env.build_obs()
                        while bool(sub_obs.action_mask[0].any().item()):
                            if isinstance(policy, PPOEpochPolicy):
                                policy.set_active_replicas([b])
                            sub_act = policy.select_actions(sub_env, sub_obs)
                            sub_obs, _r, sub_d, _i = sub_env.step(sub_act)
                            if bool(sub_d[0].item()):
                                break
                        snap_sched[b] = sub_env.scheduled[0].detach().cpu().numpy().copy()
                        snap_local_m[b] = sub_env.assigned_mach[0].detach().cpu().numpy().copy()
                        snap_s[b] = t_k + sub_env.op_start[0].detach().cpu().numpy()
                        snap_e[b] = t_k + sub_env.op_end[0].detach().cpu().numpy()
                        finished[b] = True
                finally:
                    sub_env.close()
                break

    # Pick replica maximizing scheduled ops count, tie-break by minimum tentative cmax
    best_b = 0
    best_key = (-1, float("inf"))
    for b in range(k_rep):
        sc = snap_sched[b]
        se = snap_e[b]
        assert sc is not None and se is not None
        cnt = int(sc.sum())
        cmax_b = float(np.max(se[sc])) if cnt > 0 else 0.0
        key = (cnt, -cmax_b)
        if key > best_key:
            best_key = key
            best_b = b

    best_sched = snap_sched[best_b]
    best_lm = snap_local_m[best_b]
    best_s = snap_s[best_b]
    best_e = snap_e[best_b]
    assert best_sched is not None and best_lm is not None and best_s is not None and best_e is not None

    tent_m = np.full(n_ops, -1, dtype=np.int64)
    new_ops = best_sched & (~committed)
    tent_m[new_ops] = active_arr[best_lm[new_ops]]
    tent_m[committed] = comm_mach[committed]
    best_s[committed] = comm_start[committed]
    best_e[committed] = comm_end[committed]
    return best_sched, tent_m, best_s, best_e


def run_dynamic_episode(
    scenario: DynamicScenario,
    policy: EpochPolicy,
    env_cfg: EnvConfig,
    *,
    in_progress_policy: InProgressPolicy = InProgressPolicy.PREEMPT_RESTART,
    stale_stats: bool = False,
    extra_checkpoints: Sequence[float] = (),
    device: Union[str, torch.device] = "cpu",
    env_pool: Optional[DynamicEnvPool] = None,
) -> DynamicScheduleResult:
    """Execute a dynamic machine FJSP scenario via rolling piecewise-static epochs."""
    t_wall0 = time.perf_counter()
    base_inst = scenario.base_instance
    n_ops = int(base_inst.n_operations)
    ip_policy = InProgressPolicy(in_progress_policy)

    # Precompute M_active(0) instance as stale-stats / fallback reference
    init_list = tuple(sorted(int(m) for m in scenario.initial_active_machines))
    init_stats_inst = build_epoch_static_instance(base_inst, init_list)

    # Merge real event groups with optional dummy null-event checkpoints
    raw_groups = _group_events_by_time(scenario.events)
    all_groups: List[Tuple[float, List[MachineEvent]]] = [(t, list(g)) for t, g in raw_groups]
    for cp in extra_checkpoints:
        cp_f = float(cp)
        if cp_f <= _EVENT_GROUP_TOL:
            continue
        merged = False
        for t_g, _g in all_groups:
            if abs(cp_f - t_g) <= _EVENT_GROUP_TOL:
                merged = True
                break
        if not merged:
            all_groups.append((cp_f, []))
    all_groups.sort(key=lambda pair: pair[0])

    committed = np.zeros(n_ops, dtype=bool)
    comm_mach = np.full(n_ops, -1, dtype=np.int64)
    comm_start = np.zeros(n_ops, dtype=np.float64)
    comm_end = np.zeros(n_ops, dtype=np.float64)
    active_set: Set[int] = set(init_list)

    t_k = 0.0
    next_grp_idx = 0
    n_epochs = 0
    n_preemptions = 0
    n_fast_forwards = 0

    own_pool = env_pool is None
    pool = env_pool if env_pool is not None else DynamicEnvPool()

    try:
        while not bool(committed.all()):
            # Fast-forward past any full starvation checkpoints before dispatching
            while not _has_ready_candidate(base_inst, committed, active_set):
                if next_grp_idx >= len(all_groups):
                    raise RuntimeError(
                        f"Permanent starvation at t={t_k:.4f} on seed={scenario.base_instance.seed}, "
                        f"regime={scenario.regime}: no remaining events can restore a ready candidate"
                    )
                t_next, group = all_groups[next_grp_idx]
                next_grp_idx += 1
                if t_next > t_k:
                    t_k = t_next
                if group:
                    n_preemptions += _apply_checkpoint_transitions(
                        group,
                        t_k,
                        active_set,
                        committed,
                        comm_mach,
                        comm_start,
                        comm_end,
                        ip_policy,
                    )
                n_fast_forwards += 1

            active_list = tuple(sorted(active_set))
            epoch_inst = build_epoch_static_instance(
                base_inst,
                active_list,
                fallback_inst=init_stats_inst,
                stale_stats=stale_stats,
            )
            env = pool.get(env_cfg, epoch_inst, int(policy.num_samples), device)
            tent_sched, tent_m, tent_s, tent_e = _rollout_epoch_batch(
                env,
                policy,
                epoch_inst,
                active_list,
                committed,
                comm_mach,
                comm_start,
                comm_end,
                t_k,
                int(base_inst.seed),
                n_epochs,
            )
            n_epochs += 1

            tent_complete = bool(tent_sched.all())
            tent_cmax = float(np.max(tent_e[tent_sched])) if bool(tent_sched.any()) else 0.0

            # If all ops are tentatively scheduled and no future event precedes C_max, finish
            if tent_complete and (
                next_grp_idx >= len(all_groups)
                or all_groups[next_grp_idx][0] >= tent_cmax - _COMMIT_TOL
            ):
                committed[:] = True
                comm_mach[:] = tent_m
                comm_start[:] = tent_s
                comm_end[:] = tent_e
                break

            if next_grp_idx >= len(all_groups):
                raise RuntimeError(
                    f"Incomplete tentative schedule ({int(tent_sched.sum())}/{n_ops}) "
                    f"with no remaining events on seed={base_inst.seed}, regime={scenario.regime}"
                )

            t_next, group = all_groups[next_grp_idx]
            next_grp_idx += 1

            # Prefix closure: commit ops physically started strictly before t_next
            to_commit = tent_sched & (~committed) & (tent_s < t_next - _COMMIT_TOL)
            if bool(to_commit.any()):
                committed[to_commit] = True
                comm_mach[to_commit] = tent_m[to_commit]
                comm_start[to_commit] = tent_s[to_commit]
                comm_end[to_commit] = tent_e[to_commit]

            if group:
                n_preemptions += _apply_checkpoint_transitions(
                    group,
                    t_next,
                    active_set,
                    committed,
                    comm_mach,
                    comm_start,
                    comm_end,
                    ip_policy,
                )
            t_k = max(t_k, t_next)
    finally:
        if own_pool:
            pool.close()

    solve_time_s = time.perf_counter() - t_wall0
    cmax = float(np.max(comm_end)) if n_ops > 0 else 0.0
    return DynamicScheduleResult(
        makespan=cmax,
        op_machine=tuple(int(x) for x in comm_mach),
        op_start=tuple(float(x) for x in comm_start),
        op_end=tuple(float(x) for x in comm_end),
        n_epochs=n_epochs,
        n_preemptions=n_preemptions,
        n_starvation_fast_forwards=n_fast_forwards,
        solve_time_s=solve_time_s,
    )


def verify_dynamic_schedule(
    base_instance: StaticInstanceData,
    initial_active_machines: Sequence[int],
    events: Sequence[MachineEvent],
    result: DynamicScheduleResult,
    *,
    in_progress_policy: InProgressPolicy = InProgressPolicy.PREEMPT_RESTART,
    tol: float = 1e-6,
) -> List[str]:
    """Independent standalone trace verifier sharing zero helper logic with the runner.

    Checks:
      1. Every op 0..N-1 scheduled exactly once with finite start >= 0 and end >= start.
      2. Valid machine ID, base ``elig_mask[op, m] == True``, and exact duration match.
      3. Job DAG precedence: ``start[v] >= end[u] - tol`` for every ``(u, v)``.
      4. Per-machine non-overlap: ``next_start >= prev_end - tol``.
      5. Machine offline windows:
         - Initially offline join intervals ``[0, t_join)``: zero execution always.
         - Outage intervals ``[t_down, t_up)``:
           * ``PREEMPT_RESTART``: zero overlap with any offline interval.
           * ``FINISH_IN_PROGRESS``: zero op starts inside ``[t_down, t_up)``.
      6. Exact makespan: ``abs(result.makespan - max(end)) <= tol``.
    """
    violations: List[str] = []
    n_ops = int(base_instance.n_operations)
    m_pool = int(base_instance.n_machines)
    ip_policy = InProgressPolicy(in_progress_policy)

    if (
        len(result.op_machine) != n_ops
        or len(result.op_start) != n_ops
        or len(result.op_end) != n_ops
    ):
        violations.append(
            f"Length mismatch: expected {n_ops}, got "
            f"({len(result.op_machine)}, {len(result.op_start)}, {len(result.op_end)})"
        )
        return violations

    # 1 & 2. Per-op completeness, bounds, eligibility, duration
    by_machine: List[List[Tuple[float, float, int]]] = [[] for _ in range(m_pool)]
    max_end = 0.0
    for op in range(n_ops):
        m = int(result.op_machine[op])
        s = float(result.op_start[op])
        e = float(result.op_end[op])
        if not (math.isfinite(s) and math.isfinite(e)):
            violations.append(f"op {op}: non-finite start/end ({s}, {e})")
            continue
        if s < -tol:
            violations.append(f"op {op}: negative start {s:.6f}")
        if e < s - tol:
            violations.append(f"op {op}: end {e:.6f} < start {s:.6f}")
        if m < 0 or m >= m_pool:
            violations.append(f"op {op}: invalid machine {m} not in [0, {m_pool})")
            continue
        if not bool(base_instance.elig_mask[op, m]):
            violations.append(f"op {op}: assigned to ineligible machine {m}")
        expected_p = float(base_instance.proc_times[op, m])
        if abs((e - s) - expected_p) > tol:
            violations.append(
                f"op {op} on m {m}: duration {e - s:.6f} != expected {expected_p:.6f}"
            )
        by_machine[m].append((s, e, op))
        if e > max_end:
            max_end = e

    # 3. DAG precedence
    for u, v in base_instance.precedences:
        if float(result.op_start[v]) < float(result.op_end[u]) - tol:
            violations.append(
                f"precedence ({u}->{v}): start[{v}]={result.op_start[v]:.6f} "
                f"< end[{u}]={result.op_end[u]:.6f}"
            )

    # 4. Per-machine non-overlap
    for m in range(m_pool):
        intervals = sorted(by_machine[m], key=lambda item: (item[0], item[1], item[2]))
        for idx in range(len(intervals) - 1):
            s1, e1, op1 = intervals[idx]
            s2, _e2, op2 = intervals[idx + 1]
            if s2 < e1 - tol:
                violations.append(
                    f"machine {m} overlap: op {op1} [{s1:.6f}, {e1:.6f}] "
                    f"vs op {op2} [{s2:.6f}, {_e2:.6f}]"
                )

    # 5. Independently build offline intervals per machine
    init_set = set(int(m) for m in initial_active_machines)
    per_mach_events: List[List[Tuple[float, str]]] = [[] for _ in range(m_pool)]
    for ev in events:
        if 0 <= int(ev.machine_id) < m_pool:
            per_mach_events[int(ev.machine_id)].append((float(ev.timestamp), str(ev.kind)))

    for m in range(m_pool):
        ev_list = sorted(
            per_mach_events[m],
            key=lambda pair: (pair[0], 0 if pair[1] == "DOWN" else 1),
        )
        # Track offline segments as (start, end, is_initial_absent)
        offline_segs: List[Tuple[float, float, bool]] = []
        is_up = m in init_set
        down_since: Optional[float] = None if is_up else 0.0
        is_init_seg = not is_up

        for ts, kind in ev_list:
            if kind == "DOWN" and is_up:
                is_up = False
                down_since = ts
                is_init_seg = False
            elif kind == "UP" and not is_up:
                if down_since is not None and ts > down_since + tol:
                    offline_segs.append((down_since, ts, is_init_seg))
                is_up = True
                down_since = None
                is_init_seg = False
        if not is_up and down_since is not None:
            offline_segs.append((down_since, float("inf"), is_init_seg))

        for s, e, op in by_machine[m]:
            for off_s, off_e, init_absent in offline_segs:
                if init_absent or ip_policy == InProgressPolicy.PREEMPT_RESTART:
                    if s < off_e - tol and e > off_s + tol:
                        violations.append(
                            f"machine {m} op {op} [{s:.6f}, {e:.6f}] executes during "
                            f"offline window [{off_s:.6f}, {off_e:.6f})"
                        )
                else:
                    # FINISH_IN_PROGRESS: no op may start during [t_down, t_up)
                    if off_s - tol <= s < off_e - tol:
                        violations.append(
                            f"machine {m} op {op} starts at {s:.6f} inside "
                            f"offline window [{off_s:.6f}, {off_e:.6f})"
                        )

    # 6. Exact makespan
    if not math.isfinite(result.makespan) or abs(float(result.makespan) - max_end) > tol:
        violations.append(
            f"makespan mismatch: reported {result.makespan:.6f} != max(end) {max_end:.6f}"
        )

    return violations


__all__ = [
    "DynamicEnvPool",
    "DynamicScheduleResult",
    "DynamicScenario",
    "EpochPolicy",
    "HeuristicEpochPolicy",
    "InProgressPolicy",
    "MachineEvent",
    "MaskedRandomEpochPolicy",
    "PPOEpochPolicy",
    "REGIMES",
    "build_epoch_static_instance",
    "check_scenario_feasibility",
    "compute_reference_cmax",
    "generate_dynamic_scenario",
    "run_dynamic_episode",
    "verify_dynamic_schedule",
]
