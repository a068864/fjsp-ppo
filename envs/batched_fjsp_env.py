"""Vectorized tensor FJSP environment with exact gap-insertion decoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from config import EnvConfig
from envs.instance_gen import (
    InstancePrefetcher,
    StaticInstanceData,
    generate_instance,
    static_to_fjsp_instance,
)

OP_FEATURE_DIM = 15
MACH_FEATURE_DIM = 8
PAIR_FEATURE_DIM = 8
GLOBAL_FEATURE_DIM = 4


@dataclass
class BatchedObs:
    """Contiguous tensor observation batch for ``BatchedFJSPEnv``."""

    # Static per-episode tensors
    proc_times_norm: torch.Tensor  # float32[B, N, M]
    elig_mask: torch.Tensor  # bool[B, N, M]
    o2o_rel_id: torch.Tensor  # int8[B, N, N]
    p_min_norm: torch.Tensor  # float32[B, N]
    p_bar: torch.Tensor  # float32[B]

    # Dynamic per-step tensors
    op_feats: torch.Tensor  # float32[B, N, 15]
    mach_feats: torch.Tensor  # float32[B, M, 8]
    global_feats: torch.Tensor  # float32[B, 4]
    assigned_mach: torch.Tensor  # int64[B, N] (-1 if unscheduled)
    ready_ops_idx: torch.Tensor  # int64[B, R_max]
    ready_valid: torch.Tensor  # bool[B, R_max]
    ready_pair_feats: torch.Tensor  # float32[B, M, R_max, 8]
    ready_elig_mask: torch.Tensor  # bool[B, M, R_max]
    action_mask: torch.Tensor  # bool[B, M * N]
    episode_ids: torch.Tensor  # int64[B]

    @property
    def batch_size(self) -> int:
        return int(self.op_feats.size(0))

    @property
    def n_operations(self) -> int:
        return int(self.op_feats.size(1))

    @property
    def n_machines(self) -> int:
        return int(self.mach_feats.size(1))

    @property
    def r_max(self) -> int:
        return int(self.ready_ops_idx.size(1))

    def to(self, device: Union[str, torch.device]) -> "BatchedObs":
        """Move all tensors to ``device``."""
        dev = torch.device(device)
        if self.op_feats.device == dev:
            return self
        return BatchedObs(
            proc_times_norm=self.proc_times_norm.to(dev),
            elig_mask=self.elig_mask.to(dev),
            o2o_rel_id=self.o2o_rel_id.to(dev),
            p_min_norm=self.p_min_norm.to(dev),
            p_bar=self.p_bar.to(dev),
            op_feats=self.op_feats.to(dev),
            mach_feats=self.mach_feats.to(dev),
            global_feats=self.global_feats.to(dev),
            assigned_mach=self.assigned_mach.to(dev),
            ready_ops_idx=self.ready_ops_idx.to(dev),
            ready_valid=self.ready_valid.to(dev),
            ready_pair_feats=self.ready_pair_feats.to(dev),
            ready_elig_mask=self.ready_elig_mask.to(dev),
            action_mask=self.action_mask.to(dev),
            episode_ids=self.episode_ids.to(dev),
        )


def compute_earliest_insertion_batch(
    mach_start: torch.Tensor,
    mach_end: torch.Tensor,
    mach_count: torch.Tensor,
    ready: torch.Tensor,
    proc: torch.Tensor,
    *,
    tol: float = 1e-9,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized exact earliest-feasible gap insertion.

    Args:
        mach_start: Sorted interval starts ``(..., K_cap)``, unused slots ``+inf``.
        mach_end: Sorted interval ends ``(..., K_cap)``, unused slots ``+inf``.
        mach_count: Number of active intervals ``(...)`` (int32/int64).
        ready: Operation ready time ``(...)``.
        proc: Operation processing duration ``(...)``.
        tol: Feasibility tolerance matching ``solvers.list_scheduler``.

    Returns:
        ``(start, insert_slot, prev_end)`` each matching ``ready``'s shape.
    """
    max_k = int(mach_count.max().item()) if mach_count.numel() > 0 else 0
    if max_k == 0:
        zeros_slot = torch.zeros_like(mach_count, dtype=torch.long)
        zeros_prev = torch.zeros_like(ready)
        return ready.clone(), zeros_slot, zeros_prev

    # Slice to active width max_k + 1 (always <= N) so slot max_k is +inf sentinel.
    cap = int(mach_start.size(-1))
    s_width = min(max_k + 1, cap)
    s_slice = mach_start[..., :s_width]  # (..., W)
    # Build prev_end for slots 0..W-1: [0, e_0, e_1, ..., e_{W-2}]
    zeros = torch.zeros_like(mach_end[..., :1])
    if s_width > 1:
        prev_ends = torch.cat([zeros, mach_end[..., : s_width - 1]], dim=-1)
    else:
        prev_ends = zeros

    cand_start = torch.maximum(ready.unsqueeze(-1), prev_ends)  # (..., W)
    # Slots beyond mach_count are invalid candidates (already covered by slot == mach_count).
    slot_idx = torch.arange(s_width, device=mach_start.device, dtype=torch.long)
    within_count = slot_idx <= mach_count.unsqueeze(-1)
    fits = within_count & ((cand_start + proc.unsqueeze(-1)) <= (s_slice + tol))

    # First True along last dim; fallback to mach_count if cap == max_k and full.
    has_fit = fits.any(dim=-1)
    first_slot = fits.to(torch.int64).argmax(dim=-1)
    insert_slot = torch.where(has_fit, first_slot, mach_count.to(torch.long))
    gather_idx = insert_slot.clamp(max=s_width - 1).unsqueeze(-1)
    chosen_start = cand_start.gather(-1, gather_idx).squeeze(-1)
    chosen_prev_end = prev_ends.gather(-1, gather_idx).squeeze(-1)
    return chosen_start, insert_slot, chosen_prev_end


class BatchedFJSPEnv:
    """High-throughput batched tensor FJSP environment.

    All ``B`` environments share the same point size ``(n_machines, n_jobs,
    avg_operations_per_job)`` and step synchronously in pure tensor operations
    with exact earliest-feasible gap insertion and potential-based reward
    shaping aligned with classic makespan ``C_max``.
    """

    def __init__(
        self,
        env_cfg: EnvConfig,
        n_envs: int = 1,
        *,
        seed: int = 42,
        device: Union[str, torch.device] = "cpu",
        auto_reset: bool = True,
        use_prefetcher: bool = True,
        record_completed_schedules: bool = False,
        n_operations: Optional[int] = None,
        group_size: int = 1,
    ) -> None:
        env_cfg.validate()
        if int(n_envs) <= 0:
            raise ValueError(f"n_envs must be positive, got {n_envs}")
        if int(group_size) <= 0 or int(n_envs) % int(group_size) != 0:
            raise ValueError(
                f"n_envs ({n_envs}) must be divisible by positive group_size ({group_size})"
            )

        self.env_cfg = env_cfg
        self.n_envs = int(n_envs)
        self.group_size = int(group_size)
        self.n_machines = int(env_cfg.n_machines)
        self.n_jobs = int(env_cfg.n_jobs)
        self.avg_operations_per_job = int(env_cfg.avg_operations_per_job)
        self.n_operations = int(n_operations) if n_operations is not None else int(env_cfg.n_operations)
        if self.n_operations <= 0:
            raise ValueError(f"n_operations must be positive, got {self.n_operations}")
        self.n_actions = int(self.n_machines * self.n_operations)
        self.device = torch.device(device)
        self.auto_reset = bool(auto_reset)
        self.record_completed_schedules = bool(record_completed_schedules)

        # MPS lacks float64; CPU/CUDA use float64 for schedule math & tolerance parity.
        self._sched_dtype = torch.float32 if self.device.type == "mps" else torch.float64
        self._tol = 1e-5 if self._sched_dtype == torch.float32 else 1e-9

        self._base_seed = int(seed)
        self._seed_rng = np.random.RandomState(self._base_seed)
        self._prefetcher: Optional[InstancePrefetcher] = None
        if use_prefetcher and auto_reset:
            prefetch_seed = int(self._seed_rng.randint(0, 2**31 - 1))
            self._prefetcher = InstancePrefetcher(env_cfg, seed=prefetch_seed, prefetch_size=max(32, self.n_envs * 4))

        B = self.n_envs
        N = self.n_operations
        M = self.n_machines

        # Static batch tensors
        self.proc_times = torch.zeros((B, N, M), dtype=self._sched_dtype, device=self.device)
        self.proc_times_norm = torch.zeros((B, N, M), dtype=torch.float32, device=self.device)
        self.elig_mask = torch.zeros((B, N, M), dtype=torch.bool, device=self.device)
        self.base_times = torch.zeros((B, N), dtype=self._sched_dtype, device=self.device)
        self.efficiency = torch.zeros((B, N, M), dtype=torch.float32, device=self.device)
        self.adj_pred = torch.zeros((B, N, N), dtype=torch.bool, device=self.device)
        self.dep_type = torch.zeros((B, N, N), dtype=torch.uint8, device=self.device)
        self.job_id = torch.zeros((B, N), dtype=torch.long, device=self.device)
        self.same_job = torch.zeros((B, N, N), dtype=torch.bool, device=self.device)
        self.p_min = torch.zeros((B, N), dtype=self._sched_dtype, device=self.device)
        self.p_min_norm = torch.zeros((B, N), dtype=torch.float32, device=self.device)
        self.p_mean_norm = torch.zeros((B, N), dtype=torch.float32, device=self.device)
        self.p_std_norm = torch.zeros((B, N), dtype=torch.float32, device=self.device)
        self.p_bar = torch.ones((B,), dtype=self._sched_dtype, device=self.device)
        self.p_bar_f32 = torch.ones((B,), dtype=torch.float32, device=self.device)
        self.cp_min = torch.zeros((B, N), dtype=self._sched_dtype, device=self.device)
        self.cp_min_norm = torch.zeros((B, N), dtype=torch.float32, device=self.device)
        self.cp_mean_norm = torch.zeros((B, N), dtype=torch.float32, device=self.device)
        self.in_deg = torch.zeros((B, N), dtype=torch.int32, device=self.device)
        self.in_deg_by_type = torch.zeros((B, N, 3), dtype=torch.float32, device=self.device)
        self.out_deg = torch.zeros((B, N), dtype=torch.float32, device=self.device)
        self.elig_frac = torch.zeros((B, N), dtype=torch.float32, device=self.device)
        self.elig_count = torch.ones((B, N), dtype=torch.float32, device=self.device)
        self.o2o_rel_id = torch.zeros((B, N, N), dtype=torch.int8, device=self.device)
        self.dist_pmin = torch.full((B, N, N), float("-inf"), dtype=self._sched_dtype, device=self.device)

        # Dynamic schedule tensors
        self.scheduled = torch.zeros((B, N), dtype=torch.bool, device=self.device)
        self.assigned_mach = torch.full((B, N), -1, dtype=torch.long, device=self.device)
        self.op_start = torch.zeros((B, N), dtype=self._sched_dtype, device=self.device)
        self.op_end = torch.zeros((B, N), dtype=self._sched_dtype, device=self.device)
        self.op_est = torch.zeros((B, N), dtype=self._sched_dtype, device=self.device)
        self.rem_preds = torch.zeros((B, N), dtype=torch.int32, device=self.device)
        self.rem_preds_by_type = torch.zeros((B, N, 3), dtype=torch.float32, device=self.device)

        self.mach_start = torch.full((B, M, N), float("inf"), dtype=self._sched_dtype, device=self.device)
        self.mach_end = torch.full((B, M, N), float("inf"), dtype=self._sched_dtype, device=self.device)
        self.mach_count = torch.zeros((B, M), dtype=torch.int32, device=self.device)
        self.mach_free = torch.zeros((B, M), dtype=self._sched_dtype, device=self.device)
        self.mach_load = torch.zeros((B, M), dtype=self._sched_dtype, device=self.device)

        self.cmax_partial = torch.zeros((B,), dtype=self._sched_dtype, device=self.device)
        self.lb_current = torch.zeros((B,), dtype=self._sched_dtype, device=self.device)
        self.lb_initial = torch.zeros((B,), dtype=self._sched_dtype, device=self.device)
        self.ep_return = torch.zeros((B,), dtype=self._sched_dtype, device=self.device)
        self.ep_steps = torch.zeros((B,), dtype=torch.int64, device=self.device)

        self._episode_counter = 0
        self.episode_ids = torch.zeros((B,), dtype=torch.long, device=self.device)
        self._static_instances: List[Optional[StaticInstanceData]] = [None] * B
        self._assignment_orders: List[List[Tuple[int, int]]] = [[] for _ in range(B)]
        self.last_completed_schedules: List[Any] = [None] * B
        self.last_completed_instances: List[Any] = [None] * B

        self._batch_arange = torch.arange(B, dtype=torch.long, device=self.device)
        self._op_arange = torch.arange(N, dtype=torch.long, device=self.device)
        self._slot_arange = torch.arange(N, dtype=torch.long, device=self.device)

    def close(self) -> None:
        if self._prefetcher is not None:
            self._prefetcher.close()
            self._prefetcher = None

    def _next_instance(self, seed: Optional[int] = None) -> StaticInstanceData:
        if seed is not None:
            return generate_instance(self.env_cfg, int(seed))
        if self._prefetcher is not None:
            return self._prefetcher.get()
        next_seed = int(self._seed_rng.randint(0, 2**31 - 1))
        return generate_instance(self.env_cfg, next_seed)

    def _load_instances_at(
        self,
        indices: Sequence[int],
        instances: Sequence[StaticInstanceData],
        *,
        episode_ids_override: Optional[Sequence[int]] = None,
    ) -> None:
        if len(indices) == 0:
            return
        idx_t = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        K = len(indices)

        # Stack on CPU then single H2D transfer for speed
        proc_np = np.stack([inst.proc_times for inst in instances], axis=0)
        elig_np = np.stack([inst.elig_mask for inst in instances], axis=0)
        base_np = np.stack([inst.base_times for inst in instances], axis=0)
        eff_np = np.stack([inst.efficiency for inst in instances], axis=0)
        adj_np = np.stack([inst.adj_pred for inst in instances], axis=0)
        dtype_np = np.stack([inst.dep_type for inst in instances], axis=0)
        jid_np = np.stack([inst.job_id for inst in instances], axis=0)
        same_job_np = np.stack([inst.same_job for inst in instances], axis=0)
        pmin_np = np.stack([inst.p_min for inst in instances], axis=0)
        pmean_np = np.stack([inst.p_mean for inst in instances], axis=0)
        pstd_np = np.stack([inst.p_std for inst in instances], axis=0)
        pbar_np = np.array([inst.p_bar for inst in instances], dtype=np.float64)
        cpmin_np = np.stack([inst.cp_min for inst in instances], axis=0)
        cpmean_np = np.stack([inst.cp_mean for inst in instances], axis=0)
        indeg_np = np.stack([inst.in_deg for inst in instances], axis=0)
        indeg_t_np = np.stack([inst.in_deg_by_type for inst in instances], axis=0)
        outdeg_np = np.stack([inst.out_deg for inst in instances], axis=0)
        efrac_np = np.stack([inst.elig_frac for inst in instances], axis=0)
        o2o_np = np.stack([inst.o2o_rel_id for inst in instances], axis=0)
        dist_np = np.stack([inst.dist_pmin for inst in instances], axis=0)

        p_t = torch.as_tensor(proc_np, dtype=self._sched_dtype, device=self.device)
        e_t = torch.as_tensor(elig_np, dtype=torch.bool, device=self.device)
        pbar_t = torch.as_tensor(pbar_np, dtype=self._sched_dtype, device=self.device)
        pbar_f32 = pbar_t.to(torch.float32)

        self.proc_times[idx_t] = p_t
        self.elig_mask[idx_t] = e_t
        self.proc_times_norm[idx_t] = torch.where(
            e_t,
            (p_t / pbar_t[:, None, None]).to(torch.float32),
            torch.zeros(1, dtype=torch.float32, device=self.device),
        )
        self.base_times[idx_t] = torch.as_tensor(base_np, dtype=self._sched_dtype, device=self.device)
        self.efficiency[idx_t] = torch.as_tensor(eff_np, dtype=torch.float32, device=self.device)
        self.adj_pred[idx_t] = torch.as_tensor(adj_np, dtype=torch.bool, device=self.device)
        self.dep_type[idx_t] = torch.as_tensor(dtype_np, dtype=torch.uint8, device=self.device)
        self.job_id[idx_t] = torch.as_tensor(jid_np, dtype=torch.long, device=self.device)
        self.same_job[idx_t] = torch.as_tensor(same_job_np, dtype=torch.bool, device=self.device)

        pmin_t = torch.as_tensor(pmin_np, dtype=self._sched_dtype, device=self.device)
        pmean_t = torch.as_tensor(pmean_np, dtype=self._sched_dtype, device=self.device)
        pstd_t = torch.as_tensor(pstd_np, dtype=self._sched_dtype, device=self.device)
        cpmin_t = torch.as_tensor(cpmin_np, dtype=self._sched_dtype, device=self.device)
        cpmean_t = torch.as_tensor(cpmean_np, dtype=self._sched_dtype, device=self.device)

        self.p_min[idx_t] = pmin_t
        self.p_min_norm[idx_t] = (pmin_t / pbar_t[:, None]).to(torch.float32)
        self.p_mean_norm[idx_t] = (pmean_t / pbar_t[:, None]).to(torch.float32)
        self.p_std_norm[idx_t] = (pstd_t / pbar_t[:, None]).to(torch.float32)
        self.p_bar[idx_t] = pbar_t
        self.p_bar_f32[idx_t] = pbar_f32
        self.cp_min[idx_t] = cpmin_t
        self.cp_min_norm[idx_t] = (cpmin_t / pbar_t[:, None]).to(torch.float32)
        self.cp_mean_norm[idx_t] = (cpmean_t / pbar_t[:, None]).to(torch.float32)

        indeg_t = torch.as_tensor(indeg_np, dtype=torch.int32, device=self.device)
        indeg_type_t = torch.as_tensor(indeg_t_np, dtype=torch.float32, device=self.device)
        self.in_deg[idx_t] = indeg_t
        self.in_deg_by_type[idx_t] = indeg_type_t
        self.out_deg[idx_t] = torch.as_tensor(outdeg_np, dtype=torch.float32, device=self.device)
        self.elig_frac[idx_t] = torch.as_tensor(efrac_np, dtype=torch.float32, device=self.device)
        self.elig_count[idx_t] = e_t.sum(dim=2).to(torch.float32).clamp(min=1.0)
        self.o2o_rel_id[idx_t] = torch.as_tensor(o2o_np, dtype=torch.int8, device=self.device)
        self.dist_pmin[idx_t] = torch.as_tensor(dist_np, dtype=self._sched_dtype, device=self.device)

        # Reset dynamic schedule tensors for indices
        self.scheduled[idx_t] = False
        self.assigned_mach[idx_t] = -1
        self.op_start[idx_t] = 0.0
        self.op_end[idx_t] = 0.0
        self.op_est[idx_t] = 0.0
        self.rem_preds[idx_t] = indeg_t
        self.rem_preds_by_type[idx_t] = indeg_type_t

        self.mach_start[idx_t] = float("inf")
        self.mach_end[idx_t] = float("inf")
        self.mach_count[idx_t] = 0
        self.mach_free[idx_t] = 0.0
        self.mach_load[idx_t] = 0.0

        self.cmax_partial[idx_t] = 0.0
        work_s = pmin_t.sum(dim=1)
        b_cp = cpmin_t.max(dim=1).values if self.n_operations > 0 else torch.zeros_like(work_s)
        b_work = work_s / float(self.n_machines)
        lb0 = torch.maximum(b_cp, b_work)
        self.lb_current[idx_t] = lb0
        self.lb_initial[idx_t] = lb0
        self.ep_return[idx_t] = 0.0
        self.ep_steps[idx_t] = 0

        if episode_ids_override is not None:
            new_ids = torch.as_tensor(episode_ids_override, dtype=torch.long, device=self.device)
        else:
            new_ids = torch.arange(
                self._episode_counter,
                self._episode_counter + K,
                dtype=torch.long,
                device=self.device,
            )
            self._episode_counter += K
        self.episode_ids[idx_t] = new_ids
        for slot, inst in zip(indices, instances):
            self._static_instances[int(slot)] = inst
            self._assignment_orders[int(slot)] = []

    def reset(
        self,
        *,
        seeds: Optional[Sequence[int]] = None,
        instances: Optional[Sequence[StaticInstanceData]] = None,
    ) -> BatchedObs:
        """Reset all ``B`` environments and return initial ``BatchedObs``."""
        g = self.group_size
        n_groups = self.n_envs // g
        ep_ids_override: Optional[List[int]] = None
        base_group_insts: Optional[List[StaticInstanceData]] = None
        if instances is not None:
            if g > 1 and len(instances) == n_groups:
                base_group_insts = list(instances)
            elif len(instances) == self.n_envs:
                inst_list = list(instances)
            else:
                raise ValueError(f"Expected {self.n_envs} instances, got {len(instances)}")
        elif seeds is not None:
            if g > 1 and len(seeds) == n_groups:
                base_group_insts = [self._next_instance(int(s)) for s in seeds]
            elif len(seeds) == self.n_envs:
                inst_list = [self._next_instance(int(s)) for s in seeds]
            else:
                raise ValueError(f"Expected {self.n_envs} seeds, got {len(seeds)}")
        elif g > 1:
            base_group_insts = [self._next_instance(None) for _ in range(n_groups)]
        else:
            inst_list = [self._next_instance(None) for _ in range(self.n_envs)]

        if base_group_insts is not None:
            ep_ids_override = []
            inst_list = []
            for inst in base_group_insts:
                eid = self._episode_counter
                self._episode_counter += 1
                inst_list.extend([inst] * g)
                ep_ids_override.extend([eid] * g)

        self._load_instances_at(
            list(range(self.n_envs)),
            inst_list,
            episode_ids_override=ep_ids_override,
        )
        return self.build_obs()

    def reset_done(
        self,
        done_mask: torch.Tensor,
        *,
        seeds: Optional[Sequence[int]] = None,
    ) -> BatchedObs:
        """Reset only environments where ``done_mask`` is True."""
        indices = torch.nonzero(done_mask, as_tuple=False).view(-1).tolist()
        if indices:
            ep_ids_override: Optional[List[int]] = None
            if seeds is not None:
                if len(seeds) != len(indices):
                    raise ValueError("seeds length must match done count")
                inst_list = [self._next_instance(int(s)) for s in seeds]
            elif self.group_size > 1:
                g = self.group_size
                group_insts: Dict[int, Tuple[StaticInstanceData, int]] = {}
                inst_list = []
                ep_ids_override = []
                for idx in indices:
                    gid = int(idx) // g
                    pair = group_insts.get(gid)
                    if pair is None:
                        eid = self._episode_counter
                        self._episode_counter += 1
                        pair = (self._next_instance(None), eid)
                        group_insts[gid] = pair
                    inst_list.append(pair[0])
                    ep_ids_override.append(pair[1])
            else:
                inst_list = [self._next_instance(None) for _ in indices]
            self._load_instances_at(
                indices,
                inst_list,
                episode_ids_override=ep_ids_override,
            )
        return self.build_obs()

    def _compute_frontier_state(self):
        """Compute active frontier clock ``t_0``, multi-hop ``est_prop``, and ``lb_prop``."""
        B = self.n_envs
        N = self.n_operations
        M = self.n_machines

        ready = self.ready_ops_mask()  # (B, N)
        unsched = ~self.scheduled  # (B, N)
        any_unsched = unsched.any(dim=1)  # (B,)

        ready_counts = ready.sum(dim=1)
        r_cap = min(max(self.n_jobs, int(ready_counts.max().item()), 1), N)
        ready_scores = torch.where(
            ready, N - self._op_arange.unsqueeze(0), -self._op_arange.unsqueeze(0) - 1
        )
        top_vals, ready_ops_idx = torch.topk(
            ready_scores, k=r_cap, dim=1, largest=True, sorted=True
        )
        ready_valid = top_vals >= 0  # (B, r_cap)

        idx_expand = ready_ops_idx.unsqueeze(-1).expand(B, r_cap, M)
        proc_mr = self.proc_times.gather(1, idx_expand).transpose(1, 2)  # (B, M, r_cap)
        elig_mr = self.elig_mask.gather(1, idx_expand).transpose(1, 2) & ready_valid.unsqueeze(1)

        ready_est = self.op_est.gather(1, ready_ops_idx)  # (B, r_cap)
        est_mr = ready_est.unsqueeze(1).expand(B, M, r_cap)
        ms_exp = self.mach_start.unsqueeze(2).expand(B, M, r_cap, N)
        me_exp = self.mach_end.unsqueeze(2).expand(B, M, r_cap, N)
        mc_exp = self.mach_count.unsqueeze(2).expand(B, M, r_cap)

        s_mr, _slot_mr, prev_end_mr = compute_earliest_insertion_batch(
            ms_exp, me_exp, mc_exp, est_mr, proc_mr, tol=self._tol
        )
        e_mr = s_mr + proc_mr

        inf_t = torch.full((), float("inf"), dtype=self._sched_dtype, device=self.device)
        ninf_t = torch.full((), float("-inf"), dtype=self._sched_dtype, device=self.device)
        zeros_s = torch.zeros((), dtype=self._sched_dtype, device=self.device)

        s_mr_valid = torch.where(elig_mr, s_mr, inf_t)
        has_any_ready = elig_mr.any(dim=(1, 2))
        t_0 = torch.where(
            has_any_ready,
            s_mr_valid.amin(dim=(1, 2)),
            torch.zeros((B,), dtype=self._sched_dtype, device=self.device),
        )

        # Machine-aware root starts s0 -> single-kernel multi-hop EST propagation
        s0 = torch.where(unsched, self.op_est, ninf_t)
        ready_has_elig = ready_valid & elig_mr.any(dim=1)
        min_s_ready = torch.where(ready_has_elig, s_mr_valid.min(dim=1).values, ninf_t)
        s0_ready = torch.full_like(s0, ninf_t)
        s0_ready.scatter_(1, ready_ops_idx, min_s_ready)
        s0 = torch.maximum(s0, s0_ready)

        est_prop = torch.where(
            unsched,
            (s0.unsqueeze(2) + self.dist_pmin).max(dim=1).values,
            zeros_s,
        )

        rem_work = (self.p_min * unsched.to(self._sched_dtype)).sum(dim=1)
        max_k = int(self.mach_count.max().item()) if self.mach_count.numel() > 0 else 0
        if max_k == 0:
            busy_after_t0 = torch.zeros((B, M), dtype=self._sched_dtype, device=self.device)
            s_slice = self.mach_start[:, :, :0]
            prev_e = s_slice
            valid_slot = torch.zeros((B, M, 0), dtype=torch.bool, device=self.device)
        else:
            s_slice = self.mach_start[:, :, :max_k]
            zeros_m = torch.zeros((B, M, 1), dtype=self._sched_dtype, device=self.device)
            prev_e = (
                torch.cat([zeros_m, self.mach_end[:, :, : max_k - 1]], dim=-1)
                if max_k > 1
                else zeros_m
            )
            slot_k = torch.arange(max_k, device=self.device, dtype=torch.int32)
            valid_slot = slot_k[None, None, :] < self.mach_count.unsqueeze(-1)
            s_fin = torch.where(valid_slot, s_slice, zeros_s)
            e_fin = torch.where(valid_slot, self.mach_end[:, :, :max_k], zeros_s)
            busy_after_t0 = torch.where(
                valid_slot,
                (e_fin - torch.maximum(s_fin, t_0[:, None, None])).clamp(min=0.0),
                zeros_s,
            ).sum(dim=-1)

        b_work_frontier = torch.where(
            any_unsched,
            t_0 + (busy_after_t0.sum(dim=1) + rem_work) / float(M),
            self.cmax_partial,
        )
        b_cp = torch.where(
            any_unsched,
            torch.where(unsched, est_prop + self.cp_min, zeros_s).max(dim=1).values,
            zeros_s,
        )
        lb_prop = torch.maximum(self.cmax_partial, torch.maximum(b_cp, b_work_frontier))

        return (
            ready,
            unsched,
            ready_ops_idx,
            ready_valid,
            proc_mr,
            elig_mr,
            ready_has_elig,
            s_mr,
            e_mr,
            prev_end_mr,
            t_0,
            est_prop,
            rem_work,
            b_work_frontier,
            lb_prop,
            max_k,
            s_slice,
            prev_e,
            valid_slot,
        )

    def _compute_lb(self) -> torch.Tensor:
        """Exact lower-bound potential LB(s) on partial schedule."""
        return self._compute_frontier_state()[14]

    def ready_ops_mask(self) -> torch.Tensor:
        """Boolean ``(B, N)`` mask of unscheduled ops with zero unscheduled predecessors."""
        return (~self.scheduled) & (self.rem_preds == 0)

    def action_mask_tensor(self) -> torch.Tensor:
        """Boolean ``(B, M * N)`` action mask in machine-major flat layout."""
        ready = self.ready_ops_mask()
        # elig_mask is (B, N, M); transpose to (B, M, N) -> flatten
        return (self.elig_mask & ready.unsqueeze(-1)).transpose(1, 2).reshape(self.n_envs, self.n_actions)

    def build_obs(self, *, _frontier: Optional[Tuple[Any, ...]] = None) -> BatchedObs:
        """Construct contiguous ``BatchedObs`` from current tensor state."""
        B = self.n_envs
        M = self.n_machines
        pbar = self.p_bar[:, None]

        (
            ready,
            unsched,
            ready_ops_idx,
            ready_valid,
            proc_mr,
            elig_mr,
            ready_has_elig,
            s_mr,
            e_mr,
            prev_end_mr,
            t_0,
            est_prop,
            rem_work,
            b_work_frontier,
            lb_prop,
            max_k,
            s_slice,
            prev_e,
            valid_slot,
        ) = _frontier if _frontier is not None else self._compute_frontier_state()

        ready_f = ready.to(torch.float32)
        unsched_f = unsched.to(torch.float32)
        t0_op = t_0[:, None]

        # 15 frontier-relative operation features (zeroed for scheduled ops)
        tau_est = ((est_prop - t0_op) / pbar).to(torch.float32)
        float_u = ((lb_prop[:, None] - (est_prop + self.cp_min)) / pbar).to(torch.float32)
        is_critical = (float_u <= 0.05).to(torch.float32)
        inv_elig = 1.0 / self.elig_count
        rem_p = self.rem_preds_by_type / (self.rem_preds_by_type + 1.0)
        out_deg_r = self.out_deg / (self.out_deg + 1.0)

        op_feats = torch.stack(
            [
                ready_f,
                tau_est,
                self.p_min_norm,
                self.p_mean_norm,
                self.p_std_norm,
                self.cp_min_norm,
                self.cp_mean_norm,
                float_u,
                is_critical,
                inv_elig,
                self.elig_frac,
                rem_p[:, :, 0],
                rem_p[:, :, 1],
                rem_p[:, :, 2],
                out_deg_r,
            ],
            dim=-1,
        )
        op_feats = op_feats * unsched_f.unsqueeze(-1)

        # 8 frontier-relative machine features
        mach_free_eff = torch.maximum(self.mach_free, t0_op)
        mach_free_tau = ((mach_free_eff - t0_op) / pbar).to(torch.float32)
        mach_load_mean = self.mach_load.mean(dim=1, keepdim=True)
        mach_load_centered = ((self.mach_load - mach_load_mean) / pbar).to(torch.float32)

        ready_compat = self.elig_mask & ready.unsqueeze(-1)  # (B, N, M)
        ready_total = ready_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)
        ready_compat_ratio = ready_compat.sum(dim=1).to(torch.float32) / ready_total  # (B, M)
        has_ready_m = ready_compat.any(dim=1)  # (B, M)

        inf_s = torch.full((), float("inf"), dtype=self._sched_dtype, device=self.device)
        p_ready_raw = torch.where(ready_compat, self.proc_times, inf_s)
        min_ready_proc_raw = torch.where(
            has_ready_m,
            p_ready_raw.min(dim=1).values,
            torch.zeros((B, M), dtype=self._sched_dtype, device=self.device),
        )
        min_ready_proc_norm = torch.where(
            has_ready_m,
            (min_ready_proc_raw / pbar).to(torch.float32),
            torch.zeros((B, M), dtype=torch.float32, device=self.device),
        )

        if max_k == 0:
            usable_largest_gap = torch.zeros((B, M), dtype=torch.float32, device=self.device)
            usable_total_gap = torch.zeros((B, M), dtype=torch.float32, device=self.device)
        else:
            g_start = torch.maximum(prev_e, t_0[:, None, None])
            raw_gap = (s_slice - g_start).clamp(min=0.0)
            usable_mask = (
                valid_slot
                & has_ready_m.unsqueeze(-1)
                & (raw_gap >= (min_ready_proc_raw.unsqueeze(-1) - self._tol))
            )
            zeros_g = torch.zeros_like(raw_gap)
            u_gaps = torch.where(usable_mask, raw_gap, zeros_g)
            usable_largest_gap = (u_gaps.max(dim=-1).values / pbar).to(torch.float32)
            usable_total_gap = (u_gaps.sum(dim=-1) / pbar).to(torch.float32)

        # Float-weighted unscheduled demand pressure per machine
        active_elig_f = (self.elig_mask & unsched.unsqueeze(-1)).to(torch.float32)  # (B, N, M)
        op_urgency = torch.exp(-float_u.clamp(min=0.0)) * unsched_f  # (B, N)
        weighted_p = (
            self.proc_times_norm
            * active_elig_f
            * (op_urgency / self.elig_count).unsqueeze(-1)
        )
        float_demand = weighted_p.sum(dim=1)  # (B, M)
        demand_mean = float_demand.mean(dim=1, keepdim=True)
        rel_demand = torch.where(
            demand_mean > 1e-9,
            float_demand / demand_mean.clamp(min=1e-9),
            torch.zeros_like(float_demand),
        )

        mach_feats = torch.stack(
            [
                mach_free_tau,
                mach_load_centered,
                usable_largest_gap,
                usable_total_gap,
                ready_compat_ratio,
                min_ready_proc_norm,
                float_demand,
                rel_demand,
            ],
            dim=-1,
        )

        # 4 scale- and shift-invariant global features
        cmax_tau = ((self.cmax_partial - t_0) / self.p_bar).to(torch.float32)
        lb_tau = ((lb_prop - t_0) / self.p_bar).to(torch.float32)
        rem_work_g = (rem_work / (float(M) * self.p_bar)).to(torch.float32)
        unsched_ratio_g = unsched_f.sum(dim=1) / float(max(M, 1))
        global_feats = torch.stack([cmax_tau, lb_tau, rem_work_g, unsched_ratio_g], dim=-1)

        # 8 candidate pair features (B, M, r_cap, 8)
        ready_cp_min = self.cp_min.gather(1, ready_ops_idx)  # (B, r_cap)
        ready_p_min = self.p_min.gather(1, ready_ops_idx)  # (B, r_cap)

        pbar_mr = self.p_bar[:, None, None]
        t0_mr = t_0[:, None, None]
        lb_mr = lb_prop[:, None, None]
        mfree_mr = self.mach_free.unsqueeze(-1)
        mcount_pos = (self.mach_count > 0).unsqueeze(-1)

        f0 = ((s_mr - t0_mr) / pbar_mr).to(torch.float32)
        f1 = ((e_mr - t0_mr) / pbar_mr).to(torch.float32)
        f2 = (((e_mr <= mfree_mr + self._tol) & mcount_pos) & elig_mr).to(torch.float32)
        f3 = ((s_mr - torch.maximum(prev_end_mr, t0_mr)).clamp(min=0.0) / pbar_mr).to(torch.float32)
        f4 = (proc_mr / ready_p_min.unsqueeze(1).clamp(min=1e-6) - 1.0).to(torch.float32)

        e_mr_valid = torch.where(elig_mr, e_mr, inf_s)
        min_e_r = torch.where(
            ready_has_elig,
            e_mr_valid.min(dim=1).values,
            torch.zeros_like(ready_p_min),
        ).unsqueeze(1)
        f5 = ((e_mr - min_e_r) / pbar_mr).to(torch.float32)

        est_finish_cp = e_mr + (ready_cp_min - ready_p_min).unsqueeze(1)
        f6 = ((lb_mr - est_finish_cp) / pbar_mr).to(torch.float32)

        path_push = (est_finish_cp - lb_mr).clamp(min=0.0)
        work_lb_after = b_work_frontier[:, None, None] + (proc_mr - ready_p_min.unsqueeze(1)) / float(M)
        work_push = (work_lb_after - lb_mr).clamp(min=0.0)
        f7 = (torch.maximum(path_push, work_push) / pbar_mr).to(torch.float32)

        ready_pair_feats = torch.stack([f0, f1, f2, f3, f4, f5, f6, f7], dim=-1)
        ready_pair_feats = torch.where(
            elig_mr.unsqueeze(-1),
            ready_pair_feats,
            torch.zeros(1, dtype=torch.float32, device=self.device),
        )

        action_mask = (self.elig_mask & ready.unsqueeze(-1)).transpose(1, 2).reshape(B, self.n_actions)

        return BatchedObs(
            proc_times_norm=self.proc_times_norm,
            elig_mask=self.elig_mask,
            o2o_rel_id=self.o2o_rel_id,
            p_min_norm=self.p_min_norm,
            p_bar=self.p_bar_f32,
            op_feats=op_feats,
            mach_feats=mach_feats,
            global_feats=global_feats,
            assigned_mach=self.assigned_mach.clone(),
            ready_ops_idx=ready_ops_idx,
            ready_valid=ready_valid,
            ready_pair_feats=ready_pair_feats,
            ready_elig_mask=elig_mr,
            action_mask=action_mask,
            episode_ids=self.episode_ids.clone(),
        )

    def step(
        self,
        actions: Union[torch.Tensor, np.ndarray, Sequence[int]],
    ) -> Tuple[BatchedObs, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Execute one vectorized scheduling step for all ``B`` environments.

        Args:
            actions: Flat discrete actions ``machine * n_operations + operation`` of shape ``(B,)``.

        Returns:
            ``(obs, rewards, dones, info)`` with potential-based rewards
            ``Phi(s') - Phi(s)`` where ``Phi(s) = -LB(s) / p_bar``.
        """
        act_t = torch.as_tensor(actions, dtype=torch.long, device=self.device).view(-1)
        if act_t.numel() != self.n_envs:
            raise ValueError(f"Expected {self.n_envs} actions, got {act_t.numel()}")

        N = self.n_operations
        B = self.n_envs
        b_idx = self._batch_arange

        if bool(((act_t < 0) | (act_t >= self.n_actions)).any().item()):
            bad = int(act_t[(act_t < 0) | (act_t >= self.n_actions)][0].item())
            raise ValueError(f"Invalid action index {bad} outside [0, {self.n_actions})")

        machines = torch.div(act_t, N, rounding_mode="floor")
        operations = act_t % N

        # Validate mask
        is_ready = self.ready_ops_mask()[b_idx, operations]
        is_elig = self.elig_mask[b_idx, operations, machines]
        valid = is_ready & is_elig
        if not bool(valid.all().item()):
            bad_b = int(torch.nonzero(~valid, as_tuple=False)[0].item())
            m_bad = int(machines[bad_b].item())
            o_bad = int(operations[bad_b].item())
            raise ValueError(
                f"Invalid action at env {bad_b}: (m:{m_bad}, op:{o_bad}); "
                f"ready={bool(is_ready[bad_b].item())}, elig={bool(is_elig[bad_b].item())}"
            )

        if self.record_completed_schedules:
            m_list = machines.detach().cpu().tolist()
            o_list = operations.detach().cpu().tolist()
            for i in range(B):
                self._assignment_orders[i].append((int(o_list[i]), int(m_list[i])))

        lb_before = self.lb_current.clone()

        # Compute exact gap insertion on chosen (b, m, op)
        proc = self.proc_times[b_idx, operations, machines]  # (B,)
        ready = self.op_est[b_idx, operations]  # (B,)
        m_start = self.mach_start[b_idx, machines]  # (B, N)
        m_end = self.mach_end[b_idx, machines]  # (B, N)
        m_cnt = self.mach_count[b_idx, machines]  # (B,)

        start, insert_slot, _prev_e = compute_earliest_insertion_batch(
            m_start, m_end, m_cnt, ready, proc, tol=self._tol
        )
        end = start + proc

        # Shift intervals >= insert_slot right by 1 and write (start, end)
        slot_grid = self._slot_arange.unsqueeze(0)  # (1, N)
        ins_exp = insert_slot.unsqueeze(1)  # (B, 1)
        prev_s = torch.cat(
            [torch.full((B, 1), float("inf"), dtype=self._sched_dtype, device=self.device), m_start[:, :-1]],
            dim=1,
        )
        prev_e = torch.cat(
            [torch.full((B, 1), float("inf"), dtype=self._sched_dtype, device=self.device), m_end[:, :-1]],
            dim=1,
        )
        new_m_start = torch.where(slot_grid > ins_exp, prev_s, m_start)
        new_m_end = torch.where(slot_grid > ins_exp, prev_e, m_end)
        new_m_start[b_idx, insert_slot] = start
        new_m_end[b_idx, insert_slot] = end

        self.mach_start[b_idx, machines] = new_m_start
        self.mach_end[b_idx, machines] = new_m_end
        self.mach_count[b_idx, machines] = m_cnt + 1
        self.mach_free[b_idx, machines] = torch.maximum(self.mach_free[b_idx, machines], end)
        self.mach_load[b_idx, machines] = self.mach_load[b_idx, machines] + proc

        # Update operation state
        self.scheduled[b_idx, operations] = True
        self.assigned_mach[b_idx, operations] = machines
        self.op_start[b_idx, operations] = start
        self.op_end[b_idx, operations] = end

        # Update successor EST and remaining predecessor counts in O(1)
        succ_mask = self.adj_pred[b_idx, operations, :]  # (B, N)
        self.op_est = torch.where(succ_mask, torch.maximum(self.op_est, end.unsqueeze(1)), self.op_est)
        self.rem_preds = self.rem_preds - succ_mask.to(torch.int32)
        succ_dtype = self.dep_type[b_idx, operations, :]  # (B, N) in {0, 1, 2, 3}
        for dt_code in (1, 2, 3):
            dec = (succ_dtype == dt_code).to(torch.float32)
            self.rem_preds_by_type[:, :, dt_code - 1] = (
                self.rem_preds_by_type[:, :, dt_code - 1] - dec
            ).clamp(min=0.0)

        # Update Cmax, LB, and telescoping reward
        self.cmax_partial = torch.maximum(self.cmax_partial, end)
        frontier = self._compute_frontier_state()
        lb_after = frontier[14]
        self.lb_current = lb_after

        rewards_sched = -(lb_after - lb_before) / self.p_bar
        rewards = rewards_sched.to(torch.float32)
        self.ep_return = self.ep_return + rewards_sched
        self.ep_steps = self.ep_steps + 1

        dones = self.scheduled.all(dim=1)
        # Dead-end detection (should never happen for DAG topological masking)
        no_valid = (~dones) & (~self.ready_ops_mask().any(dim=1))
        failed = no_valid
        if bool(failed.any().item()):
            dones = dones | failed

        makespans = torch.where(
            dones & (~failed),
            self.cmax_partial,
            torch.full((B,), float("inf"), dtype=self._sched_dtype, device=self.device),
        )
        ep_returns = self.ep_return.clone()
        ep_lengths = self.ep_steps.clone()
        success = dones & (~failed)
        lb0_out = self.lb_initial.clone()
        pbar_out = self.p_bar.clone()

        if self.record_completed_schedules and bool(dones.any().item()):
            for idx in torch.nonzero(dones, as_tuple=False).view(-1).tolist():
                self.last_completed_schedules[idx] = self.get_schedule_result(idx)
                self.last_completed_instances[idx] = self.get_instance(idx)

        info: Dict[str, Any] = {
            "makespans": makespans,
            "episode_returns": ep_returns,
            "episode_lengths": ep_lengths,
            "success": success,
            "terminal_lb0": lb0_out,
            "terminal_p_bar": pbar_out,
        }

        if self.auto_reset and bool(dones.any().item()):
            obs = self.reset_done(dones)
        else:
            obs = self.build_obs(_frontier=frontier)
        return obs, rewards, dones, info

    def get_instance(self, env_idx: int = 0):
        """Return ``FJSPInstance`` for environment slot ``env_idx``."""
        inst = self._static_instances[int(env_idx)]
        if inst is None:
            raise ValueError(f"Environment slot {env_idx} has not been reset")
        return static_to_fjsp_instance(inst)

    def get_schedule_result(self, env_idx: int = 0):
        """Return ``MilpResult`` from the current schedule of slot ``env_idx``."""
        from solvers.milp import MilpResult

        idx = int(env_idx)
        if not bool(self.scheduled[idx].all().item()):
            return MilpResult(status="Incomplete", makespan=float("inf"), solve_time_s=0.0)
        machs = self.assigned_mach[idx].detach().cpu().tolist()
        starts = self.op_start[idx].detach().cpu().tolist()
        cmax = float(self.cmax_partial[idx].item())
        assignment = tuple((i, int(machs[i])) for i in range(self.n_operations))
        return MilpResult(
            status="Feasible",
            makespan=cmax,
            solve_time_s=0.0,
            assignment=assignment,
            starts=tuple(float(s) for s in starts),
        )


__all__ = [
    "BatchedFJSPEnv",
    "BatchedObs",
    "GLOBAL_FEATURE_DIM",
    "MACH_FEATURE_DIM",
    "OP_FEATURE_DIM",
    "PAIR_FEATURE_DIM",
    "compute_earliest_insertion_batch",
]
