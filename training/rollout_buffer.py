"""Contiguous tensor rollout buffer with episode-indexed static instance storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional

import torch

from envs.batched_fjsp_env import (
    GLOBAL_FEATURE_DIM,
    MACH_FEATURE_DIM,
    OP_FEATURE_DIM,
    PAIR_FEATURE_DIM,
    BatchedObs,
)


@dataclass
class RolloutMinibatch:
    """One shuffled minibatch for PPO SGD."""

    obs: BatchedObs
    cand_actions: torch.Tensor  # int64[M_B]
    old_log_probs: torch.Tensor  # float32[M_B]
    old_values: torch.Tensor  # float32[M_B]
    advantages: torch.Tensor  # float32[M_B]
    returns: torch.Tensor  # float32[M_B]
    slim_winner_mask: torch.Tensor  # bool[M_B]


class TensorRolloutBuffer:
    """Zero-aliasing flat tensor rollout buffer on device.

    Dynamic step observations are stored in contiguous ``(T, B, ...)`` buffers.
    Immutable per-episode topology tensors (``proc_times_norm``, ``elig_mask``,
    ``o2o_rel_id``, ``p_min_norm``, ``p_bar``) are stored once per unique
    episode ID in a compact episode table and gathered per minibatch.
    """

    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        n_operations: int,
        n_machines: int,
        r_cap: int,
        device: torch.device,
    ) -> None:
        self.n_steps = int(n_steps)
        self.n_envs = int(n_envs)
        self.n_operations = int(n_operations)
        self.n_machines = int(n_machines)
        self.r_cap = max(1, int(r_cap))
        self.device = device
        self.pos = 0
        self.full = False

        T, B, N, M, R = self.n_steps, self.n_envs, self.n_operations, self.n_machines, self.r_cap

        self.op_feats = torch.zeros((T, B, N, OP_FEATURE_DIM), dtype=torch.float32, device=device)
        self.mach_feats = torch.zeros((T, B, M, MACH_FEATURE_DIM), dtype=torch.float32, device=device)
        self.global_feats = torch.zeros((T, B, GLOBAL_FEATURE_DIM), dtype=torch.float32, device=device)
        self.assigned_mach = torch.zeros((T, B, N), dtype=torch.int64, device=device)
        self.ready_ops_idx = torch.zeros((T, B, R), dtype=torch.int64, device=device)
        self.ready_valid = torch.zeros((T, B, R), dtype=torch.bool, device=device)
        self.ready_pair_feats = torch.zeros((T, B, M, R, PAIR_FEATURE_DIM), dtype=torch.float32, device=device)
        self.ready_elig_mask = torch.zeros((T, B, M, R), dtype=torch.bool, device=device)
        self.ep_slots = torch.zeros((T, B), dtype=torch.int64, device=device)

        self.cand_m = torch.zeros((T, B), dtype=torch.int64, device=device)
        self.cand_r = torch.zeros((T, B), dtype=torch.int64, device=device)
        self.log_probs = torch.zeros((T, B), dtype=torch.float32, device=device)
        self.values = torch.zeros((T, B), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((T, B), dtype=torch.float32, device=device)
        self.dones = torch.zeros((T, B), dtype=torch.bool, device=device)
        self.ep_makespans = torch.full((T, B), float("inf"), dtype=torch.float32, device=device)
        self.ep_success = torch.zeros((T, B), dtype=torch.bool, device=device)

        self.advantages = torch.zeros((T, B), dtype=torch.float32, device=device)
        self.returns = torch.zeros((T, B), dtype=torch.float32, device=device)
        self.slim_winner_mask = torch.zeros((T, B), dtype=torch.bool, device=device)

        # Static instance table indexed by ep_slot
        self._ep_id_to_slot: Dict[int, int] = {}
        self._static_proc: List[torch.Tensor] = []
        self._static_elig: List[torch.Tensor] = []
        self._static_o2o: List[torch.Tensor] = []
        self._static_pmin: List[torch.Tensor] = []
        self._static_pbar: List[torch.Tensor] = []
        self._table_proc: torch.Tensor | None = None
        self._table_elig: torch.Tensor | None = None
        self._table_o2o: torch.Tensor | None = None
        self._table_pmin: torch.Tensor | None = None
        self._table_pbar: torch.Tensor | None = None

    def reset(self) -> None:
        self.pos = 0
        self.full = False
        self.slim_winner_mask.zero_()
        self._ep_id_to_slot.clear()
        self._static_proc.clear()
        self._static_elig.clear()
        self._static_o2o.clear()
        self._static_pmin.clear()
        self._static_pbar.clear()
        self._table_proc = None
        self._table_elig = None
        self._table_o2o = None
        self._table_pmin = None
        self._table_pbar = None

    def _expand_r_cap(self, new_r: int) -> None:
        T, B, M = self.n_steps, self.n_envs, self.n_machines
        old_r = self.r_cap
        if new_r <= old_r:
            return
        new_idx = torch.zeros((T, B, new_r), dtype=torch.int64, device=self.device)
        new_val = torch.zeros((T, B, new_r), dtype=torch.bool, device=self.device)
        new_pf = torch.zeros((T, B, M, new_r, PAIR_FEATURE_DIM), dtype=torch.float32, device=self.device)
        new_em = torch.zeros((T, B, M, new_r), dtype=torch.bool, device=self.device)
        new_idx[:, :, :old_r] = self.ready_ops_idx
        new_val[:, :, :old_r] = self.ready_valid
        new_pf[:, :, :, :old_r, :] = self.ready_pair_feats
        new_em[:, :, :, :old_r] = self.ready_elig_mask
        self.ready_ops_idx = new_idx
        self.ready_valid = new_val
        self.ready_pair_feats = new_pf
        self.ready_elig_mask = new_em
        self.r_cap = int(new_r)

    def _register_episodes(self, obs: BatchedObs) -> torch.Tensor:
        ep_ids = obs.episode_ids.detach().cpu().tolist()
        slots = torch.empty((len(ep_ids),), dtype=torch.int64, device=self.device)
        for i, eid in enumerate(ep_ids):
            slot = self._ep_id_to_slot.get(eid)
            if slot is None:
                slot = len(self._static_proc)
                self._ep_id_to_slot[eid] = slot
                self._static_proc.append(obs.proc_times_norm[i].detach().clone())
                self._static_elig.append(obs.elig_mask[i].detach().clone())
                self._static_o2o.append(obs.o2o_rel_id[i].detach().clone())
                self._static_pmin.append(obs.p_min_norm[i].detach().clone())
                self._static_pbar.append(obs.p_bar[i].detach().clone())
            slots[i] = slot
        return slots

    def add(
        self,
        obs: BatchedObs,
        cand_actions: torch.Tensor,
        log_probs: torch.Tensor,
        values: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        *,
        makespans: Optional[torch.Tensor] = None,
        success: Optional[torch.Tensor] = None,
    ) -> None:
        """Copy one vectorized rollout step into contiguous buffer slice ``pos``."""
        if self.pos >= self.n_steps:
            raise RuntimeError("Rollout buffer is full")
        t = self.pos
        r_obs = obs.r_max
        if r_obs > self.r_cap:
            self._expand_r_cap(r_obs)

        self.op_feats[t].copy_(obs.op_feats)
        self.mach_feats[t].copy_(obs.mach_feats)
        self.global_feats[t].copy_(obs.global_feats)
        self.assigned_mach[t].copy_(obs.assigned_mach)

        self.ready_ops_idx[t].zero_()
        self.ready_valid[t].zero_()
        self.ready_pair_feats[t].zero_()
        self.ready_elig_mask[t].zero_()
        self.ready_ops_idx[t, :, :r_obs].copy_(obs.ready_ops_idx)
        self.ready_valid[t, :, :r_obs].copy_(obs.ready_valid)
        self.ready_pair_feats[t, :, :, :r_obs, :].copy_(obs.ready_pair_feats)
        self.ready_elig_mask[t, :, :, :r_obs].copy_(obs.ready_elig_mask)

        self.ep_slots[t].copy_(self._register_episodes(obs))

        self.cand_m[t].copy_(torch.div(cand_actions, r_obs, rounding_mode="floor"))
        self.cand_r[t].copy_(cand_actions % r_obs)
        self.log_probs[t].copy_(log_probs.detach())
        self.values[t].copy_(values.detach())
        self.rewards[t].copy_(rewards.detach())
        self.dones[t].copy_(dones.detach())
        if makespans is not None:
            self.ep_makespans[t].copy_(makespans.detach().to(torch.float32))
        else:
            self.ep_makespans[t].fill_(float("inf"))
        if success is not None:
            self.ep_success[t].copy_(success.detach().to(torch.bool))
        else:
            self.ep_success[t].zero_()

        self.pos += 1
        if self.pos == self.n_steps:
            self.full = True

    def compute_gae(
        self,
        last_values: torch.Tensor,
        last_dones: torch.Tensor,
        *,
        gamma: float = 1.0,
        gae_lambda: float = 1.0,
    ) -> None:
        """Compute vectorized GAE advantages and returns on device."""
        last_values = last_values.detach().to(torch.float32)
        last_dones = last_dones.detach().to(torch.bool)
        gae = torch.zeros((self.n_envs,), dtype=torch.float32, device=self.device)
        for step in reversed(range(self.n_steps)):
            if step == self.n_steps - 1:
                next_non_terminal = (~last_dones).to(torch.float32)
                next_values = last_values
            else:
                next_non_terminal = (~self.dones[step]).to(torch.float32)
                next_values = self.values[step + 1]
            delta = (
                self.rewards[step]
                + float(gamma) * next_values * next_non_terminal
                - self.values[step]
            )
            gae = delta + float(gamma) * float(gae_lambda) * next_non_terminal * gae
            self.advantages[step] = gae
        self.returns = self.advantages + self.values

    def compute_group_hybrid_advantages(
        self,
        group_size: int,
        *,
        terminal_weight: float = 0.3,
    ) -> None:
        """Compute group-standardized GAE + terminal makespan advantages & SLIM winners."""
        self.slim_winner_mask.zero_()
        g = int(group_size)
        if g <= 1 or self.n_envs % g != 0:
            return

        global_mean = self.advantages.mean()
        global_std = self.advantages.std(unbiased=False).clamp(min=1e-6)
        new_adv = (self.advantages - global_mean) / global_std
        n_groups = self.n_envs // g

        dones_np = self.dones.detach().cpu().numpy()
        succ_np = self.ep_success.detach().cpu().numpy()
        g_arange = torch.arange(g, device=self.device)

        for grp in range(n_groups):
            b0 = grp * g
            b1 = b0 + g
            t_start = 0
            grp_dones = dones_np[:, b0:b1]
            for t in grp_dones.any(axis=1).nonzero()[0]:
                t_i = int(t)
                if bool(grp_dones[t_i].all()) and bool(succ_np[t_i, b0:b1].all()):
                    blk = self.advantages[t_start : t_i + 1, b0:b1]
                    g_std = blk.std(unbiased=False)
                    denom = torch.where(g_std >= 1e-6, g_std, global_std)
                    gae_std = (blk - blk.mean()) / denom

                    cmax = self.ep_makespans[t_i, b0:b1]
                    term_adv = -(cmax - cmax.mean()) / (cmax.std(unbiased=False) + 1e-5)
                    new_adv[t_start : t_i + 1, b0:b1] = (
                        gae_std + float(terminal_weight) * term_adv.unsqueeze(0)
                    )

                    med_cmax = cmax.median()
                    best_val, best_idx = cmax.min(dim=0)
                    win_col = (g_arange == best_idx) & (best_val < med_cmax - 1e-9)
                    self.slim_winner_mask[t_start : t_i + 1, b0:b1] = win_col.unsqueeze(0)
                t_start = t_i + 1

        self.advantages = new_adv

    def _materialize_static_table(self) -> None:
        if self._table_proc is None:
            self._table_proc = torch.stack(self._static_proc, dim=0)
            self._table_elig = torch.stack(self._static_elig, dim=0)
            self._table_o2o = torch.stack(self._static_o2o, dim=0)
            self._table_pmin = torch.stack(self._static_pmin, dim=0)
            self._table_pbar = torch.stack(self._static_pbar, dim=0)

    def get_minibatches(
        self,
        batch_size: int,
        *,
        normalize_advantages: bool = True,
    ) -> Iterator[RolloutMinibatch]:
        """Yield shuffled ``RolloutMinibatch`` slices across ``T * B`` transitions."""
        if not self.full:
            raise RuntimeError("Call compute_gae() on a full buffer before iterating minibatches")
        self._materialize_static_table()
        assert (
            self._table_proc is not None
            and self._table_elig is not None
            and self._table_o2o is not None
            and self._table_pmin is not None
            and self._table_pbar is not None
        )

        total = self.n_steps * self.n_envs
        N = self.n_operations
        M = self.n_machines
        R = self.r_cap

        op_feats_f = self.op_feats.reshape(total, N, OP_FEATURE_DIM)
        mach_feats_f = self.mach_feats.reshape(total, M, MACH_FEATURE_DIM)
        global_feats_f = self.global_feats.reshape(total, GLOBAL_FEATURE_DIM)
        assigned_mach_f = self.assigned_mach.reshape(total, N)
        ready_ops_f = self.ready_ops_idx.reshape(total, R)
        ready_valid_f = self.ready_valid.reshape(total, R)
        ready_pair_f = self.ready_pair_feats.reshape(total, M, R, PAIR_FEATURE_DIM)
        ready_elig_f = self.ready_elig_mask.reshape(total, M, R)
        ep_slots_f = self.ep_slots.reshape(total)

        cand_actions_f = (self.cand_m * R + self.cand_r).reshape(total)
        log_probs_f = self.log_probs.reshape(total)
        values_f = self.values.reshape(total)
        advantages_f = self.advantages.reshape(total)
        returns_f = self.returns.reshape(total)
        slim_f = self.slim_winner_mask.reshape(total)

        if normalize_advantages and total > 1:
            advantages_f = (advantages_f - advantages_f.mean()) / (advantages_f.std(unbiased=False) + 1e-8)

        perm = torch.randperm(total, device=self.device)
        for start in range(0, total, int(batch_size)):
            mb_idx = perm[start : start + int(batch_size)]
            slots = ep_slots_f[mb_idx]
            mb_elig = self._table_elig[slots]
            mb_ready_elig = ready_elig_f[mb_idx]
            mb_ready_ops = ready_ops_f[mb_idx]

            # Build flat action_mask only if needed; keep compact tensor shape
            mb_size = int(mb_idx.numel())
            dummy_mask = torch.zeros((mb_size, M * N), dtype=torch.bool, device=self.device)
            obs = BatchedObs(
                proc_times_norm=self._table_proc[slots],
                elig_mask=mb_elig,
                o2o_rel_id=self._table_o2o[slots],
                p_min_norm=self._table_pmin[slots],
                p_bar=self._table_pbar[slots],
                op_feats=op_feats_f[mb_idx],
                mach_feats=mach_feats_f[mb_idx],
                global_feats=global_feats_f[mb_idx],
                assigned_mach=assigned_mach_f[mb_idx],
                ready_ops_idx=mb_ready_ops,
                ready_valid=ready_valid_f[mb_idx],
                ready_pair_feats=ready_pair_f[mb_idx],
                ready_elig_mask=mb_ready_elig,
                action_mask=dummy_mask,
                episode_ids=slots,
            )
            yield RolloutMinibatch(
                obs=obs,
                cand_actions=cand_actions_f[mb_idx],
                old_log_probs=log_probs_f[mb_idx],
                old_values=values_f[mb_idx],
                advantages=advantages_f[mb_idx],
                returns=returns_f[mb_idx],
                slim_winner_mask=slim_f[mb_idx],
            )


__all__ = ["RolloutMinibatch", "TensorRolloutBuffer"]
