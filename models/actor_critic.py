"""Candidate-focused pairwise Actor and PopArt-normalized Critic for FJSP."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from config import ModelConfig
from envs.batched_fjsp_env import BatchedObs
from models.encoder import DisjunctiveGraphTransformer

MASK_LOGIT = -1e9


class PopArtValueNorm(nn.Module):
    """PopArt output-preserving value normalization linear head.

    Maintains running mean/std of value targets in registered buffers (saved in
    ``safetensors`` checkpoints) and rescales the final linear layer on each
    stat update so unnormalized predictions ``V(s) = std * v_norm + mean`` are
    preserved identically.
    """

    def __init__(self, in_features: int, beta: float = 0.05) -> None:
        super().__init__()
        self.beta = float(beta)
        self.linear = nn.Linear(int(in_features), 1)
        self.register_buffer("mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("second_moment", torch.ones(1, dtype=torch.float32))
        self.register_buffer("std", torch.ones(1, dtype=torch.float32))
        self.register_buffer("count", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def update_stats(self, targets: torch.Tensor) -> None:
        """Update running target statistics and rescale linear weights."""
        flat = targets.detach().reshape(-1).to(torch.float32)
        if flat.numel() == 0:
            return
        batch_mean = flat.mean()
        batch_sq = (flat * flat).mean()

        old_mean = self.mean.clone()
        old_std = self.std.clone()

        self.count.add_(1.0)
        rate = max(self.beta, float(1.0 / self.count.item()))
        new_mean = (1.0 - rate) * old_mean + rate * batch_mean
        new_sq = (1.0 - rate) * self.second_moment + rate * batch_sq
        new_var = torch.clamp(new_sq - new_mean * new_mean, min=1e-4)
        new_std = torch.sqrt(new_var)

        self.mean.copy_(new_mean)
        self.second_moment.copy_(new_sq)
        self.std.copy_(new_std)

        scale = old_std / new_std
        self.linear.weight.mul_(scale)
        self.linear.bias.copy_((old_std * self.linear.bias + old_mean - new_mean) / new_std)

    def normalize(self, targets: torch.Tensor) -> torch.Tensor:
        """Normalize unnormalized returns using current running stats."""
        return (targets - self.mean) / self.std

    def denormalize(self, v_norm: torch.Tensor) -> torch.Tensor:
        """Map normalized critic output back to return scale."""
        return v_norm * self.std + self.mean

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(v_norm, v_unnorm)`` of shape ``(B,)``."""
        v_norm = self.linear(features).squeeze(-1)
        v_unnorm = self.denormalize(v_norm)
        return v_norm, v_unnorm


class _AttentionPool(nn.Module):
    """Single-query masked attention pooling over variable-sized node sets."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.scale = 1.0 / math.sqrt(float(hidden_dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Pool ``x: (B, K, H)`` over ``mask: bool[B, K]`` -> ``(B, H)``."""
        any_valid = mask.any(dim=1)  # (B,)
        scores = torch.bmm(self.query.expand(x.size(0), -1, -1), self.key(x).transpose(1, 2))
        scores = (scores * self.scale).squeeze(1)  # (B, K)
        # Prevent all -inf NaN by temporarily unmasking slot 0 where empty, then zeroing output
        safe_mask = mask.clone()
        safe_mask[~any_valid, 0] = True
        scores = scores.masked_fill(~safe_mask, -1e9)
        weights = F.softmax(scores, dim=-1).unsqueeze(1)  # (B, 1, K)
        pooled = torch.bmm(weights, x).squeeze(1)  # (B, H)
        return pooled * any_valid.unsqueeze(-1).to(pooled.dtype)


class FJSPActorCritic(nn.Module):
    """Disjunctive Graph Transformer + Candidate-Focused Actor + PopArt Critic."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h = int(cfg.hidden_dim)
        p_dim = int(cfg.pair_in_dim)
        g_dim = int(cfg.global_in_dim)
        c_hidden = int(cfg.critic_hidden_dim)
        d_pair = max(h // 2, 32)

        self.encoder = DisjunctiveGraphTransformer(cfg)

        # Actor heads
        self.actor_mach_norm = nn.LayerNorm(h)
        self.actor_op_norm = nn.LayerNorm(h)
        self.actor_q = nn.Linear(h, h, bias=False)
        self.actor_k = nn.Linear(h, h, bias=False)
        self.inv_sqrt_h = 1.0 / math.sqrt(float(h))

        self.pair_m = nn.Linear(h, d_pair, bias=False)
        self.pair_r = nn.Linear(h, d_pair, bias=False)
        self.pair_p = nn.Linear(p_dim, d_pair)
        self.pair_norm = nn.LayerNorm(d_pair)
        self.pair_out = nn.Linear(d_pair, 1)
        nn.init.zeros_(self.pair_out.weight)
        nn.init.zeros_(self.pair_out.bias)

        # Gentle domain inductive bias over frontier-relative gap-insertion pair features
        self.pair_prior = nn.Linear(p_dim, 1, bias=False)
        with torch.no_grad():
            self.pair_prior.weight.zero_()
            if p_dim >= 8:
                # f2=gap_fill (+0.10), f5=regret (-0.10), f7=delta_LB (-0.20)
                self.pair_prior.weight[0, 2] = 0.10
                self.pair_prior.weight[0, 5] = -0.10
                self.pair_prior.weight[0, 7] = -0.20

        # Critic: active-op attention + L_inf max pool + machine attention + global stats
        self.pool_unsched = _AttentionPool(h)
        self.pool_mach = _AttentionPool(h)
        self.critic_mlp = nn.Sequential(
            nn.Linear(3 * h + g_dim, c_hidden),
            nn.LayerNorm(c_hidden),
            nn.GELU(),
            nn.Linear(c_hidden, c_hidden),
            nn.GELU(),
        )
        self.value_head = PopArtValueNorm(c_hidden)

    def _actor_cand_logits(
        self,
        h_mach: torch.Tensor,
        h_op: torch.Tensor,
        obs: BatchedObs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute masked logits over ``(B, M * R_max)`` candidate actions."""
        bsz = obs.batch_size
        n_mach = obs.n_machines
        r_max = obs.r_max
        h_dim = h_op.size(-1)

        idx = obs.ready_ops_idx.unsqueeze(-1).expand(bsz, r_max, h_dim)
        h_ready = h_op.gather(1, idx)  # (B, R_max, H)

        hm = self.actor_mach_norm(h_mach)
        hr = self.actor_op_norm(h_ready)

        bilin = torch.bmm(self.actor_q(hm), self.actor_k(hr).transpose(1, 2)) * self.inv_sqrt_h

        pair_h = (
            self.pair_m(hm).unsqueeze(2)
            + self.pair_r(hr).unsqueeze(1)
            + self.pair_p(obs.ready_pair_feats)
        )
        pair_logits = self.pair_out(F.gelu(self.pair_norm(pair_h))).squeeze(-1)
        prior_logits = self.pair_prior(obs.ready_pair_feats).squeeze(-1)

        cand_logits = (bilin + pair_logits + prior_logits).reshape(bsz, n_mach * r_max)
        cand_mask = obs.ready_elig_mask.reshape(bsz, n_mach * r_max)
        if bool((~cand_mask.any(dim=1)).any().item()):
            raise ValueError("Empty candidate action mask encountered in actor")
        masked = cand_logits.masked_fill(~cand_mask, MASK_LOGIT)
        return masked, cand_mask

    @staticmethod
    def _masked_max_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Elementwise max pool over ``mask: bool[B, K]`` (zeros if empty)."""
        any_valid = mask.any(dim=1)
        safe_x = x.masked_fill(~mask.unsqueeze(-1), -1e9)
        pooled = safe_x.max(dim=1).values
        return pooled * any_valid.unsqueeze(-1).to(pooled.dtype)

    def _critic_values(
        self,
        h_mach: torch.Tensor,
        h_op: torch.Tensor,
        obs: BatchedObs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(v_norm, v_unnorm)`` of shape ``(B,)``."""
        bsz = obs.batch_size
        n_mach = obs.n_machines
        unsched = obs.assigned_mach < 0
        mach_mask = torch.ones((bsz, n_mach), dtype=torch.bool, device=h_mach.device)

        g_unsched = self.pool_unsched(h_op, unsched)
        g_max = self._masked_max_pool(h_op, unsched)
        g_mach = self.pool_mach(h_mach, mach_mask)

        cat = torch.cat([g_unsched, g_max, g_mach, obs.global_feats], dim=-1)
        feat = self.critic_mlp(cat)
        return self.value_head(feat)

    def cand_to_flat(self, cand_actions: torch.Tensor, obs: BatchedObs) -> torch.Tensor:
        """Convert compact ``cand_idx`` in ``[0, M*R_max)`` to ``m * N + op``."""
        r_max = obs.r_max
        n_ops = obs.n_operations
        m = torch.div(cand_actions, r_max, rounding_mode="floor")
        r = cand_actions % r_max
        op = obs.ready_ops_idx.gather(1, r.unsqueeze(-1)).squeeze(-1)
        return m * n_ops + op

    def act(
        self,
        obs: BatchedObs,
        *,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or greedily select actions for rollout/eval.

        Returns:
            ``(flat_actions, cand_actions, log_probs, values_unnorm)``
        """
        h_mach, h_op = self.encoder(obs)
        logits, _cand_mask = self._actor_cand_logits(h_mach, h_op, obs)
        _v_norm, v_unnorm = self._critic_values(h_mach, h_op, obs)

        if deterministic:
            cand_actions = logits.argmax(dim=-1)
            dist = Categorical(logits=logits)
            log_probs = dist.log_prob(cand_actions)
        else:
            temp = max(float(temperature), 1e-4)
            scaled_logits = logits if abs(temp - 1.0) < 1e-6 else (logits / temp)
            dist = Categorical(logits=scaled_logits)
            cand_actions = dist.sample()
            log_probs = dist.log_prob(cand_actions)

        flat_actions = self.cand_to_flat(cand_actions, obs)
        return flat_actions, cand_actions, log_probs, v_unnorm

    def evaluate_actions(
        self,
        obs: BatchedObs,
        cand_actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate stored candidate actions for PPO update.

        Returns:
            ``(values_norm, values_unnorm, log_probs, entropy)``
        """
        h_mach, h_op = self.encoder(obs)
        logits, cand_mask = self._actor_cand_logits(h_mach, h_op, obs)
        v_norm, v_unnorm = self._critic_values(h_mach, h_op, obs)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(cand_actions)
        valid_counts = cand_mask.sum(dim=-1).clamp(min=2).to(torch.float32)
        entropy = dist.entropy() / torch.log(valid_counts)
        return v_norm, v_unnorm, log_probs, entropy

    def predict_values(self, obs: BatchedObs) -> torch.Tensor:
        """Compute unnormalized critic values ``V(s)`` (safe on terminal states)."""
        h_mach, h_op = self.encoder(obs)
        _v_norm, v_unnorm = self._critic_values(h_mach, h_op, obs)
        return v_unnorm


__all__ = [
    "FJSPActorCritic",
    "MASK_LOGIT",
    "PopArtValueNorm",
]
