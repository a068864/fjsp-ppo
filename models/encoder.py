"""Decoupled Active-Subproblem Bipartite Graph Transformer encoder."""

from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from envs.batched_fjsp_env import BatchedObs
from envs.instance_gen import NUM_O2O_RELS


def _autocast_ctx(device: torch.device):
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype)
    return nullcontext()


class _DecoupledBipartiteBlock(nn.Module):
    """Decoupled O2O causal DAG attention + bidirectional Edge-in-Value O2M/M2O."""

    def __init__(
        self,
        hidden_dim: int,
        attn_dim: int,
        num_heads: int,
        ffn_mult: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.attn_dim = int(attn_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.attn_dim // self.num_heads
        self.inv_sqrt_dh = 1.0 / math.sqrt(float(self.head_dim))

        # 1. Causal DAG O2O self-attention
        self.norm_o2o = nn.LayerNorm(self.hidden_dim)
        self.o2o_qkv = nn.Linear(self.hidden_dim, 3 * self.attn_dim, bias=False)
        self.o2o_out = nn.Linear(self.attn_dim, self.hidden_dim, bias=False)
        self.ls_o2o = nn.Parameter(torch.full((self.hidden_dim,), 0.1))

        # 2 & 3. Bidirectional Edge-in-Value O2M (with machine self-link) & M2O feedback
        self.norm_m1 = nn.LayerNorm(self.hidden_dim)
        self.norm_o1 = nn.LayerNorm(self.hidden_dim)
        self.norm_m2 = nn.LayerNorm(self.hidden_dim)

        self.cross_m_q = nn.Linear(self.hidden_dim, self.attn_dim, bias=False)
        self.cross_m_kv = nn.Linear(self.hidden_dim, 2 * self.attn_dim, bias=False)
        self.cross_m_out = nn.Linear(self.attn_dim, self.hidden_dim, bias=False)
        self.ls_o2m = nn.Parameter(torch.full((self.hidden_dim,), 0.1))

        self.cross_o_q = nn.Linear(self.hidden_dim, self.attn_dim, bias=False)
        self.cross_o_kv = nn.Linear(self.hidden_dim, 2 * self.attn_dim, bias=False)
        self.cross_o_out = nn.Linear(self.attn_dim, self.hidden_dim, bias=False)
        self.ls_m2o = nn.Parameter(torch.full((self.hidden_dim,), 0.1))

        self.o2m_ek_scale = nn.Parameter(torch.ones(1, self.num_heads, 1, 1, self.head_dim))
        self.o2m_ev_scale = nn.Parameter(torch.ones(1, self.num_heads, 1, 1, self.head_dim))

        # 4. Shared compact Pre-LN FFN
        self.norm_ffn_m = nn.LayerNorm(self.hidden_dim)
        self.norm_ffn_o = nn.LayerNorm(self.hidden_dim)
        ffn_inner = max(self.hidden_dim, (self.hidden_dim * int(ffn_mult)) // 2)
        self.ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, ffn_inner),
            nn.GELU(),
            nn.Linear(ffn_inner, self.hidden_dim),
        )
        nn.init.zeros_(self.ffn[2].weight)
        nn.init.zeros_(self.ffn[2].bias)
        self.ls_ffn_m = nn.Parameter(torch.full((self.hidden_dim,), 0.1))
        self.ls_ffn_o = nn.Parameter(torch.full((self.hidden_dim,), 0.1))

    def forward(
        self,
        h_m: torch.Tensor,
        h_o: torch.Tensor,
        *,
        o2o_bias: torch.Tensor,
        e_k_nm: torch.Tensor,
        e_v_nm: torch.Tensor,
        e_k_mn: torch.Tensor,
        e_v_mn: torch.Tensor,
        active_elig_mn: torch.Tensor,
        elig_nm: torch.Tensor,
        safe_elig_nm: torch.Tensor,
        unsched_f: torch.Tensor,
        mask_val: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n_mach, _ = h_m.shape
        n_ops = h_o.size(1)
        h_cnt = self.num_heads
        d_h = self.head_dim
        d_a = self.attn_dim

        # 1. Causal DAG O2O self-attention over active unscheduled operations
        qkv = self.o2o_qkv(self.norm_o2o(h_o)).view(bsz, n_ops, 3, h_cnt, d_h)
        q_o2o, k_o2o, v_o2o = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        o2o_out = F.scaled_dot_product_attention(q_o2o, k_o2o, v_o2o, attn_mask=o2o_bias)
        o2o_out = o2o_out.transpose(1, 2).contiguous().view(bsz, n_ops, d_a)
        h_o = (h_o + self.ls_o2o * self.o2o_out(o2o_out)) * unsched_f

        # 2. Edge-in-Value O2M cross-attention with machine self-link
        hm_n = self.norm_m1(h_m)
        ho_n = self.norm_o1(h_o)
        q_m = self.cross_m_q(hm_n).view(bsz, n_mach, h_cnt, d_h).transpose(1, 2)  # (B, H, M, d_h)
        k_ms, v_ms = (
            self.cross_m_kv(hm_n)
            .view(bsz, n_mach, 2, h_cnt, d_h)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        k_o, v_o = (
            self.cross_o_kv(ho_n)
            .view(bsz, n_ops, 2, h_cnt, d_h)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )

        q_m_e = q_m * self.o2m_ek_scale.squeeze(3)
        scores_op = torch.matmul(q_m, k_o.transpose(-2, -1)) + torch.matmul(
            q_m_e.unsqueeze(-2), e_k_mn.transpose(-2, -1)
        ).squeeze(-2)
        scores_op = (scores_op * self.inv_sqrt_dh).masked_fill(
            ~active_elig_mn.unsqueeze(1), mask_val
        )
        score_self = (q_m * k_ms).sum(dim=-1, keepdim=True) * self.inv_sqrt_dh
        attn_m = F.softmax(torch.cat([score_self, scores_op], dim=-1), dim=-1)
        w_self = attn_m[..., :1]
        w_op = attn_m[..., 1:] * active_elig_mn.unsqueeze(1).to(attn_m.dtype)

        out_m = (
            w_self * v_ms
            + torch.matmul(w_op, v_o)
            + torch.matmul(w_op.unsqueeze(-2), e_v_mn).squeeze(-2) * self.o2m_ev_scale.squeeze(3)
        )
        h_m = h_m + self.ls_o2m * self.cross_m_out(
            out_m.transpose(1, 2).contiguous().view(bsz, n_mach, d_a)
        )

        # 3. Edge-in-Value M2O feedback cross-attention (reuses cross_m_kv on updated h_m)
        k_m, v_m = (
            self.cross_m_kv(self.norm_m2(h_m))
            .view(bsz, n_mach, 2, h_cnt, d_h)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q_o = self.cross_o_q(ho_n).view(bsz, n_ops, h_cnt, d_h).transpose(1, 2)  # (B, H, N, d_h)
        scores_m = torch.matmul(q_o, k_m.transpose(-2, -1)) + torch.matmul(
            q_o.unsqueeze(-2), e_k_nm.transpose(-2, -1)
        ).squeeze(-2)
        scores_m = (scores_m * self.inv_sqrt_dh).masked_fill(
            ~safe_elig_nm.unsqueeze(1), mask_val
        )
        w_m = F.softmax(scores_m, dim=-1) * elig_nm.unsqueeze(1).to(scores_m.dtype)
        out_o = torch.matmul(w_m, v_m) + torch.matmul(w_m.unsqueeze(-2), e_v_nm).squeeze(-2)
        h_o = (
            h_o
            + self.ls_m2o
            * self.cross_o_out(out_o.transpose(1, 2).contiguous().view(bsz, n_ops, d_a))
        ) * unsched_f

        # 4. Compact FFN updates
        h_m = h_m + self.ls_ffn_m * self.ffn(self.norm_ffn_m(h_m))
        h_o = (h_o + self.ls_ffn_o * self.ffn(self.norm_ffn_o(h_o))) * unsched_f
        return h_m, h_o


class DisjunctiveGraphTransformer(nn.Module):
    """Size-agnostic Decoupled Active-Subproblem Bipartite Graph Transformer.

    Masks scheduled operations out of all attention Keys/Values, restricts
    operation-to-operation attention strictly to causal DAG structure + same-job
    tokens, and models operation-machine interactions via bidirectional
    Edge-in-Value O2M (with machine self-link) and M2O feedback cross-attention.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h = int(cfg.hidden_dim)
        self.hidden_dim = h
        self.num_heads = int(cfg.num_heads)
        self.num_layers = int(cfg.num_layers)
        d_a = h // 2 if (h // 2) >= self.num_heads and (h // 2) % self.num_heads == 0 else h
        self.attn_dim = d_a
        self.head_dim = d_a // self.num_heads

        self.op_proj = nn.Sequential(
            nn.Linear(int(cfg.operation_in_dim), h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, h),
        )
        self.mach_proj = nn.Sequential(
            nn.Linear(int(cfg.machine_in_dim), h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, h),
        )
        self.edge_proj = nn.Linear(3, 2 * d_a, bias=False)
        nn.init.normal_(self.edge_proj.weight, std=0.05)

        # Row 0 (O2O_MASKED) is fixed -1e9/-1e4; rows 1..NUM_O2O_RELS-1 are learnable.
        self.register_buffer("_o2o_mask_bias", torch.full((1, self.num_heads), -1e9))
        self.o2o_rel_emb = nn.Parameter(
            torch.randn(NUM_O2O_RELS - 1, self.num_heads) * 0.05
        )

        self.blocks = nn.ModuleList(
            [
                _DecoupledBipartiteBlock(
                    h,
                    d_a,
                    self.num_heads,
                    ffn_mult=int(cfg.ffn_mult),
                )
                for _ in range(self.num_layers)
            ]
        )
        self.out_norm_m = nn.LayerNorm(h)
        self.out_norm_o = nn.LayerNorm(h)

    def forward(self, obs: BatchedObs) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode ``BatchedObs`` into ``(h_mach, h_op)`` in ``float32``."""
        dev = obs.op_feats.device
        bsz = obs.batch_size
        n_mach = obs.n_machines
        n_ops = obs.n_operations
        h_cnt = self.num_heads
        d_h = self.head_dim

        with _autocast_ctx(dev):
            unsched = obs.assigned_mach < 0  # (B, N)
            unsched_f = unsched.unsqueeze(-1).to(dtype=obs.op_feats.dtype)

            h_m = self.mach_proj(obs.mach_feats)
            h_o = self.op_proj(obs.op_feats) * unsched_f

            dtype = h_m.dtype
            mask_val = -1e4 if dtype == torch.float16 else -1e9
            unsched_f = unsched_f.to(dtype=dtype)

            # Static edge projection over active eligible (op, machine) pairs
            active_elig = obs.elig_mask & unsched.unsqueeze(-1)  # (B, N, M)
            active_f = active_elig.to(dtype=dtype)
            p_norm = obs.proc_times_norm.to(dtype=dtype)
            p_min = obs.p_min_norm.to(dtype=dtype).unsqueeze(-1).clamp(min=1e-6)
            p_mean_m = (p_norm * active_f).sum(dim=1, keepdim=True) / active_f.sum(
                dim=1, keepdim=True
            ).clamp(min=1.0)
            e_om = torch.stack(
                [
                    p_norm,
                    p_norm / p_min - 1.0,
                    p_norm / p_mean_m.clamp(min=1e-6) - 1.0,
                ],
                dim=-1,
            ) * active_f.unsqueeze(-1)

            e_kv = self.edge_proj(e_om).view(bsz, n_ops, n_mach, 2, h_cnt, d_h)
            e_k_nm, e_v_nm = e_kv.permute(3, 0, 4, 1, 2, 5).unbind(0)  # (B, H, N, M, d_h)
            e_k_nm = e_k_nm.contiguous()
            e_v_nm = e_v_nm.contiguous()
            e_k_mn = e_k_nm.transpose(2, 3).contiguous()  # (B, H, M, N, d_h)
            e_v_mn = e_v_nm.transpose(2, 3).contiguous()  # (B, H, M, N, d_h)

            # Causal DAG O2O attention bias (scheduled ops & unrelated ops masked)
            eye_n = torch.eye(n_ops, dtype=torch.bool, device=dev).unsqueeze(0)
            o2o_valid = ((obs.o2o_rel_id > 0) & unsched.unsqueeze(1) & unsched.unsqueeze(2)) | eye_n
            rel_ids = torch.where(
                o2o_valid,
                obs.o2o_rel_id.to(torch.long),
                torch.zeros_like(obs.o2o_rel_id, dtype=torch.long),
            )
            mask_row = (
                torch.full((1, h_cnt), -1e4, dtype=dtype, device=dev)
                if dtype == torch.float16
                else self._o2o_mask_bias.to(dtype=dtype)
            )
            rel_weight = torch.cat([mask_row, self.o2o_rel_emb.to(dtype=dtype)], dim=0)
            o2o_bias = F.embedding(rel_ids, rel_weight).permute(0, 3, 1, 2).contiguous()

            active_elig_mn = active_elig.transpose(1, 2)  # (B, M, N)
            op_no_m = ~obs.elig_mask.any(dim=-1, keepdim=True)  # (B, N, 1)
            first_m = (torch.arange(n_mach, device=dev) == 0).view(1, 1, n_mach)
            safe_elig_nm = obs.elig_mask | (op_no_m & first_m)

            for block in self.blocks:
                h_m, h_o = block(
                    h_m,
                    h_o,
                    o2o_bias=o2o_bias,
                    e_k_nm=e_k_nm,
                    e_v_nm=e_v_nm,
                    e_k_mn=e_k_mn,
                    e_v_mn=e_v_mn,
                    active_elig_mn=active_elig_mn,
                    elig_nm=obs.elig_mask,
                    safe_elig_nm=safe_elig_nm,
                    unsched_f=unsched_f,
                    mask_val=mask_val,
                )

            h_m = self.out_norm_m(h_m)
            h_o = self.out_norm_o(h_o) * unsched_f

        return h_m.to(torch.float32), h_o.to(torch.float32)


__all__ = ["DisjunctiveGraphTransformer"]
