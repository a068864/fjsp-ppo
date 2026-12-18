"""Environment factory for batched tensor training."""

from __future__ import annotations

from typing import Optional

from config import TrainConfig
from envs.batched_fjsp_env import BatchedFJSPEnv
from utils import get_device


def make_batched_env(
    cfg: TrainConfig,
    *,
    n_envs: Optional[int] = None,
    auto_reset: bool = True,
    use_prefetcher: bool = True,
    record_completed_schedules: bool = False,
) -> BatchedFJSPEnv:
    """Create a native tensor ``BatchedFJSPEnv`` on ``cfg.device``."""
    device = get_device(cfg.device)
    b = int(n_envs if n_envs is not None else cfg.n_envs)
    g = int(cfg.group_size)
    eff_g = g if (b % g == 0 and g > 1) else 1
    return BatchedFJSPEnv(
        cfg.env,
        n_envs=b,
        seed=int(cfg.seed),
        device=device,
        auto_reset=auto_reset,
        use_prefetcher=use_prefetcher,
        record_completed_schedules=record_completed_schedules,
        group_size=eff_g,
    )


__all__ = [
    "make_batched_env",
]
