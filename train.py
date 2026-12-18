"""Train FJSP PPO using BatchedFJSPEnv and the Disjunctive Graph Transformer.

Usage:
    python train.py
    python train.py --n-envs 16 --total-timesteps 131072
    python train.py --full-scale
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional

from config import (
    DEFAULT_MULTI_SCALE_BUCKETS,
    EVAL_SEED_OFFSET,
    TrainConfig,
    get_debug_train_config,
    get_full_scale_train_config,
    get_multi_scale_train_config,
)
from models.actor_critic import FJSPActorCritic
from training.make_env import make_batched_env
from training.ppo_trainer import PPOTrainer
from utils import (
    checkpoint_exists,
    configure_root_logging,
    ensure_dir,
    get_device,
    get_logger,
    set_global_seed,
)

logger = get_logger(__name__)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments that override ``TrainConfig`` defaults."""
    parser = argparse.ArgumentParser(description="Train FJSP PPO")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="auto | cpu | mps | cuda | cuda:0",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Explicitly resume from latest safetensors checkpoint",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing latest checkpoint (default behavior)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic PyTorch (slower; default is off for throughput)",
    )
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on the policy")
    parser.add_argument("--n-machines", type=int, default=None, help="Override env n_machines")
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--avg-ops", type=int, default=None, dest="avg_operations_per_job")
    parser.add_argument(
        "--full-scale",
        action="store_true",
        help="Use FULL_SCALE_ENV (25x15x8), 1,228,800 steps (shared ./checkpoints, ./logs)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Demo-scale 5x3x4 short PPO run (get_debug_train_config)",
    )
    parser.add_argument(
        "--multi-scale",
        action="store_true",
        help="Cycle training rollouts across multi-regime multi-scale buckets",
    )
    parser.add_argument("--group-size", type=int, default=None, help="Group-G trajectory replicas per instance")
    parser.add_argument("--slim-coef", type=float, default=None, help="Late-stage SLIM self-labeling weight")
    parser.add_argument(
        "--multi-scale-eval",
        action="store_true",
        help="Evaluate on stratified S1-S5 strata and select best_model by stratified_cmax",
    )
    return parser.parse_args(argv)


def apply_args(cfg: TrainConfig, args: argparse.Namespace) -> TrainConfig:
    """Apply CLI overrides onto a config instance and revalidate."""
    if args.seed is not None:
        cfg.seed = int(args.seed)
        cfg.eval_seed = int(args.seed) + EVAL_SEED_OFFSET
    if args.n_envs is not None:
        cfg.n_envs = int(args.n_envs)
    if args.total_timesteps is not None:
        cfg.ppo.total_timesteps = int(args.total_timesteps)
    if args.device is not None:
        cfg.device = str(args.device)
    if getattr(args, "resume", False):
        cfg.resume = True
    if getattr(args, "no_resume", False):
        cfg.resume = False
    if getattr(args, "deterministic", False):
        cfg.deterministic_torch = True
    if getattr(args, "compile", False):
        cfg.model.compile_model = True
    if args.n_machines is not None:
        cfg.env.n_machines = int(args.n_machines)
    if args.n_jobs is not None:
        cfg.env.n_jobs = int(args.n_jobs)
    if args.avg_operations_per_job is not None:
        cfg.env.avg_operations_per_job = int(args.avg_operations_per_job)
    if getattr(args, "multi_scale", False):
        cfg.multi_scale_buckets = tuple(replace(b) for b in DEFAULT_MULTI_SCALE_BUCKETS)
        cfg.multi_scale_eval = True
        cfg.best_metric = "stratified_cmax"
    if getattr(args, "group_size", None) is not None:
        cfg.group_size = int(args.group_size)
        if cfg.n_envs % cfg.group_size != 0:
            raise ValueError(f"n_envs ({cfg.n_envs}) must be divisible by group_size ({cfg.group_size})")
    if getattr(args, "slim_coef", None) is not None:
        cfg.ppo.slim_coef = float(args.slim_coef)
    if getattr(args, "multi_scale_eval", False):
        cfg.multi_scale_eval = True
        cfg.best_metric = "stratified_cmax"
    rollout_size = int(cfg.ppo.n_steps) * int(cfg.n_envs)
    if rollout_size % int(cfg.ppo.batch_size) != 0:
        cfg.ppo.batch_size = min(int(cfg.ppo.batch_size), rollout_size)
        while rollout_size % int(cfg.ppo.batch_size) != 0 and cfg.ppo.batch_size > 1:
            cfg.ppo.batch_size -= 1
    cfg.validate()
    return cfg


def resolve_resume_path(cfg: TrainConfig) -> Optional[Path]:
    """Return the latest checkpoint path when resume is enabled and file exists."""
    latest = cfg.latest_model_path()
    if cfg.resume and checkpoint_exists(latest):
        return latest
    return None


def train(cfg: Optional[TrainConfig] = None, args: Optional[argparse.Namespace] = None) -> FJSPActorCritic:
    """Run the full native PyTorch PPO training loop and return the trained policy."""
    configure_root_logging()
    cfg = cfg or get_debug_train_config()
    if args is not None:
        cfg = apply_args(cfg, args)

    ensure_dir(cfg.checkpoint_dir)
    ensure_dir(cfg.tensorboard_log)
    set_global_seed(cfg.seed, deterministic=cfg.deterministic_torch)

    device = get_device(cfg.device)
    logger.info(
        "Building BatchedFJSPEnv (n_envs=%d device=%s) instance=%dx%dx%d",
        cfg.n_envs,
        device,
        cfg.env.n_machines,
        cfg.env.n_jobs,
        cfg.env.avg_operations_per_job,
    )
    train_env = make_batched_env(
        cfg,
        n_envs=cfg.n_envs,
        auto_reset=True,
        use_prefetcher=not bool(cfg.multi_scale_buckets),
    )
    try:
        trainer = PPOTrainer(cfg, train_env)
        resume_path = resolve_resume_path(cfg)
        if resume_path is not None:
            trainer.resume_from(resume_path)
        logger.info("Starting PPO training (total_timesteps=%d)", cfg.ppo.total_timesteps)
        return trainer.learn(total_timesteps=int(cfg.ppo.total_timesteps))
    finally:
        train_env.close()


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    if args.full_scale:
        cfg = get_full_scale_train_config()
    elif args.debug:
        cfg = get_debug_train_config()
    elif getattr(args, "multi_scale", False):
        cfg = get_multi_scale_train_config()
    else:
        cfg = get_debug_train_config()
    train(cfg, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
