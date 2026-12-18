"""Evaluate a trained FJSP PPO safetensors checkpoint.

Usage:
    python evaluate.py
    python evaluate.py --model-path ./checkpoints/best_model.safetensors --n-episodes 20
    python evaluate.py --num-samples 16 --seed 1000042
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from config import EvalConfig
from training.checkpoints import load_policy_checkpoint, resolve_model_path
from training.eval_cli import (
    add_shared_eval_args,
    apply_shared_eval_args,
    eval_config_from_args,
    prepare_eval_config,
)
from training.evaluate import evaluate_policy_fjsp, print_eval_result
from training.multi_scale_eval import evaluate_multi_stratum
from utils import (
    get_device,
    get_logger,
    set_global_seed,
)

logger = get_logger(__name__)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse evaluation CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate FJSP PPO checkpoint")
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to safetensors checkpoint (default: ./checkpoints/best_model.safetensors)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="auto | cpu | mps | cuda | cuda:0",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic actions instead of deterministic greedy",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Parallel Best-of-K trajectories per instance (default: 1)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for Best-of-K replicas 1..K-1 (default: 0.7)",
    )
    parser.add_argument(
        "--multi-scale-eval",
        action="store_true",
        help="Run stratified S1-S5 multi-regime evaluation",
    )
    add_shared_eval_args(parser)
    return parser.parse_args(argv)


def apply_args(cfg: EvalConfig, args: argparse.Namespace) -> EvalConfig:
    """Apply CLI overrides to evaluation config."""
    cfg = apply_shared_eval_args(cfg, args)
    if args.model_path is not None:
        cfg.model_path = str(args.model_path)
    if args.device is not None:
        cfg.device = str(args.device)
    if args.stochastic:
        cfg.deterministic = False
    if getattr(args, "num_samples", None) is not None:
        cfg.num_samples = int(args.num_samples)
    if getattr(args, "temperature", None) is not None:
        cfg.sample_temperature = float(args.temperature)
    cfg.validate()
    return cfg


def evaluate(cfg: Optional[EvalConfig] = None, args: Optional[argparse.Namespace] = None):
    """Load a safetensors checkpoint, run batched evaluation, and print metrics."""
    explicit_path = bool(args is not None and args.model_path is not None)
    cfg = prepare_eval_config(cfg, args, apply_fn=apply_args)
    model_path = resolve_model_path(cfg, explicit=explicit_path)
    device = get_device(cfg.device)

    logger.info("Loading model from %s (device=%s)", model_path, device)
    model, _meta = load_policy_checkpoint(
        model_path,
        device=device,
        fallback_model_config=cfg.model,
    )
    set_global_seed(cfg.seed, deterministic=True)

    if args is not None and getattr(args, "multi_scale_eval", False):
        n_ep = int(args.n_episodes) if getattr(args, "n_episodes", None) is not None else 10
        k_list = (1,) if int(cfg.num_samples) <= 1 else (1, int(cfg.num_samples))
        ms_res = evaluate_multi_stratum(
            model,
            device,
            num_samples=k_list,
            n_episodes=n_ep,
            temperature=cfg.sample_temperature,
            validate=True,
        )
        print(ms_res.format_summary())
        return ms_res

    result = evaluate_policy_fjsp(
        model,
        cfg,
        n_episodes=cfg.n_episodes,
        deterministic=cfg.deterministic,
        seed=cfg.seed,
        num_samples=cfg.num_samples,
        temperature=cfg.sample_temperature,
        validate=True,
    )
    print_eval_result(result)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    evaluate(eval_config_from_args(args), args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
