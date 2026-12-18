"""Evaluate FJSP with a tightened makespan MILP (in-memory HiGHS).

Usage:
    python baseline_milp.py
    python baseline_milp.py --n-episodes 5 --seed 42
    python baseline_milp.py --time-limit 30
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

import numpy as np

from config import EvalConfig
from training.eval_cli import (
    add_shared_eval_args,
    eval_config_from_args,
    prepare_eval_config,
)
from training.evaluate import evaluate_milp_fjsp, print_eval_result


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse MILP baseline CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate FJSP with a tightened makespan MILP (HiGHS)",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="HiGHS wall-clock limit in seconds per instance (default: none)",
    )
    add_shared_eval_args(parser)
    return parser.parse_args(argv)


def run_baseline(
    cfg: Optional[EvalConfig] = None,
    args: Optional[argparse.Namespace] = None,
):
    """Run MILP evaluation and print metrics."""
    cfg = prepare_eval_config(cfg, args)
    time_limit = getattr(args, "time_limit", None) if args is not None else None

    result = evaluate_milp_fjsp(
        cfg,
        n_episodes=cfg.n_episodes,
        seed=cfg.seed,
        time_limit=time_limit,
    )
    print_eval_result(result, title="FJSP MILP Baseline Results (HiGHS)")
    if result.episode_lower_bounds:
        finite_lb = [lb for lb in result.episode_lower_bounds if np.isfinite(lb)]
        mean_lb = float(np.mean(finite_lb)) if finite_lb else float("nan")
        print(
            f"Proven optimal    : {result.n_optimal}/{result.n_episodes} | "
            f"Mean dual LB : {mean_lb:.4f}"
        )
    return result


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    run_baseline(eval_config_from_args(args), args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
