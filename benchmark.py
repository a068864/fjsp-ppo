"""Measure FJSP PPO multi-phase throughput, latency, RSS, and GPU memory.

Usage:
    python benchmark.py
    python benchmark.py --full-scale --n-env-steps 64 --warmup-steps 16
    python benchmark.py --full-scale --json-out bench.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional

from config import get_debug_train_config, get_full_scale_train_config
from train import apply_args, parse_args
from training.benchmark import measure_training_baseline
from utils import configure_root_logging


def parse_benchmark_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse benchmark CLI; reuses train flags plus warmup and JSON output."""
    parser = argparse.ArgumentParser(description="FJSP PPO throughput benchmark")
    parser.add_argument("--n-env-steps", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=16)
    parser.add_argument("--json-out", type=str, default=None)
    args, rest = parser.parse_known_args(argv)
    train_args = parse_args(rest)
    train_args.n_env_steps = int(args.n_env_steps)
    train_args.warmup_steps = int(args.warmup_steps)
    train_args.json_out = args.json_out
    return train_args


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    configure_root_logging()
    args = parse_benchmark_args(argv)
    cfg = (
        get_full_scale_train_config()
        if getattr(args, "full_scale", False)
        else get_debug_train_config()
    )
    cfg = apply_args(cfg, args)
    metrics = measure_training_baseline(
        cfg,
        n_env_steps=int(args.n_env_steps),
        warmup_steps=int(args.warmup_steps),
    )
    print("=" * 68)
    print("FJSP PPO multi-phase hardware benchmark")
    print("=" * 68)
    print(metrics.format_summary())
    print("=" * 68)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(metrics.to_json() + "\n", encoding="utf-8")
        print(f"Wrote JSON benchmark report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
