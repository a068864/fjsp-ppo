"""Compare PPO against random, dispatching heuristics, LP-alpha/rounding, and MILP baselines.

Usage:
    python compare_baselines.py
    python compare_baselines.py --seed 1000042 --n-episodes 20 --num-samples 16
    python compare_baselines.py --skip-ppo --n-episodes 10 --csv-out baselines.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import EvalConfig
from envs.instance_gen import generate_instance
from heuristics import RULES
from solvers.list_scheduler import LIST_RULES, LP_LIST_RULES
from training.checkpoints import load_policy_checkpoint, resolve_model_path
from training.eval_cli import (
    add_shared_eval_args,
    apply_shared_eval_args,
    eval_config_from_args,
    prepare_eval_config,
)
from training.evaluate import (
    EvalResult,
    evaluate_heuristic_fjsp,
    evaluate_lp_rounding_fjsp,
    evaluate_milp_fjsp,
    evaluate_policy_fjsp,
    evaluate_random_fjsp,
)
from training.multi_scale_eval import evaluate_multi_stratum
from utils import get_device, get_logger, set_global_seed

logger = get_logger(__name__)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse comparison CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Pareto & optimality-gap comparison across PPO, heuristics, LP, and MILP",
    )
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
        "--num-samples",
        type=int,
        default=16,
        help="If >1, also report batched Best-of-K PPO decoding alongside K=1 greedy (default: 16)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for Best-of-K PPO replicas (default: 0.7)",
    )
    parser.add_argument(
        "--ppo-polish",
        action="store_true",
        help="Also report PPO with 1-opt critical-path local search polish",
    )
    parser.add_argument(
        "--skip-ppo",
        action="store_true",
        help="Skip PPO checkpoint evaluation (compare heuristics, LP, and MILP only)",
    )
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help="Accepted for CLI compatibility (safetensors checkpoints are safe by default)",
    )
    parser.add_argument(
        "--rounding-trials",
        type=int,
        default=20,
        help="LP-rounding trials (default: 20)",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="HiGHS wall-clock limit in seconds per instance for MILP and LP",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=None,
        help="Batch size for parallel BatchedFJSPEnv evaluation",
    )
    parser.add_argument(
        "--skip-milp",
        action="store_true",
        help="Skip exact MILP (slow on full-scale); still computes HiGHS LP lower bounds",
    )
    parser.add_argument(
        "--csv-out",
        type=str,
        default=None,
        help="Optional CSV path to write Pareto comparison rows",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional JSON path to write full comparison report",
    )
    parser.add_argument(
        "--multi-scale-eval",
        action="store_true",
        help="Run stratified S1-S5 multi-regime comparison instead of single-size",
    )
    parser.add_argument(
        "--include-milp",
        action="store_true",
        help="Include HiGHS MILP + proven dual-LB optimality gaps in --multi-scale-eval",
    )
    add_shared_eval_args(parser)
    return parser.parse_args(argv)


def apply_compare_args(cfg: EvalConfig, args: argparse.Namespace) -> EvalConfig:
    """Apply shared eval flags plus checkpoint path / device / Best-of-K."""
    cfg = apply_shared_eval_args(cfg, args)
    if getattr(args, "model_path", None) is not None:
        cfg.model_path = str(args.model_path)
    if getattr(args, "device", None) is not None:
        cfg.device = str(args.device)
    if getattr(args, "num_samples", None) is not None:
        cfg.num_samples = int(args.num_samples)
    if getattr(args, "temperature", None) is not None:
        cfg.sample_temperature = float(args.temperature)
    cfg.validate()
    return cfg


def _fmt_mk(value: Optional[float], *, prec: int = 3) -> str:
    if value is None or not math.isfinite(float(value)):
        return "inf"
    return f"{float(value):.{prec}f}"


def _fmt_pct(value: Optional[float]) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):+.2f}%"


def _episode_time_s(row: Dict[str, object]) -> float:
    """Mean wall time per instance, in seconds."""
    latency = float(row["mean_inference_time_s"])
    if row.get("time_is_per_episode"):
        return latency
    return latency * float(row["mean_ep_length"])


def _compute_paired_metrics(
    ep_makespans: Sequence[float],
    lb_star: Sequence[float],
    best_heur: Sequence[float],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute mean LB gap %, mean best-heuristic gap %, and win rate."""
    lb_gaps: List[float] = []
    heur_gaps: List[float] = []
    wins = 0
    valid_h = 0

    for idx, mk in enumerate(ep_makespans):
        if not math.isfinite(mk):
            continue
        if idx < len(lb_star):
            lb = float(lb_star[idx])
            if math.isfinite(lb) and lb > 1e-12:
                lb_gaps.append(((mk - lb) / lb) * 100.0)
        if idx < len(best_heur):
            bh = float(best_heur[idx])
            if math.isfinite(bh) and bh > 1e-12:
                heur_gaps.append(((mk - bh) / bh) * 100.0)
                valid_h += 1
                if mk <= bh + 1e-9:
                    wins += 1

    lb_gap_pct = float(np.mean(lb_gaps)) if lb_gaps else None
    heur_gap_pct = float(np.mean(heur_gaps)) if heur_gaps else None
    win_rate = float(wins / valid_h) if valid_h > 0 else None
    return lb_gap_pct, heur_gap_pct, win_rate


def _print_table(rows: List[Dict[str, object]]) -> None:
    print("=" * 116)
    print("FJSP Pareto & Optimality-Gap Comparison (shared seed stream, validated classic Cmax)")
    print("=" * 116)
    print(
        f"{'Method':<16} {'Makespan':>10} {'Std':>8} {'Median':>10} "
        f"{'LB Gap%':>9} {'vs BestH%':>10} {'Win%':>7} {'Success':>8} {'ms/ep':>10}"
    )
    print("-" * 116)
    for row in rows:
        mk = float(row["mean_makespan"])  # type: ignore[arg-type]
        std = float(row["std_makespan"])  # type: ignore[arg-type]
        med = float(row.get("median_makespan", mk))  # type: ignore[arg-type]
        std_s = f"{std:.3f}" if math.isfinite(std) else "nan"
        lb_gap = row.get("lb_gap_pct")
        bh_gap = row.get("best_heur_gap_pct")
        win_r = row.get("win_rate")
        win_s = f"{float(win_r) * 100.0:6.1f}%" if win_r is not None and math.isfinite(float(win_r)) else "    n/a"  # type: ignore[arg-type]
        print(
            f"{str(row['method']):<16} {_fmt_mk(mk):>10} {std_s:>8} {_fmt_mk(med):>10} "
            f"{_fmt_pct(lb_gap):>9} {_fmt_pct(bh_gap):>10} {win_s:>7} "
            f"{float(row['success_rate']):8.1%} {_episode_time_s(row) * 1000:10.3f}"
        )
    print("=" * 116)
    print(
        "LB Gap% = mean((Cmax - LB*) / LB*), where LB* = max(LP bound, MILP dual bound). "
        "vs BestH% = relative to best dispatching rule per instance; ms/ep is wall-clock per instance."
    )


def _row(
    name: str,
    result: EvalResult,
    *,
    time_is_per_episode: bool = True,
    lb_star: Sequence[float] = (),
    best_heur: Sequence[float] = (),
) -> Dict[str, object]:
    latency = (
        float(result.mean_episode_time_s)
        if time_is_per_episode and result.mean_episode_time_s > 0.0
        else float(result.mean_inference_time_s)
    )
    ep_time = latency if time_is_per_episode else latency * float(result.mean_ep_length)
    lb_gap_pct, best_heur_gap_pct, win_rate = _compute_paired_metrics(
        result.episode_makespans, lb_star, best_heur
    )
    return {
        "method": name,
        "mean_makespan": float(result.mean_makespan),
        "std_makespan": float(result.std_makespan),
        "median_makespan": float(result.median_makespan),
        "lb_gap_pct": lb_gap_pct,
        "best_heur_gap_pct": best_heur_gap_pct,
        "win_rate": win_rate,
        "success_rate": float(result.success_rate),
        "mean_ep_length": float(result.mean_ep_length),
        "mean_inference_time_s": latency,
        "time_is_per_episode": bool(time_is_per_episode),
        "ms_per_ep": float(ep_time * 1000.0),
        "n_success": int(result.n_success),
        "n_episodes": int(result.n_episodes),
        "_episode_makespans": list(result.episode_makespans),
    }


def _lp_rule_row(
    rule: str,
    makespans: List[float],
    template: EvalResult,
    *,
    method_name: Optional[str] = None,
    lb_star: Sequence[float] = (),
    best_heur: Sequence[float] = (),
) -> Dict[str, object]:
    """One LP reconstruction rule row, even when it loses to another rule."""
    finite = [float(m) for m in makespans if math.isfinite(m)]
    n = len(makespans)
    n_success = len(finite)
    mean = float(sum(finite) / n_success) if finite else float("inf")
    median = float(np.median(np.asarray(finite, dtype=np.float64))) if finite else float("inf")
    if not finite:
        std = float("nan")
    elif n_success == 1:
        std = 0.0
    else:
        std = math.sqrt(sum((x - mean) ** 2 for x in finite) / n_success)
    lb_gap_pct, best_heur_gap_pct, win_rate = _compute_paired_metrics(
        makespans, lb_star, best_heur
    )
    ep_time = float(template.mean_episode_time_s or template.mean_inference_time_s)
    return {
        "method": method_name or f"LP-{rule}",
        "mean_makespan": mean,
        "std_makespan": std,
        "median_makespan": median,
        "lb_gap_pct": lb_gap_pct,
        "best_heur_gap_pct": best_heur_gap_pct,
        "win_rate": win_rate,
        "success_rate": (n_success / n) if n else 0.0,
        "mean_ep_length": float(template.mean_ep_length),
        "mean_inference_time_s": ep_time,
        "time_is_per_episode": True,
        "ms_per_ep": float(ep_time * 1000.0),
        "n_success": n_success,
        "n_episodes": n,
        "_episode_makespans": list(makespans),
    }


def _export_rows(
    ordered: List[Dict[str, object]],
    cfg: EvalConfig,
    *,
    model_path: Optional[str],
    csv_out: Optional[str],
    json_out: Optional[str],
) -> None:
    clean_rows = [
        {k: v for k, v in row.items() if not k.startswith("_")} for row in ordered
    ]
    if csv_out:
        path = Path(csv_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "method",
            "mean_makespan",
            "std_makespan",
            "median_makespan",
            "lb_gap_pct",
            "best_heur_gap_pct",
            "win_rate",
            "success_rate",
            "mean_ep_length",
            "ms_per_ep",
            "n_success",
            "n_episodes",
        ]
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(clean_rows)
        print(f"Wrote CSV comparison to {path}")

    if json_out:
        path = Path(json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed": int(cfg.seed),
            "n_episodes": int(cfg.n_episodes),
            "env": {
                "n_machines": int(cfg.env.n_machines),
                "n_jobs": int(cfg.env.n_jobs),
                "avg_operations_per_job": int(cfg.env.avg_operations_per_job),
            },
            "model_path": model_path,
            "rows": clean_rows,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON comparison to {path}")


def run_comparison(
    cfg: Optional[EvalConfig] = None,
    args: Optional[argparse.Namespace] = None,
) -> Tuple[List[Dict[str, object]], EvalConfig]:
    """Load PPO (unless --skip-ppo) and evaluate all baselines on the identical instance stream."""
    explicit_path = bool(args is not None and getattr(args, "model_path", None) is not None)
    cfg = prepare_eval_config(cfg, args, apply_fn=apply_compare_args)
    skip_ppo = bool(getattr(args, "skip_ppo", False)) if args is not None else False
    skip_milp = bool(getattr(args, "skip_milp", False)) if args is not None else False
    ppo_polish = bool(getattr(args, "ppo_polish", False)) if args is not None else False
    rounding_trials = int(getattr(args, "rounding_trials", 20) if args is not None else 20)
    time_limit = getattr(args, "time_limit", None) if args is not None else None
    eval_batch_size = getattr(args, "eval_batch_size", None) if args is not None else None
    csv_out = getattr(args, "csv_out", None) if args is not None else None
    json_out = getattr(args, "json_out", None) if args is not None else None

    if args is not None and getattr(args, "multi_scale_eval", False):
        policy = None
        device = get_device(cfg.device)
        if not skip_ppo:
            model_path = resolve_model_path(cfg, explicit=explicit_path)
            policy, _meta = load_policy_checkpoint(
                model_path,
                device=device,
                fallback_model_config=cfg.model,
            )
        set_global_seed(cfg.seed, deterministic=True)
        k_list = (1,) if int(cfg.num_samples) <= 1 else (1, int(cfg.num_samples))
        include_milp = bool(getattr(args, "include_milp", False))
        ms_res = evaluate_multi_stratum(
            policy,
            device,
            num_samples=k_list if policy is not None else (),
            n_episodes=int(cfg.n_episodes),
            temperature=cfg.sample_temperature,
            validate=True,
            include_milp=include_milp,
            milp_time_limit=time_limit,
        )
        print(ms_res.format_summary())
        ms_rows: List[Dict[str, object]] = []
        for st in ms_res.strata:
            for m in st.methods.values():
                row: Dict[str, object] = {
                    "stratum": st.name,
                    "method": m.method,
                    "mean_makespan": m.mean_makespan,
                    "median_makespan": m.median_makespan,
                    "success_rate": m.success_rate,
                    "ms_per_ep": m.ms_per_ep,
                    "n_episodes": st.n_episodes,
                }
                if include_milp:
                    row["milp_mean_lb"] = st.milp_mean_lb
                    row["milp_n_optimal"] = st.milp_n_optimal
                    row["mean_opt_gap_pct"] = m.mean_opt_gap_pct
                    row["median_opt_gap_pct"] = m.median_opt_gap_pct
                    row["exact_opt_pct"] = m.exact_opt_pct
                    row["speedup_vs_milp"] = m.speedup_vs_milp
                ms_rows.append(row)
        if csv_out:
            p = Path(csv_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            fieldnames = list(ms_rows[0].keys()) if ms_rows else ["stratum", "method"]
            with p.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(ms_rows)
            print(f"Wrote CSV comparison to {p}")
        if json_out:
            p = Path(json_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(ms_res.to_dict(), indent=2) + "\n", encoding="utf-8")
        return ms_rows, cfg

    model_path_str: Optional[str] = None
    instances = [generate_instance(cfg.env, cfg.seed + i) for i in range(cfg.n_episodes)]
    raw_rows: List[Dict[str, object]] = []

    if not skip_ppo:
        model_path = resolve_model_path(cfg, explicit=explicit_path)
        model_path_str = str(model_path)
        device = get_device(cfg.device)
        logger.info("Loading model from %s (device=%s)", model_path, device)
        model, _meta = load_policy_checkpoint(
            model_path,
            device=device,
            fallback_model_config=cfg.model,
        )
        set_global_seed(cfg.seed, deterministic=True)
        ppo_greedy = evaluate_policy_fjsp(
            model,
            cfg,
            n_episodes=cfg.n_episodes,
            deterministic=True,
            seed=cfg.seed,
            num_samples=1,
            validate=True,
            eval_batch_size=eval_batch_size,
            instances=instances,
        )
        raw_rows.append(_row("PPO-Greedy", ppo_greedy))

        if cfg.num_samples > 1:
            set_global_seed(cfg.seed, deterministic=True)
            ppo_k = evaluate_policy_fjsp(
                model,
                cfg,
                n_episodes=cfg.n_episodes,
                deterministic=True,
                seed=cfg.seed,
                num_samples=cfg.num_samples,
                temperature=cfg.sample_temperature,
                validate=True,
                eval_batch_size=eval_batch_size,
                instances=instances,
            )
            raw_rows.append(_row(f"PPO-K{cfg.num_samples}", ppo_k))

        if ppo_polish:
            set_global_seed(cfg.seed, deterministic=True)
            ppo_pol = evaluate_policy_fjsp(
                model,
                cfg,
                n_episodes=cfg.n_episodes,
                deterministic=True,
                seed=cfg.seed,
                num_samples=cfg.num_samples,
                temperature=cfg.sample_temperature,
                validate=True,
                eval_batch_size=eval_batch_size,
                instances=instances,
                polish=True,
            )
            label = f"PPO-K{cfg.num_samples}+1opt" if cfg.num_samples > 1 else "PPO-Greedy+1opt"
            raw_rows.append(_row(label, ppo_pol))

    random_res = evaluate_random_fjsp(
        cfg,
        n_episodes=cfg.n_episodes,
        seed=cfg.seed,
        eval_batch_size=eval_batch_size,
        instances=instances,
        validate=True,
    )
    raw_rows.append(_row("Random", random_res))

    heur_per_ep: List[List[float]] = []
    for rule in sorted(RULES):
        heur = evaluate_heuristic_fjsp(
            cfg,
            rule=rule,
            n_episodes=cfg.n_episodes,
            seed=cfg.seed,
            eval_batch_size=eval_batch_size,
            instances=instances,
            validate=True,
        )
        raw_rows.append(_row(f"H-{rule}", heur))
        if heur.episode_makespans:
            heur_per_ep.append(list(heur.episode_makespans))

    best_heur: List[float] = []
    if heur_per_ep:
        for i in range(cfg.n_episodes):
            cands = [vals[i] for vals in heur_per_ep if i < len(vals) and math.isfinite(vals[i])]
            best_heur.append(min(cands) if cands else float("inf"))

    milp_lbs: List[float] = []
    if not skip_milp:
        milp = evaluate_milp_fjsp(
            cfg,
            n_episodes=cfg.n_episodes,
            seed=cfg.seed,
            time_limit=time_limit,
            instances=instances,
            validate=True,
        )
        raw_rows.append(_row("MILP", milp))
        milp_lbs = list(milp.episode_lower_bounds)

    lp, lp_rows = evaluate_lp_rounding_fjsp(
        cfg,
        n_episodes=cfg.n_episodes,
        seed=cfg.seed,
        rounding_trials=rounding_trials,
        time_limit=time_limit,
        instances=instances,
        polish=True,
        validate=True,
    )
    raw_rows.append(_row("LP-Rounding", lp))

    alpha_makespans = [
        min(
            (float(rec.rule_makespans[r]) for r in LP_LIST_RULES if r in rec.rule_makespans),
            default=float("inf"),
        )
        for rec in lp_rows
    ]
    raw_rows.append(_lp_rule_row("Alpha", alpha_makespans, lp, method_name="LP-Alpha"))

    for rule in LIST_RULES:
        makespans = [
            float(rec.rule_makespans[rule]) if rule in rec.rule_makespans else float("inf")
            for rec in lp_rows
        ]
        raw_rows.append(_lp_rule_row(rule, makespans, lp))

    lb_star: List[float] = []
    for i, rec in enumerate(lp_rows):
        cand_lbs = []
        if math.isfinite(rec.lp_lower_bound):
            cand_lbs.append(float(rec.lp_lower_bound))
        if i < len(milp_lbs) and math.isfinite(milp_lbs[i]):
            cand_lbs.append(float(milp_lbs[i]))
        lb_star.append(max(cand_lbs) if cand_lbs else float("nan"))

    for row in raw_rows:
        ep_mks = row.get("_episode_makespans", ())
        lb_gap, bh_gap, win_r = _compute_paired_metrics(ep_mks, lb_star, best_heur)  # type: ignore[arg-type]
        row["lb_gap_pct"] = lb_gap
        row["best_heur_gap_pct"] = bh_gap
        row["win_rate"] = win_r

    finite = [r for r in raw_rows if math.isfinite(float(r["mean_makespan"]))]  # type: ignore[arg-type]
    finite.sort(key=lambda r: float(r["mean_makespan"]))  # type: ignore[arg-type]
    inf = [r for r in raw_rows if not math.isfinite(float(r["mean_makespan"]))]  # type: ignore[arg-type]
    ordered = finite + inf

    _print_table(ordered)
    print(
        f"seed={cfg.seed}  n_episodes={cfg.n_episodes}  "
        f"env={cfg.env.n_machines}x{cfg.env.n_jobs}x{cfg.env.avg_operations_per_job}  "
        f"model={model_path_str or 'skipped'}"
    )
    _export_rows(ordered, cfg, model_path=model_path_str, csv_out=csv_out, json_out=json_out)
    for row in ordered:
        row.pop("_episode_makespans", None)
    return ordered, cfg


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    run_comparison(eval_config_from_args(args), args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
