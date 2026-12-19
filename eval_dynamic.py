"""Eval-only dynamic machine FJSP benchmark CLI.

Evaluates frozen PPO (Greedy & Best-of-K), Masked Random, and all 15 dispatching
rules across 5 piecewise-static dynamic machine regimes:
  static_control | perm_dropout | unanticipated_join | temp_outage | mixed_churn

Note: Epoch-local +1opt (critical_path_local_search) and LP-Rounding
(solve_lp_rounding) are skipped because FJSPInstance assumes t=0 idle shop
floors without carry-over op_est or [0, rem_busy] machine busy intervals.

Usage:
    python eval_dynamic.py --full-scale --n-episodes 10 --num-samples 8 --seed 1000042
    python eval_dynamic.py --skip-ppo --n-episodes 10 --csv-out dynamic.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from config import EvalConfig
from envs.dynamic_epoch import (
    DynamicEnvPool,
    DynamicScenario,
    EpochPolicy,
    HeuristicEpochPolicy,
    InProgressPolicy,
    MaskedRandomEpochPolicy,
    PPOEpochPolicy,
    REGIMES,
    generate_dynamic_scenario,
    compute_reference_cmax,
    run_dynamic_episode,
    verify_dynamic_schedule,
)
from envs.instance_gen import generate_instance
from heuristics import RULES
from training.checkpoints import load_policy_checkpoint, resolve_model_path
from training.eval_cli import (
    add_shared_eval_args,
    apply_shared_eval_args,
    eval_config_from_args,
)
from training.multi_scale_eval import DEFAULT_STRATA, StratumSpec
from utils import configure_root_logging, get_device, get_logger, set_global_seed

logger = get_logger(__name__)

_SKIPPED_SOLVERS_NOTE = (
    "Skipped epoch-local +1opt and LP-Rounding: FJSPInstance hard-codes t=0 idle "
    "shop floors without carry-over op_est or [0, rem_busy] machine busy intervals."
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dynamic machine FJSP benchmark (eval-only, zero edits to static core)",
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
        default="auto",
        help="auto | cpu | mps | cuda | cuda:0",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=8,
        help="Best-of-K PPO samples per epoch when >1 (default: 8)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for Best-of-K PPO replicas (default: 0.7)",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=list(REGIMES),
        choices=list(REGIMES),
        help="Dynamic regimes to evaluate (default: all 5)",
    )
    parser.add_argument(
        "--in-progress-policy",
        type=str,
        default=InProgressPolicy.PREEMPT_RESTART.value,
        choices=[p.value for p in InProgressPolicy],
        help="Policy for ops running on a machine transitioning DOWN",
    )
    parser.add_argument(
        "--stale-stats",
        action="store_true",
        help="Ablation: keep M_active(0) op stats instead of refreshing over M_active(t_k)",
    )
    parser.add_argument(
        "--skip-ppo",
        action="store_true",
        help="Skip PPO checkpoint evaluation (heuristics + random only)",
    )
    parser.add_argument(
        "--rules",
        nargs="+",
        default=None,
        choices=list(RULES.keys()),
        help="Optional subset of dispatching rules (default: all 15)",
    )
    parser.add_argument(
        "--multi-scale-eval",
        action="store_true",
        help="Run stratified S1-S5 dynamic evaluation using DEFAULT_STRATA",
    )
    parser.add_argument(
        "--csv-out",
        type=str,
        default=None,
        help="Optional CSV path to export per-regime, per-method summary rows",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional JSON path to export full benchmark payload",
    )
    add_shared_eval_args(parser)
    return parser.parse_args(argv)


def _fmt_pct(val: Optional[float]) -> str:
    if val is None or not math.isfinite(float(val)):
        return "    n/a"
    return f"{float(val):+6.2f}%"


def _build_policies(
    args: argparse.Namespace,
    cfg: EvalConfig,
    device,
) -> Tuple[List[EpochPolicy], Optional[str]]:
    policies: List[EpochPolicy] = []
    model_path_used: Optional[str] = None
    if not args.skip_ppo:
        if args.model_path:
            cfg.model_path = str(args.model_path)
        mpath = str(resolve_model_path(cfg))
        model, _meta = load_policy_checkpoint(mpath, device=device)
        model.eval()
        model_path_used = mpath
        policies.append(PPOEpochPolicy(model, num_samples=1, name="PPO-Greedy"))
        if int(args.num_samples) > 1:
            policies.append(
                PPOEpochPolicy(
                    model,
                    num_samples=int(args.num_samples),
                    temperature=float(args.temperature),
                    name=f"PPO-Bo{int(args.num_samples)}",
                )
            )
    policies.append(MaskedRandomEpochPolicy(base_seed=int(cfg.seed), name="Random"))
    rule_list = args.rules if getattr(args, "rules", None) else list(RULES)
    for rule in rule_list:
        policies.append(HeuristicEpochPolicy(rule))
    return policies, model_path_used


def _print_regime_table(regime: str, rows: List[Dict[str, object]]) -> None:
    print("-" * 96)
    print(f"Regime: {regime}")
    print("-" * 96)
    print(
        f"{'Method':<14} {'Mean Cmax':>10} {'Std':>8} {'vs Static%':>11} "
        f"{'vs Best%':>10} {'Epochs':>7} {'Preempt':>8} {'Verified':>9} {'ms/ep':>10}"
    )
    print("-" * 96)
    ordered = sorted(rows, key=lambda r: float(r["mean_cmax"]))  # type: ignore[arg-type]
    for r in ordered:
        print(
            f"{str(r['method']):<14} {float(r['mean_cmax']):10.3f} {float(r['std_cmax']):8.3f} "
            f"{_fmt_pct(r['delta_vs_static_pct']):>11} {_fmt_pct(r['gap_to_best_pct']):>10} "
            f"{float(r['mean_epochs']):7.2f} {float(r['mean_preemptions']):8.2f} "
            f"{int(r['n_verified']):>4}/{int(r['n_episodes']):<4} "
            f"{float(r['mean_runtime_ms']):10.2f}"
        )


def _print_cross_regime_summary(
    regimes: Sequence[str],
    all_rows: List[Dict[str, object]],
) -> None:
    methods: List[str] = []
    lookup: Dict[Tuple[str, str], float] = {}
    for r in all_rows:
        m = str(r["method"])
        reg = str(r["regime"])
        if m not in methods:
            methods.append(m)
        lookup[(m, reg)] = float(r["mean_cmax"])  # type: ignore[arg-type]

    # Order methods by mean rank/cmax across evaluated regimes
    methods.sort(
        key=lambda m: float(np.mean([lookup[(m, reg)] for reg in regimes if (m, reg) in lookup]))
    )
    print("=" * 96)
    print("Cross-Regime Mean C_max Summary")
    print("=" * 96)
    header = f"{'Method':<14}" + "".join(f" {reg[:14]:>14}" for reg in regimes)
    print(header)
    print("-" * len(header))
    for m in methods:
        vals = "".join(
            f" {lookup[(m, reg)]:14.3f}" if (m, reg) in lookup else f" {'n/a':>14}"
            for reg in regimes
        )
        print(f"{m:<14}{vals}")
    print("=" * 96)


def _export_results(
    rows: List[Dict[str, object]],
    cfg: EvalConfig,
    args: argparse.Namespace,
    model_path: Optional[str],
) -> None:
    if args.csv_out:
        path = Path(args.csv_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "regime",
            "method",
            "mean_cmax",
            "std_cmax",
            "median_cmax",
            "delta_vs_static_pct",
            "gap_to_best_pct",
            "mean_epochs",
            "mean_preemptions",
            "mean_fast_forwards",
            "n_verified",
            "n_episodes",
            "mean_runtime_ms",
        ]
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote CSV summary to {path}")

    if args.json_out:
        path = Path(args.json_out)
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
            "num_samples": int(args.num_samples),
            "temperature": float(args.temperature),
            "in_progress_policy": str(args.in_progress_policy),
            "stale_stats": bool(args.stale_stats),
            "regimes": list(args.regimes),
            "skipped_solvers_note": _SKIPPED_SOLVERS_NOTE,
            "rows": rows,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON report to {path}")


def _run_stratum(
    env_cfg,
    seed_base: int,
    n_episodes: int,
    regimes: Sequence[str],
    policies: Sequence[EpochPolicy],
    *,
    ip_policy: InProgressPolicy,
    stale_stats: bool,
    device,
    rule_device,
    pool: DynamicEnvPool,
    stratum_name: Optional[str] = None,
) -> List[Dict[str, object]]:
    header_tag = f"Stratum: {stratum_name} | " if stratum_name else ""
    print("=" * 96)
    print(
        f"{header_tag}size={env_cfg.n_machines}x{env_cfg.n_jobs}x"
        f"{env_cfg.avg_operations_per_job} | episodes={n_episodes} | seed={seed_base} "
        f"| policy={ip_policy.value} | stale_stats={bool(stale_stats)} "
        f"| ppo_device={device} | rule_device={rule_device}"
    )
    if not stratum_name:
        print(_SKIPPED_SOLVERS_NOTE)
    print("=" * 96)

    base_seeds = [int(seed_base) + i for i in range(int(n_episodes))]
    init_insts = [generate_instance(env_cfg, s) for s in base_seeds]
    c_refs = [compute_reference_cmax(inst, env_cfg, rule="MOR", device=rule_device) for inst in init_insts]

    scenarios_by_regime: Dict[str, List[DynamicScenario]] = {}
    for reg in regimes:
        scenarios_by_regime[reg] = [
            generate_dynamic_scenario(
                env_cfg,
                s,
                reg,
                init_inst=init_inst,
                c_ref=ref,
                device=rule_device,
            )
            for s, init_inst, ref in zip(base_seeds, init_insts, c_refs)
        ]

    static_mean_by_method: Dict[str, float] = {}
    all_rows: List[Dict[str, object]] = []

    for reg in regimes:
        reg_rows: List[Dict[str, object]] = []
        scenarios = scenarios_by_regime[reg]

        for pol in policies:
            cmaxes: List[float] = []
            epochs_l: List[int] = []
            preempts_l: List[int] = []
            ffs_l: List[int] = []
            times_ms: List[float] = []
            n_verified = 0

            pol_device = device if isinstance(pol, PPOEpochPolicy) else rule_device
            for sc in scenarios:
                res = run_dynamic_episode(
                    sc,
                    pol,
                    env_cfg,
                    in_progress_policy=ip_policy,
                    stale_stats=bool(stale_stats),
                    device=pol_device,
                    env_pool=pool,
                )
                viols = verify_dynamic_schedule(
                    sc.base_instance,
                    sc.initial_active_machines,
                    sc.events,
                    res,
                    in_progress_policy=ip_policy,
                )
                if viols:
                    raise RuntimeError(
                        f"Verification failed for {pol.name} on {header_tag}regime={reg}, "
                        f"seed={sc.base_instance.seed}: {viols[:3]}"
                    )
                n_verified += 1
                cmaxes.append(float(res.makespan))
                epochs_l.append(int(res.n_epochs))
                preempts_l.append(int(res.n_preemptions))
                ffs_l.append(int(res.n_starvation_fast_forwards))
                times_ms.append(float(res.solve_time_s) * 1000.0)

            mean_cmax = float(np.mean(cmaxes))
            std_cmax = float(np.std(cmaxes))
            med_cmax = float(np.median(cmaxes))
            if reg == "static_control":
                static_mean_by_method[pol.name] = mean_cmax

            row: Dict[str, object] = {
                "regime": reg,
                "method": pol.name,
                "mean_cmax": mean_cmax,
                "std_cmax": std_cmax,
                "median_cmax": med_cmax,
                "delta_vs_static_pct": None,
                "gap_to_best_pct": None,
                "mean_epochs": float(np.mean(epochs_l)),
                "mean_preemptions": float(np.mean(preempts_l)),
                "mean_fast_forwards": float(np.mean(ffs_l)),
                "n_verified": n_verified,
                "n_episodes": len(scenarios),
                "mean_runtime_ms": float(np.mean(times_ms)),
            }
            if stratum_name:
                row["stratum"] = stratum_name
            reg_rows.append(row)

        best_mean = min(float(r["mean_cmax"]) for r in reg_rows)  # type: ignore[arg-type]
        for r in reg_rows:
            mc = float(r["mean_cmax"])  # type: ignore[arg-type]
            r["gap_to_best_pct"] = ((mc - best_mean) / best_mean) * 100.0 if best_mean > 0 else 0.0
            st = static_mean_by_method.get(str(r["method"]))
            if st is not None and st > 0:
                r["delta_vs_static_pct"] = ((mc - st) / st) * 100.0

        _print_regime_table(f"{stratum_name} / {reg}" if stratum_name else reg, reg_rows)
        all_rows.extend(reg_rows)

    if len(regimes) > 1:
        _print_cross_regime_summary(regimes, all_rows)
    return all_rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_root_logging()
    args = parse_args(argv)
    cfg = eval_config_from_args(args)
    cfg = apply_shared_eval_args(cfg, args)
    set_global_seed(cfg.seed, deterministic=True)
    device = get_device(args.device)
    rule_device = torch.device("cpu")
    ip_policy = InProgressPolicy(args.in_progress_policy)

    regimes: List[str] = list(args.regimes)
    policies, model_path = _build_policies(args, cfg, device)
    pool = DynamicEnvPool()

    try:
        if args.multi_scale_eval:
            print(_SKIPPED_SOLVERS_NOTE)
            strata_payload: Dict[str, object] = {}
            all_rows: List[Dict[str, object]] = []
            for st in DEFAULT_STRATA:
                st_rows = _run_stratum(
                    st.env_cfg,
                    st.seed_base,
                    int(cfg.n_episodes),
                    regimes,
                    policies,
                    ip_policy=ip_policy,
                    stale_stats=bool(args.stale_stats),
                    device=device,
                    rule_device=rule_device,
                    pool=pool,
                    stratum_name=st.name,
                )
                all_rows.extend(st_rows)
                strata_payload[st.name] = {
                    "seed_base": int(st.seed_base),
                    "env": {
                        "n_machines": int(st.env_cfg.n_machines),
                        "n_jobs": int(st.env_cfg.n_jobs),
                        "avg_operations_per_job": int(st.env_cfg.avg_operations_per_job),
                        "max_operation_duration": int(st.env_cfg.max_operation_duration),
                        "min_eligible_machines": int(st.env_cfg.min_eligible_machines),
                        "connection_drop_prob": float(st.env_cfg.connection_drop_prob),
                        "cross_job_dep_prob": float(st.env_cfg.cross_job_dep_prob),
                        "shared_dep_prob": float(st.env_cfg.shared_dep_prob),
                    },
                    "rows": st_rows,
                }
                if args.json_out:
                    jpath = Path(args.json_out)
                    jpath.parent.mkdir(parents=True, exist_ok=True)
                    jpath.write_text(
                        json.dumps(
                            {
                                "n_episodes": int(cfg.n_episodes),
                                "model_path": model_path,
                                "num_samples": int(args.num_samples),
                                "temperature": float(args.temperature),
                                "in_progress_policy": str(args.in_progress_policy),
                                "stale_stats": bool(args.stale_stats),
                                "regimes": regimes,
                                "skipped_solvers_note": _SKIPPED_SOLVERS_NOTE,
                                "strata": strata_payload,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(f"Saved checkpoint JSON through {st.name} to {jpath}")
            if args.csv_out:
                cpath = Path(args.csv_out)
                cpath.parent.mkdir(parents=True, exist_ok=True)
                fieldnames = [
                    "stratum", "regime", "method", "mean_cmax", "std_cmax",
                    "median_cmax", "delta_vs_static_pct", "gap_to_best_pct",
                    "mean_epochs", "mean_preemptions", "mean_fast_forwards",
                    "n_verified", "n_episodes", "mean_runtime_ms",
                ]
                with cpath.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(all_rows)
                print(f"Wrote multi-scale CSV summary to {cpath}")
            return 0

        all_rows = _run_stratum(
            cfg.env,
            int(cfg.seed),
            int(cfg.n_episodes),
            regimes,
            policies,
            ip_policy=ip_policy,
            stale_stats=bool(args.stale_stats),
            device=device,
            rule_device=rule_device,
            pool=pool,
        )
    finally:
        pool.close()

    _export_results(all_rows, cfg, args, model_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
