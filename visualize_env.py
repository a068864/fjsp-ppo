"""Generate an FJSP environment and export a self-contained HTML visualization.

This script is strictly for visualization and inspection: it generates one FJSP
instance via ``envs.instance_gen.generate_instance``, optionally computes
schedules using heuristics (``heuristics.dispatch_rules``), a trained PPO
checkpoint (``training.checkpoints``), and/or HiGHS MILP (``solvers.milp.solve_makespan``),
and writes an interactive offline HTML report (Gantt schedules, typed precedence
DAG, and machine eligibility/duration matrix).

Usage:
    python visualize_env.py
    python visualize_env.py --stratum S1_balanced --episode-idx 0 --include-milp
    python visualize_env.py --n-machines 6 --n-jobs 4 --avg-ops 4 --seed 42 --out viz.html
    python visualize_env.py --stratum S2_dag --num-samples 16 --open
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import html as html_lib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import webbrowser

import numpy as np
import torch
from torch.distributions import Categorical

from config import EnvConfig
from envs.batched_fjsp_env import BatchedFJSPEnv
from envs.instance_gen import (
    DEP_CROSS,
    DEP_PAR,
    DEP_SEQ,
    StaticInstanceData,
    generate_instance,
    static_to_fjsp_instance,
)
from heuristics import RULES, select_heuristic_actions_batched
from solvers.milp import FJSPInstance, MilpResult, solve_makespan, validate_milp_schedule
from training.checkpoints import load_policy_checkpoint
from training.multi_scale_eval import DEFAULT_STRATA
from utils import configure_root_logging, get_device, get_logger, set_global_seed

logger = get_logger(__name__)

_STRATUM_MAP = {spec.name: spec for spec in DEFAULT_STRATA}
_DEFAULT_RULES = ("CP", "CR_ECT", "ECT")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for FJSP environment visualization."""
    parser = argparse.ArgumentParser(
        description="Generate an FJSP environment and export an interactive HTML visualization",
    )
    parser.add_argument(
        "--stratum",
        type=str,
        default=None,
        choices=sorted(_STRATUM_MAP.keys()),
        help="Optional S1-S5 preset stratum (overrides default EnvConfig and base seed)",
    )
    parser.add_argument(
        "--episode-idx",
        type=int,
        default=0,
        help="Offset added to base seed (default: 0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base seed (defaults to stratum seed_base if --stratum is set, else 42)",
    )
    parser.add_argument("--n-machines", type=int, default=None, help="Override machine count")
    parser.add_argument("--n-jobs", type=int, default=None, help="Override job count")
    parser.add_argument(
        "--avg-ops",
        type=int,
        default=None,
        dest="avg_operations_per_job",
        help="Override average operations per job",
    )
    parser.add_argument(
        "--max-duration",
        type=int,
        default=None,
        dest="max_operation_duration",
        help="Override max base operation duration",
    )
    parser.add_argument(
        "--cross-job-dep-prob",
        type=float,
        default=None,
        help="Override cross-job dependency probability in [0, 1]",
    )
    parser.add_argument(
        "--shared-dep-prob",
        type=float,
        default=None,
        help="Override intra-job skip/parallel dependency probability in [0, 1]",
    )
    parser.add_argument(
        "--connection-drop-prob",
        type=float,
        default=None,
        help="Override machine eligibility drop probability in [0, 1]",
    )
    parser.add_argument(
        "--min-eligible-machines",
        type=int,
        default=None,
        help="Override minimum eligible machines per operation",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to PPO safetensors checkpoint (default: ./checkpoints/best_model.safetensors if present)",
    )
    parser.add_argument(
        "--skip-ppo",
        action="store_true",
        help="Do not load or evaluate a PPO policy",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for PPO/heuristic env rollout: auto | cpu | mps | cuda | cuda:N",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Best-of-K PPO rollouts; if >1, shows both PPO-K1 and PPO-K{K} (default: 1)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for PPO Best-of-K replicas 1..K-1 (default: 0.7)",
    )
    parser.add_argument(
        "--rules",
        nargs="+",
        default=list(_DEFAULT_RULES),
        help="Dispatching rules to solve (default: CP CR_ECT ECT; pass 'none' to skip)",
    )
    parser.add_argument(
        "--include-milp",
        action="store_true",
        help="Also solve with HiGHS MILP (solvers.milp.solve_makespan)",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=15.0,
        help="HiGHS MILP time limit in seconds when --include-milp is set (default: 15.0)",
    )
    parser.add_argument(
        "--out",
        "-o",
        type=str,
        default=None,
        help="Output HTML file path (default: results/fjsp_viz_<tag>_seed<seed>.html)",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        dest="open_browser",
        help="Open generated HTML file in the default web browser",
    )
    return parser.parse_args(argv)


def resolve_env_and_seed(args: argparse.Namespace) -> Tuple[str, EnvConfig, int]:
    """Resolve stratum label, validated ``EnvConfig``, and instance seed from CLI args."""
    if args.stratum is not None:
        spec = _STRATUM_MAP[args.stratum]
        label = spec.name
        env_cfg = replace(spec.env_cfg)
        base_seed = int(spec.seed_base) if args.seed is None else int(args.seed)
    else:
        label = "custom"
        env_cfg = EnvConfig()
        base_seed = 42 if args.seed is None else int(args.seed)

    overrides = (
        "n_machines",
        "n_jobs",
        "avg_operations_per_job",
        "max_operation_duration",
        "cross_job_dep_prob",
        "shared_dep_prob",
        "connection_drop_prob",
        "min_eligible_machines",
    )
    for field_name in overrides:
        val = getattr(args, field_name, None)
        if val is not None:
            setattr(env_cfg, field_name, val)

    env_cfg.validate()
    if int(args.episode_idx) < 0:
        raise ValueError(f"episode_idx must be non-negative, got {args.episode_idx}")
    if int(args.num_samples) <= 0:
        raise ValueError(f"num_samples must be positive, got {args.num_samples}")
    if args.time_limit is not None and float(args.time_limit) <= 0.0:
        raise ValueError(f"time_limit must be positive, got {args.time_limit}")

    return label, env_cfg, base_seed + int(args.episode_idx)


def _make_single_instance_env(
    env_cfg: EnvConfig,
    inst: StaticInstanceData,
    batch_size: int,
    device: torch.device,
) -> BatchedFJSPEnv:
    """Create a ``BatchedFJSPEnv`` sized exactly to ``inst`` for single-instance rollout."""
    sized_cfg = replace(env_cfg, n_machines=int(inst.n_machines), n_jobs=int(inst.n_jobs))
    return BatchedFJSPEnv(
        sized_cfg,
        n_envs=int(batch_size),
        seed=int(inst.seed),
        device=device,
        auto_reset=False,
        use_prefetcher=False,
        record_completed_schedules=False,
        n_operations=int(inst.n_operations),
    )


def _schedule_to_dict(
    name: str,
    inst: StaticInstanceData,
    fjsp_inst: FJSPInstance,
    result: MilpResult,
    solve_ms: float,
) -> Dict[str, Any]:
    """Validate and convert a ``MilpResult`` into JSON-serializable visualization bars."""
    op_pos_in_job: Dict[int, int] = {}
    for seq in inst.job_sequences:
        for pos, op in enumerate(seq):
            op_pos_in_job[int(op)] = pos

    bars: List[Dict[str, Any]] = []
    feasible = False
    violations: List[str] = []
    if (
        result.assignment is not None
        and result.starts is not None
        and np.isfinite(result.makespan)
    ):
        violations = validate_milp_schedule(fjsp_inst, result)
        feasible = len(violations) == 0
        assigned = dict(result.assignment)
        starts = result.starts
        for op in range(inst.n_operations):
            mach = int(assigned[op])
            start = float(starts[op])
            dur = float(inst.proc_times[op, mach])
            bars.append(
                {
                    "op": int(op),
                    "job": int(inst.job_id[op]),
                    "pos_in_job": int(op_pos_in_job[op]),
                    "machine": mach,
                    "start": round(start, 6),
                    "duration": round(dur, 6),
                    "end": round(start + dur, 6),
                }
            )
        bars.sort(key=lambda b: (b["machine"], b["start"], b["op"]))

    makespan_val = float(result.makespan) if np.isfinite(result.makespan) else None
    lb_val = float(result.lower_bound) if result.lower_bound > 0.0 else None
    return {
        "name": name,
        "status": str(result.status),
        "feasible": feasible,
        "violations": violations[:5],
        "makespan": None if makespan_val is None else round(makespan_val, 6),
        "lower_bound": None if lb_val is None else round(lb_val, 6),
        "is_optimal": bool(result.is_optimal),
        "solve_ms": round(float(solve_ms), 3),
        "bars": bars,
    }


def _rollout_heuristic(
    env_cfg: EnvConfig,
    inst: StaticInstanceData,
    fjsp_inst: FJSPInstance,
    rule: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Run one dispatching rule on ``inst`` and return its schedule payload."""
    key = rule.upper()
    if key not in RULES:
        raise ValueError(f"Unknown dispatching rule {rule!r}; choose from {sorted(RULES)}")

    benv = _make_single_instance_env(env_cfg, inst, 1, device)
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _obs = benv.reset(instances=[inst])
        dones = torch.zeros(1, dtype=torch.bool, device=device)
        while not bool(dones.all().item()):
            actions = select_heuristic_actions_batched(benv, key, validate=False)
            _obs, _rew, dones, _info = benv.step(actions)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        solve_ms = (time.perf_counter() - t0) * 1000.0
        sched = benv.get_schedule_result(0)
    finally:
        benv.close()

    return _schedule_to_dict(f"H-{key}", inst, fjsp_inst, sched, solve_ms)


@torch.no_grad()
def _rollout_ppo(
    env_cfg: EnvConfig,
    inst: StaticInstanceData,
    fjsp_inst: FJSPInstance,
    model_path: Path,
    *,
    num_samples: int,
    temperature: float,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Run PPO greedy (K=1) and optional Best-of-K rollout on ``inst``."""
    model, _meta = load_policy_checkpoint(model_path, device=device)
    model.eval()

    k = max(1, int(num_samples))
    temp = max(float(temperature), 1e-4)
    benv = _make_single_instance_env(env_cfg, inst, k, device)
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        obs = benv.reset(instances=[inst for _ in range(k)])
        dones = torch.zeros(k, dtype=torch.bool, device=device)
        while not bool(dones.all().item()):
            if k == 1:
                flat_actions, _, _, _ = model.act(obs, deterministic=True, temperature=temp)
            else:
                h_mach, h_op = model.encoder(obs)
                cand_logits, _ = model._actor_cand_logits(h_mach, h_op, obs)
                greedy_cand = cand_logits[0:1].argmax(dim=-1, keepdim=False)
                sampled_cand = Categorical(logits=cand_logits[1:] / temp).sample()
                cand_actions = torch.cat([greedy_cand, sampled_cand], dim=0)
                flat_actions = model.cand_to_flat(cand_actions, obs)
            obs, _rew, dones, info = benv.step(flat_actions)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        solve_ms = (time.perf_counter() - t0) * 1000.0

        mks = info["makespans"].detach().cpu().numpy()
        succ = info["success"].detach().cpu().numpy()

        out: List[Dict[str, Any]] = []
        sched_k1 = benv.get_schedule_result(0)
        out.append(_schedule_to_dict("PPO-K1", inst, fjsp_inst, sched_k1, solve_ms if k == 1 else solve_ms / k))

        if k > 1:
            valid_idx = np.flatnonzero(succ & np.isfinite(mks))
            best_idx = int(valid_idx[int(np.argmin(mks[valid_idx]))]) if valid_idx.size > 0 else 0
            sched_best = benv.get_schedule_result(best_idx)
            out.append(_schedule_to_dict(f"PPO-K{k}", inst, fjsp_inst, sched_best, solve_ms))
        return out
    finally:
        benv.close()


def build_visualization_payload(
    inst: StaticInstanceData,
    env_cfg: EnvConfig,
    stratum_name: str,
    schedules: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assemble static FJSP structure and solved schedules into a compact JSON payload."""
    op_pos_in_job: Dict[int, int] = {}
    jobs: List[Dict[str, Any]] = []
    for j_id, seq in enumerate(inst.job_sequences):
        ops_list = [int(op) for op in seq]
        for pos, op in enumerate(ops_list):
            op_pos_in_job[op] = pos
        jobs.append(
            {
                "id": int(j_id),
                "ops": ops_list,
                "total_p_min": round(float(sum(inst.p_min[op] for op in ops_list)), 4),
            }
        )

    operations: List[Dict[str, Any]] = []
    for op in range(inst.n_operations):
        elig_machines = [int(m) for m in np.flatnonzero(inst.elig_mask[op]).tolist()]
        proc_map = {str(m): round(float(inst.proc_times[op, m]), 4) for m in elig_machines}
        operations.append(
            {
                "id": int(op),
                "job": int(inst.job_id[op]),
                "pos_in_job": int(op_pos_in_job[op]),
                "base_time": round(float(inst.base_times[op]), 4),
                "p_min": round(float(inst.p_min[op]), 4),
                "p_mean": round(float(inst.p_mean[op]), 4),
                "cp_min": round(float(inst.cp_min[op]), 4),
                "in_deg": int(inst.in_deg[op]),
                "out_deg": int(inst.out_deg[op]),
                "elig_machines": elig_machines,
                "proc_times": proc_map,
            }
        )

    dep_names = {DEP_SEQ: "seq", DEP_PAR: "par", DEP_CROSS: "cross"}
    edges: List[Dict[str, Any]] = []
    edge_counts = {"seq": 0, "par": 0, "cross": 0}
    for u, v in inst.precedences:
        dt = int(inst.dep_type[u, v])
        kind = dep_names.get(dt, "seq")
        edge_counts[kind] += 1
        edges.append({"u": int(u), "v": int(v), "type": kind})

    # Compute topological depth (longest unweighted path from root) for layered DAG layout
    depth = [0] * inst.n_operations
    preds_map: List[List[int]] = [[] for _ in range(inst.n_operations)]
    for u, v in inst.precedences:
        preds_map[v].append(u)
    for op in inst.topo_order.tolist():
        if preds_map[op]:
            depth[op] = 1 + max(depth[p] for p in preds_map[op])
    for op_dict in operations:
        op_dict["topo_layer"] = int(depth[op_dict["id"]])

    cp_lb = float(inst.cp_min.max()) if inst.n_operations > 0 else 0.0
    milp_lbs = [s["lower_bound"] for s in schedules if s.get("lower_bound")]
    best_lb = max([cp_lb, *milp_lbs]) if milp_lbs else cp_lb

    return {
        "meta": {
            "stratum": stratum_name,
            "seed": int(inst.seed),
            "n_machines": int(inst.n_machines),
            "n_jobs": int(inst.n_jobs),
            "n_operations": int(inst.n_operations),
            "time_step": float(inst.time_step),
            "p_bar": round(float(inst.p_bar), 4),
            "cp_lower_bound": round(cp_lb, 4),
            "best_lower_bound": round(best_lb, 4),
            "mean_elig_frac": round(float(inst.elig_frac.mean()), 4),
            "edge_counts": edge_counts,
            "env_config": {
                "cross_job_dep_prob": float(env_cfg.cross_job_dep_prob),
                "shared_dep_prob": float(env_cfg.shared_dep_prob),
                "connection_drop_prob": float(env_cfg.connection_drop_prob),
                "min_eligible_machines": int(env_cfg.min_eligible_machines),
                "max_operation_duration": int(env_cfg.max_operation_duration),
            },
        },
        "jobs": jobs,
        "operations": operations,
        "edges": edges,
        "schedules": list(schedules),
    }


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>FJSP Environment Visualization — __TITLE__</title>
<style>
  :root {
    --bg-light: #f6f8fa;
    --surface-light: #ffffff;
    --surface-2-light: #eef2f6;
    --border-light: #d0d7de;
    --text-light: #1f2328;
    --text-muted-light: #59636e;
    --accent-light: #0969da;
    --accent-soft-light: #ddf4ff;
    --scroll-track-light: #eef2f6;
    --scroll-thumb-light: #8c959f;

    --bg-dark: #0d1117;
    --surface-dark: #161b22;
    --surface-2-dark: #21262d;
    --border-dark: #30363d;
    --text-dark: #e6edf3;
    --text-muted-dark: #8b949e;
    --accent-dark: #58a6ff;
    --accent-soft-dark: #1c2d42;
    --scroll-track-dark: #161b22;
    --scroll-thumb-dark: #484f58;

    --bg: var(--bg-light);
    --surface: var(--surface-light);
    --surface-2: var(--surface-2-light);
    --border: var(--border-light);
    --text: var(--text-light);
    --text-muted: var(--text-muted-light);
    --accent: var(--accent-light);
    --accent-soft: var(--accent-soft-light);
    --scroll-track: var(--scroll-track-light);
    --scroll-thumb: var(--scroll-thumb-light);

    color-scheme: light dark;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }

  @media (prefers-color-scheme: dark) {
    :root {
      --bg: var(--bg-dark);
      --surface: var(--surface-dark);
      --surface-2: var(--surface-2-dark);
      --border: var(--border-dark);
      --text: var(--text-dark);
      --text-muted: var(--text-muted-dark);
      --accent: var(--accent-dark);
      --accent-soft: var(--accent-soft-dark);
      --scroll-track: var(--scroll-track-dark);
      --scroll-thumb: var(--scroll-thumb-dark);
    }
  }

  @supports (color: light-dark(white, black)) {
    :root {
      --bg: light-dark(var(--bg-light), var(--bg-dark));
      --surface: light-dark(var(--surface-light), var(--surface-dark));
      --surface-2: light-dark(var(--surface-2-light), var(--surface-2-dark));
      --border: light-dark(var(--border-light), var(--border-dark));
      --text: light-dark(var(--text-light), var(--text-dark));
      --text-muted: light-dark(var(--text-muted-light), var(--text-muted-dark));
      --accent: light-dark(var(--accent-light), var(--accent-dark));
      --accent-soft: light-dark(var(--accent-soft-light), var(--accent-soft-dark));
      --scroll-track: light-dark(var(--scroll-track-light), var(--scroll-track-dark));
      --scroll-thumb: light-dark(var(--scroll-thumb-light), var(--scroll-thumb-dark));
    }
  }

  :root {
    accent-color: var(--accent);
    scrollbar-color: var(--scroll-thumb) var(--scroll-track);
  }

  *, *::before, *::after { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    padding: 1.25rem;
  }

  .page {
    max-width: 1440px;
    margin-inline: auto;
    display: grid;
    gap: 1rem;
  }

  header.hero {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.25rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.75rem;
  }

  header.hero h1 {
    margin: 0;
    font-size: 1.25rem;
    font-weight: 650;
  }

  .subtitle {
    color: var(--text-muted);
    font-size: 0.875rem;
    margin-top: 0.2rem;
  }

  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.75rem;
  }

  .kpi {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.65rem 0.85rem;
  }

  .kpi-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }

  .kpi-value {
    font-size: 1.15rem;
    font-weight: 650;
    font-variant-numeric: tabular-nums;
    margin-top: 0.15rem;
  }

  .kpi-sub {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 0.1rem;
  }

  .tabs-shell {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: clip;
  }

  [role="tablist"] {
    display: flex;
    overflow-x: auto;
    border-block-end: 1px solid var(--border);
    background: var(--surface-2);
    padding-inline: 0.5rem;
    gap: 0.25rem;
  }

  [role="tab"] {
    flex: none;
    position: relative;
    appearance: none;
    border: 0;
    background: transparent;
    color: var(--text-muted);
    padding: 0.75rem 1rem;
    font: inherit;
    font-size: 0.9rem;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }

  [role="tab"]:hover {
    color: var(--text);
  }

  [role="tab"][aria-selected="true"] {
    color: var(--accent);
  }

  [role="tab"][aria-selected="true"]::after {
    content: "";
    position: absolute;
    inset: auto 0 0;
    border-block-end: 3px solid var(--accent);
  }

  .panel-grid {
    display: grid;
  }

  [role="tabpanel"] {
    grid-area: 1 / 1;
  }

  .panel-inner {
    padding: 1rem 1.25rem;
    display: grid;
    gap: 0.9rem;
  }

  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.75rem;
    font-size: 0.85rem;
  }

  .pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
  }

  .method-btn {
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text);
    border-radius: 999px;
    padding: 0.35rem 0.75rem;
    font: inherit;
    font-size: 0.82rem;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
  }

  .method-btn[aria-pressed="true"] {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 650;
  }

  .canvas-box {
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: auto;
    max-height: 70vh;
    background: var(--bg);
    position: relative;
  }

  svg {
    display: block;
    user-select: none;
  }

  .inspector {
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--surface-2);
    padding: 0.75rem 1rem;
    font-size: 0.84rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.75rem;
    min-height: 3rem;
    align-items: center;
  }

  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.85rem;
    font-size: 0.8rem;
    color: var(--text-muted);
    align-items: center;
  }

  .swatch {
    display: inline-block;
    width: 12px;
    height: 12px;
    border-radius: 3px;
    vertical-align: -2px;
    margin-inline-end: 4px;
  }

  .table-wrapper {
    overflow: auto;
    max-inline-size: 100%;
    max-block-size: min(560px, 72vh);
    border: 1px solid var(--border);
    border-radius: 8px;
    container-type: inline-size;
  }

  table {
    border-collapse: separate;
    border-spacing: 0;
    width: max-content;
    min-width: 100%;
    font-size: 0.8rem;
    font-variant-numeric: tabular-nums;
  }

  caption {
    text-align: start;
    font-weight: 600;
    padding: 0.55rem 0.75rem;
    background: var(--surface-2);
    border-block-end: 1px solid var(--border);
  }

  th, td {
    border-inline-end: 1px solid var(--border);
    border-block-end: 1px solid var(--border);
    padding: 0.35rem 0.5rem;
    text-align: center;
    white-space: nowrap;
  }

  thead th {
    position: sticky;
    inset-block-start: 0;
    z-index: 2;
    background: var(--surface-2);
    font-weight: 650;
  }

  tbody th {
    position: sticky;
    inset-inline-start: 0;
    z-index: 1;
    background: var(--surface);
    text-align: start;
    font-weight: 600;
  }

  thead th:first-child {
    inset-inline-start: 0;
    z-index: 3;
  }

  td.inelig {
    color: var(--text-muted);
    opacity: 0.45;
  }

  td.assigned-cell {
    outline: 2px solid var(--accent);
    outline-offset: -2px;
    font-weight: 700;
  }

  input[type="text"], input[type="search"], select {
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.3rem 0.55rem;
    font: inherit;
    font-size: 0.82rem;
  }

  label.chk {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    cursor: pointer;
  }

  .empty-note {
    padding: 1.5rem;
    color: var(--text-muted);
    text-align: center;
  }
</style>
</head>
<body>
<div class="page">
  <header class="hero">
    <div>
      <h1 id="hero-title">FJSP Environment Visualization</h1>
      <div class="subtitle" id="hero-subtitle"></div>
    </div>
    <div class="subtitle" id="hero-config"></div>
  </header>

  <section class="kpi-grid" id="kpi-grid" aria-label="Instance summary metrics"></section>

  <div class="tabs-shell">
    <div role="tablist" aria-label="FJSP Visualization Views">
      <button type="button" role="tab" id="tab-gantt" aria-selected="true" tabindex="0">Gantt Schedule</button>
      <button type="button" role="tab" id="tab-dag" aria-selected="false" tabindex="-1">Precedence DAG</button>
      <button type="button" role="tab" id="tab-matrix" aria-selected="false" tabindex="-1">Eligibility &amp; Duration Matrix</button>
    </div>

    <div class="panel-grid">
      <div role="tabpanel" id="panel-gantt" aria-labelledby="tab-gantt" tabindex="0">
        <div class="panel-inner">
          <div class="toolbar">
            <div class="pill-row" id="schedule-pills" aria-label="Schedule selector"></div>
            <label>Zoom <input type="range" id="gantt-zoom" min="1" max="6" step="0.25" value="1"> <span id="gantt-zoom-val">1.0x</span></label>
            <label>Job Filter <select id="gantt-job-filter"><option value="all">All Jobs</option></select></label>
            <label class="chk"><input type="checkbox" id="gantt-show-deps" checked> Precedence links for selected op</label>
          </div>
          <div class="canvas-box" id="gantt-box"></div>
          <div class="inspector" id="gantt-inspector">Click or hover any scheduled operation bar to inspect dependencies, machine assignment, and timing.</div>
        </div>
      </div>

      <div role="tabpanel" id="panel-dag" aria-labelledby="tab-dag" hidden="until-found">
        <div class="panel-inner">
          <div class="toolbar">
            <label class="chk"><input type="checkbox" id="edge-seq" checked> <span class="swatch" style="background:#3b82f6"></span>Sequential (DEP_SEQ)</label>
            <label class="chk"><input type="checkbox" id="edge-par" checked> <span class="swatch" style="background:#f59e0b"></span>Intra-job skip (DEP_PAR)</label>
            <label class="chk"><input type="checkbox" id="edge-cross" checked> <span class="swatch" style="background:#ec4899"></span>Cross-job (DEP_CROSS)</label>
            <label>Job <select id="dag-job-filter"><option value="all">All Jobs</option></select></label>
            <label>Op ID <input type="search" id="dag-op-search" placeholder="e.g. 5" size="7"></label>
          </div>
          <div class="canvas-box" id="dag-box"></div>
          <div class="inspector" id="dag-inspector">Click any node in the precedence DAG to trace its ancestors, descendants, critical path lower bound, and eligible machines.</div>
        </div>
      </div>

      <div role="tabpanel" id="panel-matrix" aria-labelledby="tab-matrix" hidden="until-found">
        <div class="panel-inner">
          <div class="toolbar">
            <label>Filter Job <select id="matrix-job-filter"><option value="all">All Jobs</option></select></label>
            <span class="subtitle">Green tint = faster on eligible machine; outlined cell = machine selected by active schedule.</span>
          </div>
          <div tabindex="0" role="region" aria-labelledby="matrix-caption" class="table-wrapper" id="matrix-wrapper"></div>
        </div>
      </div>
    </div>
  </div>
</div>

<script type="application/json" id="fjsp-data">__DATA_JSON__</script>
<script>
(() => {
  const DATA = JSON.parse(document.getElementById("fjsp-data").textContent);
  const { meta, jobs, operations, edges, schedules } = DATA;
  const opById = new Map(operations.map(o => [o.id, o]));
  const predsOf = new Map(operations.map(o => [o.id, []]));
  const succsOf = new Map(operations.map(o => [o.id, []]));
  for (const e of edges) {
    predsOf.get(e.v).push(e);
    succsOf.get(e.u).push(e);
  }

  function jobColor(jobId, lightPct = 52) {
    const hue = Math.round((jobId * 137.508) % 360);
    return `hsl(${hue}, 68%, ${lightPct}%)`;
  }

  // Hero + KPI summary
  document.getElementById("hero-title").textContent =
    `FJSP Environment — ${meta.stratum} (seed ${meta.seed})`;
  document.getElementById("hero-subtitle").textContent =
    `${meta.n_machines} Machines × ${meta.n_jobs} Jobs (${meta.n_operations} operations) · ${edges.length} precedence edges`;
  const ec = meta.env_config;
  document.getElementById("hero-config").textContent =
    `p_cross=${ec.cross_job_dep_prob} · p_par=${ec.shared_dep_prob} · drop=${ec.connection_drop_prob} · k_min=${ec.min_eligible_machines} · max_d=${ec.max_operation_duration}`;

  const feasibleSchedules = schedules.filter(s => s.feasible && s.makespan != null);
  const bestSched = feasibleSchedules.reduce(
    (best, cur) => (!best || cur.makespan < best.makespan ? cur : best),
    null
  );

  const kpis = [
    ["Dimensions", `${meta.n_machines}M × ${meta.n_jobs}J`, `${meta.n_operations} total ops`],
    ["DAG Edges", `${edges.length}`, `SEQ ${meta.edge_counts.seq} · PAR ${meta.edge_counts.par} · CROSS ${meta.edge_counts.cross}`],
    ["CP Lower Bound", `${meta.cp_lower_bound.toFixed(2)}`, meta.best_lower_bound > meta.cp_lower_bound ? `MILP LB ${meta.best_lower_bound.toFixed(2)}` : `p_bar ${meta.p_bar.toFixed(2)}`],
    ["Eligibility Density", `${(meta.mean_elig_frac * 100).toFixed(1)}%`, `${(meta.mean_elig_frac * meta.n_machines).toFixed(1)} mach/op avg`],
  ];
  if (bestSched) {
    const gapPct = meta.best_lower_bound > 0
      ? Math.max(0, (bestSched.makespan - meta.best_lower_bound) / meta.best_lower_bound * 100)
      : 0;
    kpis.push(["Best Cmax", `${bestSched.makespan.toFixed(2)}`, `${bestSched.name} (+${gapPct.toFixed(2)}% vs LB)`]);
  }
  const kpiGrid = document.getElementById("kpi-grid");
  for (const [label, val, sub] of kpis) {
    const card = document.createElement("div");
    card.className = "kpi";
    const lEl = document.createElement("div");
    lEl.className = "kpi-label";
    lEl.textContent = label;
    const vEl = document.createElement("div");
    vEl.className = "kpi-value";
    vEl.textContent = val;
    const sEl = document.createElement("div");
    sEl.className = "kpi-sub";
    sEl.textContent = sub;
    card.append(lEl, vEl, sEl);
    kpiGrid.appendChild(card);
  }

  // Accessible tabs + beforematch
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = new Map([
    ["tab-gantt", document.getElementById("panel-gantt")],
    ["tab-dag", document.getElementById("panel-dag")],
    ["tab-matrix", document.getElementById("panel-matrix")],
  ]);

  function activateTab(nextTab, moveFocus = false) {
    for (const t of tabs) {
      const active = t === nextTab;
      t.setAttribute("aria-selected", active ? "true" : "false");
      t.setAttribute("tabindex", active ? "0" : "-1");
      const panel = panels.get(t.id);
      if (active) {
        panel.removeAttribute("hidden");
        panel.setAttribute("tabindex", "0");
      } else {
        panel.setAttribute("hidden", "until-found");
        panel.removeAttribute("tabindex");
      }
    }
    nextTab.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (moveFocus) nextTab.focus();
  }

  for (const tab of tabs) {
    tab.addEventListener("click", () => activateTab(tab, false));
    tab.addEventListener("keydown", (ev) => {
      const idx = tabs.indexOf(tab);
      let nextIdx = -1;
      if (ev.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (ev.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (ev.key === "Home") nextIdx = 0;
      else if (ev.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx >= 0) {
        ev.preventDefault();
        activateTab(tabs[nextIdx], true);
      }
    });
  }
  for (const [tabId, panel] of panels.entries()) {
    panel.addEventListener("beforematch", () => {
      const tab = document.getElementById(tabId);
      if (tab) activateTab(tab, false);
    });
  }

  // Populate shared job filter selects
  for (const selId of ["gantt-job-filter", "dag-job-filter", "matrix-job-filter"]) {
    const sel = document.getElementById(selId);
    for (const j of jobs) {
      const opt = document.createElement("option");
      opt.value = String(j.id);
      opt.textContent = `Job ${j.id} (${j.ops.length} ops)`;
      sel.appendChild(opt);
    }
  }

  // State
  let activeScheduleIdx = 0;
  if (bestSched) activeScheduleIdx = schedules.indexOf(bestSched);
  let selectedOpId = null;

  const SVG_NS = "http://www.w3.org/2000/svg";
  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (text !== null) el.textContent = text;
    return el;
  }

  // Schedule pills
  const pillsEl = document.getElementById("schedule-pills");
  function renderPills() {
    pillsEl.textContent = "";
    if (schedules.length === 0) {
      const note = document.createElement("span");
      note.className = "subtitle";
      note.textContent = "No schedule rollouts included (structure-only view).";
      pillsEl.appendChild(note);
      return;
    }
    schedules.forEach((s, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "method-btn";
      btn.setAttribute("aria-pressed", idx === activeScheduleIdx ? "true" : "false");
      const mkText = s.makespan != null ? `Cmax ${s.makespan.toFixed(2)}` : s.status;
      const optTag = s.is_optimal ? " · OPT" : "";
      btn.textContent = `${s.name}: ${mkText}${optTag} (${s.solve_ms.toFixed(1)} ms)`;
      btn.addEventListener("click", () => {
        activeScheduleIdx = idx;
        renderPills();
        renderGantt();
        renderMatrix();
      });
      pillsEl.appendChild(btn);
    });
  }

  // Gantt chart
  const ganttBox = document.getElementById("gantt-box");
  const ganttZoom = document.getElementById("gantt-zoom");
  const ganttZoomVal = document.getElementById("gantt-zoom-val");
  const ganttJobFilter = document.getElementById("gantt-job-filter");
  const ganttShowDeps = document.getElementById("gantt-show-deps");
  const ganttInspector = document.getElementById("gantt-inspector");

  function describeOpSchedule(opId, sched) {
    const op = opById.get(opId);
    const bar = sched ? sched.bars.find(b => b.op === opId) : null;
    const preds = predsOf.get(opId).map(e => `O${e.u}(${e.type})`).join(", ") || "none";
    const succs = succsOf.get(opId).map(e => `O${e.v}(${e.type})`).join(", ") || "none";
    const schedStr = bar
      ? `M${bar.machine} [${bar.start.toFixed(2)}, ${bar.end.toFixed(2)}] (dur=${bar.duration.toFixed(2)})`
      : "unscheduled";
    ganttInspector.textContent =
      `Op ${opId} (Job ${op.job} · step ${op.pos_in_job}) | ${schedStr} | ` +
      `cp_min=${op.cp_min.toFixed(2)} | preds: ${preds} | succs: ${succs}`;
  }

  function renderGantt() {
    ganttBox.textContent = "";
    const sched = schedules[activeScheduleIdx];
    if (!sched || !sched.bars || sched.bars.length === 0) {
      const div = document.createElement("div");
      div.className = "empty-note";
      div.textContent = schedules.length === 0
        ? "No schedules were solved. Inspect Precedence DAG or Eligibility Matrix tabs, or re-run without --skip-ppo / with --rules."
        : `Schedule ${sched ? sched.name : ""} produced no feasible assignment (${sched ? sched.status : "n/a"}).`;
      ganttBox.appendChild(div);
      return;
    }

    const zoom = parseFloat(ganttZoom.value);
    ganttZoomVal.textContent = `${zoom.toFixed(2).replace(/\.00$/, ".0")}x`;
    const filterJob = ganttJobFilter.value;
    const barByOp = new Map(sched.bars.map(b => [b.op, b]));
    const maxT = Math.max(sched.makespan || 1, 1);

    const padLeft = 72;
    const padRight = 32;
    const padTop = 30;
    const padBot = 36;
    const rowH = Math.max(26, Math.min(42, Math.round(480 / Math.max(meta.n_machines, 1))));
    const basePlotW = Math.max(820, (ganttBox.clientWidth || 960) - padLeft - padRight);
    const plotW = basePlotW * zoom;
    const width = padLeft + plotW + padRight;
    const height = padTop + meta.n_machines * rowH + padBot;
    const xOf = (t) => padLeft + (t / maxT) * plotW;

    const svg = svgEl("svg", {
      width,
      height,
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": `Machine Gantt chart for ${sched.name}`,
    });

    const defs = svgEl("defs");
    const marker = svgEl("marker", {
      id: "gantt-arrow",
      viewBox: "0 0 10 10",
      refX: "8",
      refY: "5",
      markerWidth: "6",
      markerHeight: "6",
      orient: "auto-start-reverse",
    });
    marker.appendChild(svgEl("path", { d: "M 0 1 L 8 5 L 0 9 z", fill: "currentColor" }));
    defs.appendChild(marker);
    svg.appendChild(defs);

    // Time gridlines
    const nTicks = Math.max(6, Math.min(18, Math.round(10 * zoom)));
    for (let i = 0; i <= nTicks; i++) {
      const t = (maxT * i) / nTicks;
      const x = xOf(t);
      svg.appendChild(svgEl("line", {
        x1: x, y1: padTop, x2: x, y2: padTop + meta.n_machines * rowH,
        stroke: "var(--border)", "stroke-dasharray": i === 0 ? "" : "3,3",
      }));
      svg.appendChild(svgEl("text", {
        x, y: padTop + meta.n_machines * rowH + 18,
        "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 11,
      }, t.toFixed(meta.time_step >= 1 ? 1 : 2)));
    }

    // Machine bands & labels
    for (let m = 0; m < meta.n_machines; m++) {
      const y = padTop + m * rowH;
      if (m % 2 === 1) {
        svg.appendChild(svgEl("rect", {
          x: padLeft, y, width: plotW, height: rowH,
          fill: "var(--surface-2)", opacity: 0.45,
        }));
      }
      svg.appendChild(svgEl("line", {
        x1: padLeft, y1: y + rowH, x2: padLeft + plotW, y2: y + rowH,
        stroke: "var(--border)", opacity: 0.6,
      }));
      svg.appendChild(svgEl("text", {
        x: padLeft - 10, y: y + rowH / 2 + 4,
        "text-anchor": "end", fill: "var(--text)", "font-size": 12, "font-weight": 600,
      }, `M${m}`));
    }

    // Operation bars
    const selectedNeighbors = new Set();
    if (selectedOpId != null) {
      selectedNeighbors.add(selectedOpId);
      for (const e of predsOf.get(selectedOpId) || []) selectedNeighbors.add(e.u);
      for (const e of succsOf.get(selectedOpId) || []) selectedNeighbors.add(e.v);
    }

    for (const bar of sched.bars) {
      const x = xOf(bar.start);
      const w = Math.max(2, xOf(bar.end) - x);
      const y = padTop + bar.machine * rowH + 4;
      const h = rowH - 8;

      const jobMatch = filterJob === "all" || String(bar.job) === filterJob;
      const selDim = selectedOpId != null && !selectedNeighbors.has(bar.op);
      const opacity = !jobMatch ? 0.14 : selDim ? 0.35 : 0.92;

      const g = svgEl("g", { style: "cursor:pointer", opacity });
      const rect = svgEl("rect", {
        x, y, width: w, height: h, rx: 4,
        fill: jobColor(bar.job, 48),
        stroke: bar.op === selectedOpId ? "var(--text)" : "rgba(0,0,0,0.28)",
        "stroke-width": bar.op === selectedOpId ? 2.2 : 1,
      });
      const title = svgEl("title", {},
        `O${bar.op} (J${bar.job}.${bar.pos_in_job}) on M${bar.machine}: ${bar.start.toFixed(2)} → ${bar.end.toFixed(2)} (dur ${bar.duration.toFixed(2)})`
      );
      g.appendChild(title);
      g.appendChild(rect);
      if (w >= 26) {
        g.appendChild(svgEl("text", {
          x: x + w / 2, y: y + h / 2 + 4,
          "text-anchor": "middle", fill: "#ffffff", "font-size": 10.5, "font-weight": 650,
          style: "pointer-events:none",
        }, w >= 52 ? `J${bar.job}·O${bar.op}` : `${bar.op}`));
      }
      g.addEventListener("mouseenter", () => describeOpSchedule(bar.op, sched));
      g.addEventListener("click", () => {
        selectedOpId = selectedOpId === bar.op ? null : bar.op;
        describeOpSchedule(bar.op, sched);
        renderGantt();
      });
      svg.appendChild(g);
    }

    // Precedence overlay for selected op
    if (selectedOpId != null && ganttShowDeps.checked) {
      const selBar = barByOp.get(selectedOpId);
      if (selBar) {
        const edgesToDraw = [
          ...(predsOf.get(selectedOpId) || []).map(e => ({ e, role: "pred" })),
          ...(succsOf.get(selectedOpId) || []).map(e => ({ e, role: "succ" })),
        ];
        for (const { e, role } of edgesToDraw) {
          const bU = barByOp.get(e.u);
          const bV = barByOp.get(e.v);
          if (!bU || !bV) continue;
          const x1 = xOf(bU.end);
          const y1 = padTop + bU.machine * rowH + rowH / 2;
          const x2 = xOf(bV.start);
          const y2 = padTop + bV.machine * rowH + rowH / 2;
          const mx = (x1 + x2) / 2;
          const stroke = role === "pred" ? "#3b82f6" : "#ec4899";
          const path = svgEl("path", {
            d: `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`,
            fill: "none",
            stroke,
            "stroke-width": 2,
            "marker-end": "url(#gantt-arrow)",
            style: `color:${stroke}; pointer-events:none`,
          });
          svg.appendChild(path);
        }
      }
    }

    // Makespan marker line
    const cmaxX = xOf(sched.makespan);
    svg.appendChild(svgEl("line", {
      x1: cmaxX, y1: padTop - 8, x2: cmaxX, y2: padTop + meta.n_machines * rowH,
      stroke: "#ef4444", "stroke-width": 1.8, "stroke-dasharray": "5,3",
    }));
    svg.appendChild(svgEl("text", {
      x: cmaxX - 4, y: padTop - 11,
      "text-anchor": "end", fill: "#ef4444", "font-size": 11, "font-weight": 700,
    }, `Cmax = ${sched.makespan.toFixed(2)}`));

    ganttBox.appendChild(svg);
  }

  ganttZoom.addEventListener("input", renderGantt);
  ganttJobFilter.addEventListener("change", renderGantt);
  ganttShowDeps.addEventListener("change", renderGantt);

  // Precedence DAG
  const dagBox = document.getElementById("dag-box");
  const dagInspector = document.getElementById("dag-inspector");
  const dagJobFilter = document.getElementById("dag-job-filter");
  const dagOpSearch = document.getElementById("dag-op-search");
  const edgeToggles = {
    seq: document.getElementById("edge-seq"),
    par: document.getElementById("edge-par"),
    cross: document.getElementById("edge-cross"),
  };
  let dagSelectedOp = null;

  function describeOpStatic(opId) {
    const op = opById.get(opId);
    if (!op) return;
    const machs = op.elig_machines.map(m => `M${m}:${op.proc_times[String(m)].toFixed(2)}`).join(", ");
    const preds = predsOf.get(opId).map(e => `O${e.u}(${e.type})`).join(", ") || "none";
    const succs = succsOf.get(opId).map(e => `O${e.v}(${e.type})`).join(", ") || "none";
    dagInspector.textContent =
      `Op ${op.id} (Job ${op.job} · step ${op.pos_in_job}) | p_min=${op.p_min.toFixed(2)}, cp_min=${op.cp_min.toFixed(2)} | ` +
      `eligible [${machs}] | preds: ${preds} | succs: ${succs}`;
  }

  function renderDag() {
    dagBox.textContent = "";
    let maxLayer = 0;
    for (const o of operations) {
      if (o.topo_layer > maxLayer) maxLayer = o.topo_layer;
    }
    const colGap = meta.n_operations > 120 ? 64 : 92;
    const padX = 56;
    const padY = 34;

    // Place each operation in its job row (spread multiple ops in same (job, layer) cleanly)
    const jobRowOffset = new Map();
    let totalRows = 0;
    const pos = new Map();
    for (const j of jobs) {
      const layerCounts = new Map();
      let maxStack = 1;
      for (const opId of j.ops) {
        const layer = opById.get(opId).topo_layer;
        const c = (layerCounts.get(layer) || 0) + 1;
        layerCounts.set(layer, c);
        if (c > maxStack) maxStack = c;
      }
      jobRowOffset.set(j.id, { baseRow: totalRows, stack: maxStack });
      totalRows += maxStack;
    }

    const rowH = meta.n_operations > 120 ? 28 : 42;
    const slotUsed = new Map();
    for (const op of operations) {
      const jr = jobRowOffset.get(op.job);
      const key = `${op.job}:${op.topo_layer}`;
      const subRow = slotUsed.get(key) || 0;
      slotUsed.set(key, subRow + 1);
      pos.set(op.id, {
        x: padX + op.topo_layer * colGap,
        y: padY + (jr.baseRow + subRow) * rowH + rowH / 2,
      });
    }

    const width = Math.max(760, padX * 2 + maxLayer * colGap + 40);
    const height = Math.max(240, padY * 2 + totalRows * rowH);
    const svg = svgEl("svg", {
      width,
      height,
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": "Operation precedence DAG",
    });

    const defs = svgEl("defs");
    for (const [kind, color] of [["seq", "#3b82f6"], ["par", "#f59e0b"], ["cross", "#ec4899"]]) {
      const mk = svgEl("marker", {
        id: `arrow-${kind}`, viewBox: "0 0 10 10", refX: "9", refY: "5",
        markerWidth: "5.5", markerHeight: "5.5", orient: "auto",
      });
      mk.appendChild(svgEl("path", { d: "M 0 1 L 8 5 L 0 9 z", fill: color }));
      defs.appendChild(mk);
    }
    svg.appendChild(defs);

    // Job swimlanes
    for (const j of jobs) {
      const jr = jobRowOffset.get(j.id);
      const y = padY + jr.baseRow * rowH;
      const h = jr.stack * rowH;
      if (j.id % 2 === 1) {
        svg.appendChild(svgEl("rect", {
          x: 42, y, width: width - 56, height: h, fill: "var(--surface-2)", opacity: 0.45,
        }));
      }
      svg.appendChild(svgEl("text", {
        x: 10, y: y + h / 2 + 4, fill: jobColor(j.id, 46), "font-size": 11, "font-weight": 700,
      }, `J${j.id}`));
    }

    const filterJob = dagJobFilter.value;
    const searchVal = dagOpSearch.value.trim();
    const searchOp = searchVal !== "" && /^\d+$/.test(searchVal) ? Number(searchVal) : null;
    const focusOp = searchOp != null && opById.has(searchOp) ? searchOp : dagSelectedOp;
    const radius = meta.n_operations > 120 ? 11 : 15;

    // Edges
    const edgeColors = { seq: "#3b82f6", par: "#f59e0b", cross: "#ec4899" };
    for (const e of edges) {
      if (!edgeToggles[e.type].checked) continue;
      const u = opById.get(e.u);
      const v = opById.get(e.v);
      const p1 = pos.get(e.u);
      const p2 = pos.get(e.v);
      const jobMatch = filterJob === "all" || String(u.job) === filterJob || String(v.job) === filterJob;
      const incident = focusOp == null || e.u === focusOp || e.v === focusOp;
      const opq = !jobMatch ? 0.08 : focusOp != null && !incident ? 0.12 : 0.78;
      const dx = Math.max(24, (p2.x - p1.x) * 0.45);
      const arcLift = e.type === "par" ? -18 : 0;
      const d = `M ${p1.x + radius} ${p1.y} C ${p1.x + dx} ${p1.y + arcLift}, ${p2.x - dx} ${p2.y + arcLift}, ${p2.x - radius - 2} ${p2.y}`;
      svg.appendChild(svgEl("path", {
        d,
        fill: "none",
        stroke: edgeColors[e.type],
        "stroke-width": incident && focusOp != null ? 2.1 : 1.35,
        "stroke-dasharray": e.type === "par" ? "5,3" : "",
        opacity: opq,
        "marker-end": `url(#arrow-${e.type})`,
      }));
    }

    // Nodes
    const neighbors = new Set();
    if (focusOp != null) {
      neighbors.add(focusOp);
      for (const e of predsOf.get(focusOp) || []) neighbors.add(e.u);
      for (const e of succsOf.get(focusOp) || []) neighbors.add(e.v);
    }

    for (const op of operations) {
      const p = pos.get(op.id);
      const jobMatch = filterJob === "all" || String(op.job) === filterJob;
      const focusDim = focusOp != null && !neighbors.has(op.id);
      const opq = !jobMatch ? 0.16 : focusDim ? 0.28 : 1.0;

      const g = svgEl("g", { style: "cursor:pointer", opacity: opq });
      g.appendChild(svgEl("title", {},
        `O${op.id} (J${op.job}.${op.pos_in_job}) · cp_min=${op.cp_min.toFixed(2)} · elig=${op.elig_machines.length}/${meta.n_machines}`
      ));
      g.appendChild(svgEl("circle", {
        cx: p.x, cy: p.y, r: radius,
        fill: jobColor(op.job, 48),
        stroke: op.id === focusOp ? "var(--text)" : "rgba(0,0,0,0.3)",
        "stroke-width": op.id === focusOp ? 2.6 : 1.1,
      }));
      g.appendChild(svgEl("text", {
        x: p.x, y: p.y + 3.5, "text-anchor": "middle", fill: "#ffffff",
        "font-size": radius >= 14 ? 10 : 8.5, "font-weight": 700,
      }, String(op.id)));
      g.addEventListener("mouseenter", () => describeOpStatic(op.id));
      g.addEventListener("click", () => {
        dagSelectedOp = dagSelectedOp === op.id ? null : op.id;
        describeOpStatic(op.id);
        renderDag();
      });
      svg.appendChild(g);
    }

    dagBox.appendChild(svg);
  }

  for (const chk of Object.values(edgeToggles)) chk.addEventListener("change", renderDag);
  dagJobFilter.addEventListener("change", renderDag);
  dagOpSearch.addEventListener("input", renderDag);

  // Eligibility & processing time matrix
  const matrixWrapper = document.getElementById("matrix-wrapper");
  const matrixJobFilter = document.getElementById("matrix-job-filter");

  function renderMatrix() {
    matrixWrapper.textContent = "";
    const filterJob = matrixJobFilter.value;
    const sched = schedules[activeScheduleIdx];
    const assignedMach = new Map();
    if (sched && sched.bars) {
      for (const b of sched.bars) assignedMach.set(b.op, b.machine);
    }

    const table = document.createElement("table");
    const cap = document.createElement("caption");
    cap.id = "matrix-caption";
    cap.textContent = `Processing Times & Machine Eligibility (${meta.n_operations} ops × ${meta.n_machines} machines)`;
    table.appendChild(cap);

    const thead = document.createElement("thead");
    const hRow = document.createElement("tr");
    for (const heading of ["Operation", "Job", "p_min", "cp_min"]) {
      const th = document.createElement("th");
      th.textContent = heading;
      hRow.appendChild(th);
    }
    for (let m = 0; m < meta.n_machines; m++) {
      const th = document.createElement("th");
      th.textContent = `M${m}`;
      hRow.appendChild(th);
    }
    thead.appendChild(hRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    let minP = Infinity;
    let maxP = -Infinity;
    for (const o of operations) {
      for (const v of Object.values(o.proc_times)) {
        if (v < minP) minP = v;
        if (v > maxP) maxP = v;
      }
    }
    if (!Number.isFinite(minP)) {
      minP = 0;
      maxP = 1;
    }
    const span = Math.max(maxP - minP, 1e-6);

    for (const op of operations) {
      if (filterJob !== "all" && String(op.job) !== filterJob) continue;
      const tr = document.createElement("tr");

      const thOp = document.createElement("th");
      thOp.textContent = `O${op.id} (s${op.pos_in_job})`;
      tr.appendChild(thOp);

      const tdJob = document.createElement("td");
      tdJob.textContent = `J${op.job}`;
      tdJob.style.color = jobColor(op.job, 44);
      tdJob.style.fontWeight = "700";
      tr.appendChild(tdJob);

      const tdMin = document.createElement("td");
      tdMin.textContent = op.p_min.toFixed(2);
      tr.appendChild(tdMin);

      const tdCp = document.createElement("td");
      tdCp.textContent = op.cp_min.toFixed(2);
      tr.appendChild(tdCp);

      const selMach = assignedMach.get(op.id);
      for (let m = 0; m < meta.n_machines; m++) {
        const td = document.createElement("td");
        const val = op.proc_times[String(m)];
        if (val === undefined) {
          td.className = "inelig";
          td.textContent = "—";
        } else {
          const norm = (val - minP) / span;
          const alpha = (0.34 - norm * 0.24).toFixed(3);
          td.style.background = `rgba(16, 185, 129, ${alpha})`;
          td.textContent = val.toFixed(2);
          if (selMach === m) td.classList.add("assigned-cell");
        }
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    matrixWrapper.appendChild(table);
  }

  matrixJobFilter.addEventListener("change", renderMatrix);

  renderPills();
  renderGantt();
  renderDag();
  renderMatrix();
})();
</script>
</body>
</html>
"""


def render_html(payload: Dict[str, Any]) -> str:
    """Render the self-contained HTML visualization document for ``payload``."""
    meta = payload["meta"]
    title = html_lib.escape(
        f"{meta['stratum']} seed {meta['seed']} ({meta['n_machines']}x{meta['n_jobs']})"
    )
    raw_json = (
        json.dumps(payload, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return _HTML_TEMPLATE.replace("__TITLE__", title).replace("__DATA_JSON__", raw_json)


def generate_visualization(args: argparse.Namespace) -> Path:
    """Generate instance, solve requested schedules, and write interactive HTML file."""
    configure_root_logging()
    stratum_name, env_cfg, seed = resolve_env_and_seed(args)
    set_global_seed(seed, deterministic=True)
    device = get_device(args.device)

    logger.info(
        "Generating FJSP environment (%s, M=%d, J=%d, avg_ops=%d, seed=%d)",
        stratum_name,
        env_cfg.n_machines,
        env_cfg.n_jobs,
        env_cfg.avg_operations_per_job,
        seed,
    )
    inst = generate_instance(env_cfg, seed)
    fjsp_inst = static_to_fjsp_instance(inst)

    schedules: List[Dict[str, Any]] = []

    if not args.skip_ppo:
        explicit_model = args.model_path is not None
        ckpt_path = Path(args.model_path) if explicit_model else Path("./checkpoints/best_model.safetensors")
        if ckpt_path.exists():
            logger.info("Running PPO rollout from %s on %s (K=%d)", ckpt_path, device, args.num_samples)
            schedules.extend(
                _rollout_ppo(
                    env_cfg,
                    inst,
                    fjsp_inst,
                    ckpt_path,
                    num_samples=int(args.num_samples),
                    temperature=float(args.temperature),
                    device=device,
                )
            )
        elif explicit_model:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        else:
            logger.info("No default checkpoint at %s; skipping PPO rollout", ckpt_path)

    rules = [r for r in (args.rules or []) if r.lower() != "none"]
    for rule in rules:
        logger.info("Running heuristic %s on %s", rule.upper(), device)
        schedules.append(_rollout_heuristic(env_cfg, inst, fjsp_inst, rule, device))

    if args.include_milp:
        logger.info("Solving HiGHS MILP (time_limit=%.1fs)", float(args.time_limit))
        t0 = time.perf_counter()
        milp_res = solve_makespan(fjsp_inst, time_limit=float(args.time_limit))
        solve_ms = (time.perf_counter() - t0) * 1000.0
        schedules.append(_schedule_to_dict("MILP", inst, fjsp_inst, milp_res, solve_ms))

    payload = build_visualization_payload(inst, env_cfg, stratum_name, schedules)
    html = render_html(payload)

    out_path = (
        Path(args.out)
        if args.out is not None
        else Path("results") / f"fjsp_viz_{stratum_name}_seed{seed}.html"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    logger.info("Wrote FJSP visualization to %s", out_path.resolve())

    if args.open_browser:
        webbrowser.open(out_path.resolve().as_uri())

    return out_path


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    generate_visualization(args)


if __name__ == "__main__":
    main()
