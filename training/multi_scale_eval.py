"""Stratified multi-regime, size-agnostic evaluation harness for FJSP."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from config import EnvConfig
from envs.instance_gen import StaticInstanceData, generate_instance
from models.actor_critic import FJSPActorCritic
from training.evaluate import evaluate_heuristic_fjsp, evaluate_milp_fjsp, evaluate_policy_fjsp


@dataclass(frozen=True)
class StratumSpec:
    """Definition of one held-out evaluation stratum."""

    name: str
    env_cfg: EnvConfig
    seed_base: int


DEFAULT_STRATA: Tuple[StratumSpec, ...] = (
    StratumSpec(
        name="S1_balanced",
        env_cfg=EnvConfig(n_machines=6, n_jobs=6, avg_operations_per_job=4),
        seed_base=2_100_000,
    ),
    StratumSpec(
        name="S2_dag",
        env_cfg=EnvConfig(
            n_machines=25,
            n_jobs=15,
            avg_operations_per_job=8,
            cross_job_dep_prob=0.6,
            shared_dep_prob=0.4,
        ),
        seed_base=2_200_000,
    ),
    StratumSpec(
        name="S3_congested",
        env_cfg=EnvConfig(
            n_machines=10,
            n_jobs=30,
            avg_operations_per_job=8,
            max_operation_duration=99,
            cross_job_dep_prob=0.0,
            shared_dep_prob=0.0,
        ),
        seed_base=2_300_000,
    ),
    StratumSpec(
        name="S4_sparse",
        env_cfg=EnvConfig(
            n_machines=15,
            n_jobs=20,
            avg_operations_per_job=8,
            min_eligible_machines=1,
            connection_drop_prob=0.90,
        ),
        seed_base=2_400_000,
    ),
    StratumSpec(
        name="S5_large_ood",
        env_cfg=EnvConfig(n_machines=20, n_jobs=40, avg_operations_per_job=10),
        seed_base=2_500_000,
    ),
)


@dataclass
class MethodStratumMetrics:
    """Aggregated metrics for one method on one evaluation stratum."""

    method: str
    mean_makespan: float
    median_makespan: float
    success_rate: float
    ms_per_ep: float
    episode_makespans: Tuple[float, ...] = ()
    mean_opt_gap_pct: Optional[float] = None
    median_opt_gap_pct: Optional[float] = None
    exact_opt_pct: Optional[float] = None
    speedup_vs_milp: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "method": self.method,
            "mean_makespan": float(self.mean_makespan),
            "median_makespan": float(self.median_makespan),
            "success_rate": float(self.success_rate),
            "ms_per_ep": float(self.ms_per_ep),
        }
        if self.mean_opt_gap_pct is not None:
            out["mean_opt_gap_pct"] = float(self.mean_opt_gap_pct)
        if self.median_opt_gap_pct is not None:
            out["median_opt_gap_pct"] = float(self.median_opt_gap_pct)
        if self.exact_opt_pct is not None:
            out["exact_opt_pct"] = float(self.exact_opt_pct)
        if self.speedup_vs_milp is not None:
            out["speedup_vs_milp"] = float(self.speedup_vs_milp)
        return out


@dataclass
class StratumReport:
    """Evaluation report for a single stratum across policy and baselines."""

    name: str
    n_episodes: int
    n_machines: int
    n_jobs: int
    n_operations_mean: float
    methods: Dict[str, MethodStratumMetrics]
    milp_mean_lb: Optional[float] = None
    milp_n_optimal: int = 0
    milp_time_limit_s: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "n_episodes": int(self.n_episodes),
            "n_machines": int(self.n_machines),
            "n_jobs": int(self.n_jobs),
            "n_operations_mean": float(self.n_operations_mean),
            "methods": {k: v.to_dict() for k, v in self.methods.items()},
        }
        if self.milp_mean_lb is not None:
            out["milp_mean_lb"] = float(self.milp_mean_lb)
            out["milp_n_optimal"] = int(self.milp_n_optimal)
            out["milp_time_limit_s"] = (
                None if self.milp_time_limit_s is None else float(self.milp_time_limit_s)
            )
        return out


@dataclass
class MultiStratumEvalResult:
    """Complete multi-stratum evaluation summary."""

    strata: Tuple[StratumReport, ...]
    num_samples: Tuple[int, ...]
    stratified_geomean_cmax: Dict[int, float]
    all_feasible: bool
    mean_opt_gap_by_method: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "num_samples": list(self.num_samples),
            "stratified_geomean_cmax": {str(k): float(v) for k, v in self.stratified_geomean_cmax.items()},
            "all_feasible": bool(self.all_feasible),
            "strata": [s.to_dict() for s in self.strata],
        }
        if self.mean_opt_gap_by_method:
            out["mean_opt_gap_by_method"] = {
                k: float(v) for k, v in self.mean_opt_gap_by_method.items()
            }
        return out

    def format_markdown_table(self) -> str:
        has_milp = any(st.milp_mean_lb is not None for st in self.strata)
        if not has_milp:
            lines = [
                "| Stratum | Method | Mean Cmax | Med Cmax | ms/ep |",
                "|---|---|---:|---:|---:|",
            ]
            for st in self.strata:
                for m_name, m in st.methods.items():
                    lines.append(
                        f"| {st.name} | {m_name} | {m.mean_makespan:.2f} | "
                        f"{m.median_makespan:.2f} | {m.ms_per_ep:.2f} |"
                    )
            return "\n".join(lines)

        lines = [
            "| Stratum | Method | Mean Cmax | Med Cmax | MILP LB | Opt Gap (vs LB) | Med Opt Gap | Exact Opt% | ms/ep | Speedup |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for st in self.strata:
            lb_s = (
                f"{st.milp_mean_lb:.2f}"
                if st.milp_mean_lb is not None and math.isfinite(st.milp_mean_lb)
                else "n/a"
            )
            for m_name, m in st.methods.items():
                gap_s = f"+{m.mean_opt_gap_pct:.2f}%" if m.mean_opt_gap_pct is not None else "n/a"
                med_gap_s = f"+{m.median_opt_gap_pct:.2f}%" if m.median_opt_gap_pct is not None else "n/a"
                exact_s = f"{m.exact_opt_pct:.1f}%" if m.exact_opt_pct is not None else "n/a"
                spd_s = f"{m.speedup_vs_milp:.1f}x" if m.speedup_vs_milp is not None else "n/a"
                lines.append(
                    f"| {st.name} | {m_name} | {m.mean_makespan:.2f} | "
                    f"{m.median_makespan:.2f} | {lb_s} | {gap_s} | {med_gap_s} | "
                    f"{exact_s} | {m.ms_per_ep:.2f} | {spd_s} |"
                )
        return "\n".join(lines)

    def format_summary(self) -> str:
        parts = [self.format_markdown_table()]
        for k in self.num_samples:
            gm = self.stratified_geomean_cmax.get(k, float("nan"))
            parts.append(
                f"Stratified K={k}: geomean Cmax = {gm:.2f}"
            )
        if any(st.milp_mean_lb is not None for st in self.strata):
            proven = ", ".join(
                f"{st.name} {st.milp_n_optimal}/{st.n_episodes}"
                for st in self.strata
                if st.milp_mean_lb is not None
            )
            parts.append(f"MILP proven optimal: {proven}")
            for method, gap in self.mean_opt_gap_by_method.items():
                parts.append(f"Mean Opt Gap (vs LB) [{method}]: +{gap:.2f}%")
        return "\n".join(parts)


@dataclass
class _CachedStratumData:
    instances: Tuple[StaticInstanceData, ...]
    rule_makespans: Dict[str, Tuple[float, ...]]
    rule_ms_per_ep: Dict[str, float]
    milp_by_limit: Dict[
        Optional[float],
        Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[bool, ...], float],
    ] = field(default_factory=dict)


_STRATUM_CACHE: Dict[Tuple[Any, ...], _CachedStratumData] = {}


def clear_stratum_cache() -> None:
    """Clear cached held-out instances and heuristic scores."""
    _STRATUM_CACHE.clear()


def _ensure_baselines_cached(
    data: _CachedStratumData,
    *,
    base_cfg: EnvConfig,
    validate: bool,
) -> None:
    if data.rule_makespans:
        return
    n_ep = len(data.instances)
    max_n = max((inst.n_operations for inst in data.instances), default=1)
    heur_batch = 16 if max_n >= 200 else 32
    for rule in ("CP", "CR_ECT", "ECT"):
        res = evaluate_heuristic_fjsp(
            base_cfg,
            rule=rule,
            n_episodes=n_ep,
            seed=0,
            eval_batch_size=heur_batch,
            instances=data.instances,
            validate=validate,
        )
        data.rule_makespans[rule] = tuple(float(m) for m in res.episode_makespans)
        data.rule_ms_per_ep[rule] = float(res.mean_episode_time_s * 1000.0)


def _ensure_milp_cached(
    data: _CachedStratumData,
    *,
    base_cfg: EnvConfig,
    time_limit: Optional[float],
    validate: bool,
) -> Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[bool, ...], float]:
    tl_key = None if time_limit is None else float(time_limit)
    if tl_key not in data.milp_by_limit:
        res = evaluate_milp_fjsp(
            base_cfg,
            n_episodes=len(data.instances),
            seed=0,
            time_limit=tl_key,
            instances=data.instances,
            validate=validate,
        )
        data.milp_by_limit[tl_key] = (
            tuple(float(m) for m in res.episode_makespans),
            tuple(float(lb) for lb in res.episode_lower_bounds),
            tuple(bool(o) for o in res.episode_is_optimal),
            float(res.mean_episode_time_s * 1000.0),
        )
    return data.milp_by_limit[tl_key]


def _get_stratum_data(
    spec: StratumSpec,
    n_episodes: int,
    *,
    validate: bool,
    include_baselines: bool,
    include_milp: bool = False,
    milp_time_limit: Optional[float] = None,
) -> _CachedStratumData:
    key = (
        "synthetic",
        spec.name,
        tuple(sorted(asdict(spec.env_cfg).items())),
        int(spec.seed_base),
        int(n_episodes),
    )
    cached = _STRATUM_CACHE.get(key)
    if cached is None:
        instances = tuple(
            generate_instance(spec.env_cfg, int(spec.seed_base) + i)
            for i in range(int(n_episodes))
        )
        cached = _CachedStratumData(
            instances=instances,
            rule_makespans={},
            rule_ms_per_ep={},
        )
        _STRATUM_CACHE[key] = cached
    if include_baselines:
        _ensure_baselines_cached(cached, base_cfg=spec.env_cfg, validate=validate)
    if include_milp:
        _ensure_milp_cached(
            cached,
            base_cfg=spec.env_cfg,
            time_limit=milp_time_limit,
            validate=validate,
        )
    return cached


def _summarize_method(
    method: str,
    makespans: Sequence[float],
    *,
    success_rate: float,
    ms_per_ep: float,
    milp_lbs: Optional[Sequence[float]] = None,
    milp_is_opt: Optional[Sequence[bool]] = None,
    milp_ms_per_ep: Optional[float] = None,
) -> MethodStratumMetrics:
    finite = [float(m) for m in makespans if math.isfinite(m)]
    mean_mk = float(np.mean(finite)) if finite else float("inf")
    med_mk = float(np.median(finite)) if finite else float("inf")

    mean_gap: Optional[float] = None
    med_gap: Optional[float] = None
    exact_pct: Optional[float] = None
    speedup: Optional[float] = None

    if milp_lbs is not None:
        gaps = [
            max(0.0, 100.0 * (float(mk) - float(lb)) / float(lb))
            for mk, lb in zip(makespans, milp_lbs)
            if math.isfinite(mk) and math.isfinite(lb) and lb > 0.0
        ]
        if gaps:
            mean_gap = float(np.mean(gaps))
            med_gap = float(np.median(gaps))
        if milp_is_opt is not None:
            n_opt = sum(1 for o in milp_is_opt if o)
            if n_opt > 0:
                n_exact = sum(
                    1
                    for mk, lb, is_opt in zip(makespans, milp_lbs, milp_is_opt)
                    if is_opt
                    and math.isfinite(mk)
                    and math.isfinite(lb)
                    and mk <= lb + 1e-4 * max(1.0, lb)
                )
                exact_pct = 100.0 * float(n_exact) / float(n_opt)
        if milp_ms_per_ep is not None and milp_ms_per_ep > 0.0 and ms_per_ep > 0.0:
            speedup = float(milp_ms_per_ep / ms_per_ep)

    return MethodStratumMetrics(
        method=method,
        mean_makespan=mean_mk,
        median_makespan=med_mk,
        success_rate=float(success_rate),
        ms_per_ep=float(ms_per_ep),
        episode_makespans=tuple(float(m) for m in makespans),
        mean_opt_gap_pct=mean_gap,
        median_opt_gap_pct=med_gap,
        exact_opt_pct=exact_pct,
        speedup_vs_milp=speedup,
    )


@torch.no_grad()
def evaluate_multi_stratum(
    policy: Optional[FJSPActorCritic],
    device: Union[str, torch.device] = "cpu",
    num_samples: Sequence[int] = (1, 16),
    *,
    n_episodes: int = 10,
    temperature: float = 0.7,
    strata: Optional[Sequence[StratumSpec]] = None,
    validate: bool = True,
    include_baselines: bool = True,
    include_milp: bool = False,
    milp_time_limit: Optional[float] = None,
) -> MultiStratumEvalResult:
    """Evaluate ``policy`` (and/or heuristics/MILP) across stratified FJSP regimes."""
    target_device = torch.device(device)
    orig_device: Optional[torch.device] = None
    if policy is not None:
        first_param = next(policy.parameters(), None)
        if first_param is not None and first_param.device != target_device:
            orig_device = first_param.device
            policy.to(target_device)

    k_list = tuple(int(k) for k in num_samples)
    if policy is not None and not k_list:
        if orig_device is not None:
            policy.to(orig_device)
        raise ValueError("num_samples must be non-empty when policy is provided")
    specs = tuple(DEFAULT_STRATA if strata is None else strata)

    try:
        return _evaluate_multi_stratum_impl(
            policy,
            k_list=k_list,
            specs=specs,
            n_episodes=int(n_episodes),
            temperature=temperature,
            validate=validate,
            include_baselines=include_baselines,
            include_milp=include_milp,
            milp_time_limit=milp_time_limit,
        )
    finally:
        if policy is not None and orig_device is not None:
            policy.to(orig_device)


def _evaluate_multi_stratum_impl(
    policy: Optional[FJSPActorCritic],
    *,
    k_list: Tuple[int, ...],
    specs: Tuple[StratumSpec, ...],
    n_episodes: int,
    temperature: float,
    validate: bool,
    include_baselines: bool,
    include_milp: bool,
    milp_time_limit: Optional[float],
) -> MultiStratumEvalResult:

    stratum_entries: List[Tuple[str, EnvConfig, _CachedStratumData]] = []
    for spec in specs:
        data = _get_stratum_data(
            spec,
            int(n_episodes),
            validate=validate,
            include_baselines=include_baselines,
            include_milp=False,
        )
        stratum_entries.append((spec.name, spec.env_cfg, data))

    # Run GPU/device policy evaluation before long CPU MILP solves so the GPU context stays fresh.
    policy_raw: Dict[Tuple[str, int], Tuple[Tuple[float, ...], float, float]] = {}
    all_feasible = True
    if policy is not None:
        for st_name, st_cfg, data in stratum_entries:
            n_ep = len(data.instances)
            max_n = max((inst.n_operations for inst in data.instances), default=1)
            for k in k_list:
                batch_budget = 32 if max_n >= 200 else 64
                eval_bs = max(1, batch_budget // max(k, 1))
                res = evaluate_policy_fjsp(
                    policy,
                    st_cfg,
                    n_episodes=n_ep,
                    deterministic=True,
                    seed=0,
                    num_samples=k,
                    temperature=temperature,
                    validate=validate,
                    eval_batch_size=eval_bs,
                    instances=data.instances,
                )
                if res.success_rate < 1.0:
                    all_feasible = False
                policy_raw[(st_name, k)] = (
                    tuple(float(m) for m in res.episode_makespans),
                    float(res.success_rate),
                    float(res.mean_episode_time_s * 1000.0),
                )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    reports: List[StratumReport] = []
    cmax_by_k: Dict[int, List[float]] = {k: [] for k in k_list}
    tl_key = None if milp_time_limit is None else float(milp_time_limit)

    for st_name, st_cfg, data in stratum_entries:
        n_ep = len(data.instances)
        methods: Dict[str, MethodStratumMetrics] = {}

        milp_lbs: Optional[Tuple[float, ...]] = None
        milp_is_opt: Optional[Tuple[bool, ...]] = None
        milp_ms_ep: Optional[float] = None
        milp_mean_lb: Optional[float] = None
        milp_n_opt = 0
        if include_milp:
            milp_mks, milp_lbs, milp_is_opt, milp_ms_ep = _ensure_milp_cached(
                data,
                base_cfg=st_cfg,
                time_limit=milp_time_limit,
                validate=validate,
            )
            finite_lbs = [lb for lb in milp_lbs if math.isfinite(lb)]
            milp_mean_lb = float(np.mean(finite_lbs)) if finite_lbs else float("nan")
            milp_n_opt = sum(1 for o in milp_is_opt if o)
            milp_succ = float(sum(1 for m in milp_mks if math.isfinite(m)) / max(n_ep, 1))
            methods["MILP"] = _summarize_method(
                "MILP",
                milp_mks,
                success_rate=milp_succ,
                ms_per_ep=milp_ms_ep,
                milp_lbs=milp_lbs,
                milp_is_opt=milp_is_opt,
                milp_ms_per_ep=milp_ms_ep,
            )

        if policy is not None:
            for k in k_list:
                ep_mks, succ_rate, ms_ep = policy_raw[(st_name, k)]
                label = f"PPO-K{k}"
                m_metrics = _summarize_method(
                    label,
                    ep_mks,
                    success_rate=succ_rate,
                    ms_per_ep=ms_ep,
                    milp_lbs=milp_lbs,
                    milp_is_opt=milp_is_opt,
                    milp_ms_per_ep=milp_ms_ep,
                )
                methods[label] = m_metrics
                cmax_by_k[k].append(m_metrics.mean_makespan)

        if include_baselines:
            for rule in ("CP", "CR_ECT", "ECT"):
                r_mks = data.rule_makespans[rule]
                r_succ = float(sum(1 for m in r_mks if math.isfinite(m)) / max(n_ep, 1))
                methods[f"H-{rule}"] = _summarize_method(
                    f"H-{rule}",
                    r_mks,
                    success_rate=r_succ,
                    ms_per_ep=data.rule_ms_per_ep[rule],
                    milp_lbs=milp_lbs,
                    milp_is_opt=milp_is_opt,
                    milp_ms_per_ep=milp_ms_ep,
                )

        reports.append(
            StratumReport(
                name=st_name,
                n_episodes=n_ep,
                n_machines=int(data.instances[0].n_machines),
                n_jobs=int(data.instances[0].n_jobs),
                n_operations_mean=float(np.mean([inst.n_operations for inst in data.instances])),
                methods=methods,
                milp_mean_lb=milp_mean_lb,
                milp_n_optimal=milp_n_opt,
                milp_time_limit_s=tl_key if include_milp else None,
            )
        )

    strat_geomean: Dict[int, float] = {}
    for k in k_list:
        vals = cmax_by_k[k]
        if not vals:
            strat_geomean[k] = float("nan")
        elif any(not math.isfinite(v) or v <= 0.0 for v in vals):
            strat_geomean[k] = float("inf")
        else:
            strat_geomean[k] = float(math.exp(float(np.mean([math.log(v) for v in vals]))))

    mean_opt_gap_by_method: Dict[str, float] = {}
    if include_milp and reports:
        gap_lists: Dict[str, List[float]] = {}
        for rep in reports:
            for m_name, m_val in rep.methods.items():
                if m_val.mean_opt_gap_pct is not None and math.isfinite(m_val.mean_opt_gap_pct):
                    gap_lists.setdefault(m_name, []).append(float(m_val.mean_opt_gap_pct))
        mean_opt_gap_by_method = {
            m_name: float(np.mean(vals)) for m_name, vals in gap_lists.items() if vals
        }

    return MultiStratumEvalResult(
        strata=tuple(reports),
        num_samples=k_list if policy is not None else (),
        stratified_geomean_cmax=strat_geomean,
        all_feasible=all_feasible,
        mean_opt_gap_by_method=mean_opt_gap_by_method,
    )


__all__ = [
    "DEFAULT_STRATA",
    "MethodStratumMetrics",
    "MultiStratumEvalResult",
    "StratumReport",
    "StratumSpec",
    "clear_stratum_cache",
    "evaluate_multi_stratum",
]
