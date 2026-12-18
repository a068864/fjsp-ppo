"""Batched evaluation helpers for PPO, heuristics, random, MILP, and LP baselines."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.distributions import Categorical

from config import EnvConfig, EvalConfig
from envs.batched_fjsp_env import BatchedFJSPEnv
from envs.instance_gen import StaticInstanceData, generate_instance, static_to_fjsp_instance
from heuristics.dispatch_rules import select_heuristic_actions_batched
from models.actor_critic import FJSPActorCritic
from solvers.list_scheduler import critical_path_local_search
from solvers.lp_rounding import LpRoundingResult, solve_lp_rounding
from solvers.milp import (
    milp_episode_metrics,
    solve_makespan,
    validate_milp_schedule,
)
from utils import get_device, get_logger, safe_mean

logger = get_logger(__name__)


@dataclass
class EvalResult:
    """Aggregate metrics from a deterministic or Best-of-K evaluation run."""

    mean_makespan: float
    std_makespan: float
    mean_ep_length: float
    std_ep_length: float
    success_rate: float
    mean_inference_time_s: float
    n_episodes: int
    n_success: int = 0
    n_failure: int = 0
    n_timeout: int = 0
    mean_episode_time_s: float = 0.0
    num_samples: int = 1
    episode_makespans: Tuple[float, ...] = ()
    episode_lower_bounds: Tuple[float, ...] = ()
    episode_is_optimal: Tuple[bool, ...] = ()
    n_optimal: int = 0

    @property
    def median_makespan(self) -> float:
        """Median makespan over finite successful episodes."""
        finite = [float(m) for m in self.episode_makespans if np.isfinite(m)]
        if finite:
            return float(np.median(np.asarray(finite, dtype=np.float64)))
        return float(self.mean_makespan)

    def format_summary(self) -> str:
        """Human-readable multi-line summary."""
        ep_ms = (
            self.mean_episode_time_s * 1000.0
            if self.mean_episode_time_s > 0.0
            else self.mean_inference_time_s * self.mean_ep_length * 1000.0
        )
        lines = [
            f"Episodes          : {self.n_episodes} (K={self.num_samples})",
            f"Successful-episode makespan : {self.mean_makespan:.4f} ± {self.std_makespan:.4f} (median={self.median_makespan:.4f})",
            f"Episode length    : {self.mean_ep_length:.2f} ± {self.std_ep_length:.2f}",
            f"Success rate      : {self.success_rate:.2%}",
            f"Success/Failure/Timeout : {self.n_success}/{self.n_failure}/{self.n_timeout}",
            f"Inference time    : {self.mean_inference_time_s * 1000:.3f} ms/step ({ep_ms:.3f} ms/ep)",
        ]
        return "\n".join(lines)


def _resolve_eval_spec(
    env_or_cfg: Union[EvalConfig, EnvConfig, BatchedFJSPEnv, Any],
    seed: Optional[int],
) -> Tuple[EnvConfig, int]:
    if isinstance(env_or_cfg, EvalConfig):
        return env_or_cfg.env, int(env_or_cfg.seed if seed is None else seed)
    if isinstance(env_or_cfg, EnvConfig):
        return env_or_cfg, int(42 if seed is None else seed)
    if isinstance(env_or_cfg, BatchedFJSPEnv):
        return env_or_cfg.env_cfg, int(env_or_cfg._base_seed if seed is None else seed)
    raise TypeError(f"Unsupported env_or_cfg type: {type(env_or_cfg)}")


def _resolve_instances(
    env_cfg: EnvConfig,
    base_seed: int,
    n_episodes: int,
    instances: Optional[Sequence[StaticInstanceData]],
) -> List[StaticInstanceData]:
    if instances is not None:
        if len(instances) < n_episodes:
            raise ValueError(
                f"Expected at least {n_episodes} instances, got {len(instances)}"
            )
        return list(instances[:n_episodes])
    return [generate_instance(env_cfg, base_seed + i) for i in range(n_episodes)]


def _iter_homogeneous_chunks(
    inst_list: Sequence[StaticInstanceData],
    chunk_eps: int,
) -> List[Tuple[int, List[StaticInstanceData]]]:
    """Split ``inst_list`` into contiguous chunks sharing ``(M, J, N)``."""
    chunks: List[Tuple[int, List[StaticInstanceData]]] = []
    idx = 0
    total = len(inst_list)
    while idx < total:
        head = inst_list[idx]
        sig = (int(head.n_machines), int(head.n_jobs), int(head.n_operations))
        end = idx + 1
        while end < total and (end - idx) < chunk_eps:
            nxt = inst_list[end]
            if (int(nxt.n_machines), int(nxt.n_jobs), int(nxt.n_operations)) != sig:
                break
            end += 1
        chunks.append((idx, list(inst_list[idx:end])))
        idx = end
    return chunks


def _chunk_env_cfg(base_cfg: EnvConfig, inst: StaticInstanceData) -> EnvConfig:
    avg_ops = max(1, math.ceil(int(inst.n_operations) / max(int(inst.n_jobs), 1)))
    return replace(
        base_cfg,
        n_machines=int(inst.n_machines),
        n_jobs=int(inst.n_jobs),
        avg_operations_per_job=avg_ops,
        time_step=float(inst.time_step),
    )


def _resolve_device(env_or_cfg: Any) -> torch.device:
    if isinstance(env_or_cfg, BatchedFJSPEnv):
        return env_or_cfg.device
    if isinstance(env_or_cfg, EvalConfig):
        return get_device(env_or_cfg.device)
    return torch.device("cpu")


@torch.no_grad()
def evaluate_policy_fjsp(
    model: FJSPActorCritic,
    env_or_cfg: Union[EvalConfig, EnvConfig, BatchedFJSPEnv, Any],
    n_episodes: int = 20,
    deterministic: bool = True,
    *,
    seed: Optional[int] = None,
    num_samples: int = 1,
    temperature: float = 0.7,
    validate: bool = True,
    eval_batch_size: Optional[int] = None,
    instances: Optional[Sequence[StaticInstanceData]] = None,
    polish: bool = False,
) -> EvalResult:
    """Evaluate ``FJSPActorCritic`` in batched parallel mode (greedy or Best-of-K).

    Episode ``i`` uses exact held-out instance ``seed + i`` (or ``instances[i]``).
    When ``num_samples = K > 1``, replica ``0`` runs greedy ``argmax`` and
    replicas ``1..K-1`` sample with ``temperature``, picking the lowest valid
    classic ``C_max``. Reported ``ms/ep`` is end-to-end wall-clock per instance.
    """
    if n_episodes <= 0:
        raise ValueError(f"n_episodes must be positive, got {n_episodes}")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")

    env_cfg, base_seed = _resolve_eval_spec(env_or_cfg, seed)
    k = int(num_samples)
    temp = max(float(temperature), 1e-4)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    inst_list = _resolve_instances(env_cfg, base_seed, n_episodes, instances)
    default_chunk = max(1, 128 // k)
    chunk_eps = max(1, min(n_episodes, int(eval_batch_size) if eval_batch_size is not None else default_chunk))

    episode_lengths: List[float] = []
    episode_makespans: List[float] = []
    episode_successes: List[float] = []
    episode_timeouts: List[float] = []
    total_solve_s = 0.0

    benv: Optional[BatchedFJSPEnv] = None
    last_env_sig: Optional[Tuple[int, int, int, int]] = None

    try:
        for start_idx, chunk in _iter_homogeneous_chunks(inst_list, chunk_eps):
            c_len = len(chunk)
            batch_size = c_len * k
            head = chunk[0]
            env_sig = (batch_size, int(head.n_machines), int(head.n_jobs), int(head.n_operations))
            if benv is None or env_sig != last_env_sig:
                if benv is not None:
                    benv.close()
                benv = BatchedFJSPEnv(
                    _chunk_env_cfg(env_cfg, head),
                    n_envs=batch_size,
                    seed=base_seed,
                    device=device,
                    auto_reset=False,
                    use_prefetcher=False,
                    record_completed_schedules=bool(validate or polish),
                    n_operations=int(head.n_operations),
                )
                last_env_sig = env_sig

            replicated = [inst for inst in chunk for _ in range(k)]

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            obs = benv.reset(instances=replicated)
            dones = torch.zeros(batch_size, dtype=torch.bool, device=device)
            while not bool(dones.all().item()):
                if k == 1:
                    flat_actions, _, _, _ = model.act(
                        obs,
                        deterministic=deterministic,
                        temperature=temp,
                    )
                else:
                    h_mach, h_op = model.encoder(obs)
                    cand_logits, _ = model._actor_cand_logits(h_mach, h_op, obs)
                    logits_ck = cand_logits.view(c_len, k, -1)
                    greedy_cand = logits_ck[:, 0, :].argmax(dim=-1, keepdim=True)  # (C, 1)
                    if deterministic:
                        sample_logits = logits_ck[:, 1:, :] / temp
                        sampled = Categorical(logits=sample_logits).sample()  # (C, K-1)
                        cand_ck = torch.cat([greedy_cand, sampled], dim=1)
                    else:
                        sample_logits = logits_ck[:, :, :] / temp
                        cand_ck = Categorical(logits=sample_logits).sample()
                    cand_actions = cand_ck.reshape(batch_size)
                    flat_actions = model.cand_to_flat(cand_actions, obs)

                obs, _rew, dones, info = benv.step(flat_actions)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            solve_chunk_s = time.perf_counter() - t0

            mks = info["makespans"].view(c_len, k).detach().cpu().numpy()
            succ = info["success"].view(c_len, k).detach().cpu().numpy()
            lens = info["episode_lengths"].view(c_len, k).detach().cpu().numpy()

            t_polish0 = time.perf_counter()
            for c in range(c_len):
                valid_k = np.flatnonzero(succ[c] & np.isfinite(mks[c]))
                if valid_k.size == 0:
                    episode_makespans.append(float("inf"))
                    episode_successes.append(0.0)
                    episode_lengths.append(float(lens[c, 0]))
                    episode_timeouts.append(0.0)
                    continue
                best_k = int(valid_k[int(np.argmin(mks[c, valid_k]))])
                best_mk = float(mks[c, best_k])
                slot = c * k + best_k
                if polish:
                    inst_obj = benv.get_instance(slot)
                    sched_obj = critical_path_local_search(inst_obj, benv.get_schedule_result(slot))
                    best_mk = float(sched_obj.makespan)
                    if validate:
                        viols = validate_milp_schedule(inst_obj, sched_obj)
                        if viols:
                            raise RuntimeError(f"Invalid polished schedule on ep {start_idx + c}: {viols[:3]}")
                elif validate:
                    viols = validate_milp_schedule(
                        benv.get_instance(slot),
                        benv.get_schedule_result(slot),
                    )
                    if viols:
                        raise RuntimeError(f"Invalid schedule on ep {start_idx + c}: {viols[:3]}")
                episode_makespans.append(best_mk)
                episode_successes.append(1.0)
                episode_lengths.append(float(lens[c, best_k]))
                episode_timeouts.append(0.0)

            if polish:
                solve_chunk_s += time.perf_counter() - t_polish0
            total_solve_s += solve_chunk_s
    finally:
        if benv is not None:
            benv.close()
        if was_training:
            model.train()

    mean_ep_len = float(np.mean(episode_lengths)) if episode_lengths else 0.0
    mean_ep_time_s = total_solve_s / float(n_episodes)
    mean_step_time_s = mean_ep_time_s / max(mean_ep_len, 1.0)
    res = _aggregate_eval(
        episode_lengths,
        episode_makespans,
        episode_successes,
        episode_timeouts,
        [mean_step_time_s],
    )
    res.mean_episode_time_s = mean_ep_time_s
    res.num_samples = k
    return res


def _evaluate_batched_fjsp(
    env_or_cfg: Union[EvalConfig, EnvConfig, BatchedFJSPEnv, Any],
    *,
    n_episodes: int,
    seed: Optional[int],
    eval_batch_size: Optional[int],
    instances: Optional[Sequence[StaticInstanceData]],
    validate: bool,
    label: str,
    select_actions_fn: Any,
    sync_cuda: bool = False,
) -> EvalResult:
    """Shared batched rollout loop for non-policy baselines on ``BatchedFJSPEnv``."""
    if n_episodes <= 0:
        raise ValueError(f"n_episodes must be positive, got {n_episodes}")
    env_cfg, base_seed = _resolve_eval_spec(env_or_cfg, seed)
    device = _resolve_device(env_or_cfg)
    inst_list = _resolve_instances(env_cfg, base_seed, n_episodes, instances)
    default_chunk = 128 if env_cfg.n_operations <= 32 else 64
    chunk_eps = max(1, min(n_episodes, int(eval_batch_size) if eval_batch_size is not None else default_chunk))

    episode_lengths: List[float] = []
    episode_makespans: List[float] = []
    episode_successes: List[float] = []
    episode_timeouts: List[float] = []
    total_solve_s = 0.0

    benv: Optional[BatchedFJSPEnv] = None
    last_env_sig: Optional[Tuple[int, int, int, int]] = None
    try:
        for start_idx, chunk in _iter_homogeneous_chunks(inst_list, chunk_eps):
            c_len = len(chunk)
            head = chunk[0]
            env_sig = (c_len, int(head.n_machines), int(head.n_jobs), int(head.n_operations))
            if benv is None or env_sig != last_env_sig:
                if benv is not None:
                    benv.close()
                benv = BatchedFJSPEnv(
                    _chunk_env_cfg(env_cfg, head),
                    n_envs=c_len,
                    seed=base_seed,
                    device=device,
                    auto_reset=False,
                    use_prefetcher=False,
                    record_completed_schedules=validate,
                    n_operations=int(head.n_operations),
                )
                last_env_sig = env_sig

            if sync_cuda and device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            obs = benv.reset(instances=chunk)
            dones = torch.zeros(c_len, dtype=torch.bool, device=device)
            while not bool(dones.all().item()):
                actions = select_actions_fn(benv, obs)
                obs, _rew, dones, info = benv.step(actions)

            if sync_cuda and device.type == "cuda":
                torch.cuda.synchronize(device)
            total_solve_s += time.perf_counter() - t0

            mks = info["makespans"].detach().cpu().numpy()
            succ = info["success"].detach().cpu().numpy()
            lens = info["episode_lengths"].detach().cpu().numpy()
            for c in range(c_len):
                ok = bool(succ[c]) and bool(np.isfinite(mks[c]))
                if ok and validate:
                    viols = validate_milp_schedule(
                        benv.get_instance(c),
                        benv.get_schedule_result(c),
                    )
                    if viols:
                        raise RuntimeError(
                            f"Invalid {label} schedule on ep {start_idx + c}: {viols[:3]}"
                        )
                episode_makespans.append(float(mks[c]) if ok else float("inf"))
                episode_successes.append(1.0 if ok else 0.0)
                episode_lengths.append(float(lens[c]))
                episode_timeouts.append(0.0)
    finally:
        if benv is not None:
            benv.close()

    mean_ep_len = float(np.mean(episode_lengths)) if episode_lengths else 0.0
    mean_ep_time_s = total_solve_s / float(n_episodes)
    mean_step_time_s = mean_ep_time_s / max(mean_ep_len, 1.0)
    result = _aggregate_eval(
        episode_lengths,
        episode_makespans,
        episode_successes,
        episode_timeouts,
        [mean_step_time_s],
    )
    result.mean_episode_time_s = mean_ep_time_s
    return result


def evaluate_random_fjsp(
    env_or_cfg: Union[EvalConfig, EnvConfig, BatchedFJSPEnv, Any],
    n_episodes: int = 20,
    seed: int = 42,
    *,
    eval_batch_size: Optional[int] = None,
    instances: Optional[Sequence[StaticInstanceData]] = None,
    validate: bool = True,
) -> EvalResult:
    """Infer classic FJSP schedules with uniform random valid actions on ``BatchedFJSPEnv``."""
    _env_cfg, base_seed = _resolve_eval_spec(env_or_cfg, seed)
    rng = np.random.default_rng(int(base_seed))
    result = _evaluate_batched_fjsp(
        env_or_cfg,
        n_episodes=n_episodes,
        seed=seed,
        eval_batch_size=eval_batch_size,
        instances=instances,
        validate=validate,
        label="random",
        select_actions_fn=lambda _benv, obs: sample_masked_random_actions(
            obs.action_mask.detach().cpu().numpy(), rng
        ),
    )
    logger.info("Random evaluation finished:\n%s", result.format_summary())
    return result


def evaluate_heuristic_fjsp(
    env_or_cfg: Union[EvalConfig, EnvConfig, BatchedFJSPEnv, Any],
    rule: str,
    n_episodes: int = 20,
    *,
    seed: Optional[int] = None,
    eval_batch_size: Optional[int] = None,
    instances: Optional[Sequence[StaticInstanceData]] = None,
    validate: bool = True,
) -> EvalResult:
    """Infer classic FJSP schedules with a batched dispatching rule on ``BatchedFJSPEnv``."""
    result = _evaluate_batched_fjsp(
        env_or_cfg,
        n_episodes=n_episodes,
        seed=seed,
        eval_batch_size=eval_batch_size,
        instances=instances,
        validate=validate,
        label=rule,
        select_actions_fn=lambda benv, _obs: select_heuristic_actions_batched(
            benv, rule, validate=False
        ),
        sync_cuda=True,
    )
    logger.info("Heuristic evaluation finished (%s):\n%s", rule, result.format_summary())
    return result


def evaluate_milp_fjsp(
    env_or_cfg: Union[EvalConfig, EnvConfig, BatchedFJSPEnv, Any],
    n_episodes: int = 20,
    seed: Optional[int] = None,
    *,
    time_limit: Optional[float] = None,
    instances: Optional[Sequence[StaticInstanceData]] = None,
    validate: bool = True,
) -> EvalResult:
    """Solve each held-out instance with the tightened makespan MILP (HiGHS)."""
    if n_episodes <= 0:
        raise ValueError(f"n_episodes must be positive, got {n_episodes}")
    env_cfg, base_seed = _resolve_eval_spec(env_or_cfg, seed)
    inst_list = _resolve_instances(env_cfg, base_seed, n_episodes, instances)

    episode_lengths: List[float] = []
    episode_makespans: List[float] = []
    episode_lower_bounds: List[float] = []
    episode_successes: List[float] = []
    episode_timeouts: List[float] = []
    episode_is_optimal: List[bool] = []
    inference_times: List[float] = []
    n_optimal = 0

    logger.info(
        "Starting MILP evaluation: n_episodes=%d seed=%d time_limit=%s",
        n_episodes,
        base_seed,
        time_limit,
    )

    for ep_idx, static_inst in enumerate(inst_list):
        start = time.perf_counter()
        instance = static_to_fjsp_instance(static_inst)
        milp = solve_makespan(instance, time_limit=time_limit)
        inference_times.append(time.perf_counter() - start)

        ep = milp_episode_metrics(instance, milp)
        if ep["success"] and validate:
            viols = validate_milp_schedule(instance, milp)
            if viols:
                raise RuntimeError(f"Invalid MILP schedule on ep {ep_idx}: {viols[:3]}")
        is_opt = bool(ep.get("is_optimal", False))
        if is_opt:
            n_optimal += 1
        episode_lengths.append(float(ep["l"]))
        episode_makespans.append(float(ep["makespan"]))
        episode_lower_bounds.append(float(milp.lower_bound))
        episode_successes.append(1.0 if ep["success"] else 0.0)
        episode_timeouts.append(1.0 if ep.get("truncated") else 0.0)
        episode_is_optimal.append(is_opt)

    result = _aggregate_eval(
        episode_lengths,
        episode_makespans,
        episode_successes,
        episode_timeouts,
        inference_times,
        episode_lower_bounds=episode_lower_bounds,
        episode_is_optimal=episode_is_optimal,
        n_optimal=n_optimal,
    )
    result.mean_episode_time_s = result.mean_inference_time_s
    logger.info("MILP evaluation finished:\n%s", result.format_summary())
    return result


@dataclass
class LpEpisodeRecord:
    """Per-instance LP-rounding metrics for the eval suite."""

    episode: int
    seed: int
    lp_lower_bound: float
    makespan: float
    runtime_s: float
    rounding_trials: int
    best_rule: str
    n_fractional: int
    lp_status: str
    max_constraint_violation: float = float("inf")
    assignment_sum_violation: float = float("inf")
    opt: Optional[float] = None
    milp_lower_bound: Optional[float] = None
    lp_to_opt_gap: Optional[float] = None
    sol_to_opt_gap: Optional[float] = None
    rule_makespans: Dict[str, float] = field(default_factory=dict)


def _lp_episode_metrics(instance, result: LpRoundingResult) -> dict:
    if result.status == "Feasible" and np.isfinite(result.makespan):
        return {
            "l": float(instance.n_operations),
            "makespan": float(result.makespan),
            "success": True,
            "truncated": False,
        }
    return {
        "l": float(instance.n_operations),
        "makespan": float("inf"),
        "success": False,
        "truncated": result.lp_status != "Optimal",
    }


def _gap(numer: float, denom: float) -> Optional[float]:
    if not (np.isfinite(numer) and np.isfinite(denom)) or abs(denom) <= 1e-12:
        return None
    return float(numer / denom)


def evaluate_lp_rounding_fjsp(
    env_or_cfg: Union[EvalConfig, EnvConfig, BatchedFJSPEnv, Any],
    n_episodes: int = 20,
    seed: Optional[int] = None,
    *,
    rounding_trials: int = 20,
    time_limit: Optional[float] = None,
    compare_milp: bool = False,
    milp_time_limit: Optional[float] = None,
    instances: Optional[Sequence[StaticInstanceData]] = None,
    polish: bool = True,
    validate: bool = True,
) -> Tuple[EvalResult, List[LpEpisodeRecord]]:
    """Solve each held-out instance with LP relaxation + alpha-point rounding."""
    if n_episodes <= 0:
        raise ValueError(f"n_episodes must be positive, got {n_episodes}")
    if rounding_trials < 1:
        raise ValueError(f"rounding_trials must be >= 1, got {rounding_trials}")

    env_cfg, base_seed = _resolve_eval_spec(env_or_cfg, seed)
    inst_list = _resolve_instances(env_cfg, base_seed, n_episodes, instances)

    episode_lengths: List[float] = []
    episode_makespans: List[float] = []
    episode_lower_bounds: List[float] = []
    episode_successes: List[float] = []
    episode_timeouts: List[float] = []
    episode_is_optimal: List[bool] = []
    inference_times: List[float] = []
    records: List[LpEpisodeRecord] = []

    logger.info(
        "Starting LP-rounding evaluation: n_episodes=%d seed=%d trials=%d "
        "time_limit=%s compare_milp=%s",
        n_episodes,
        base_seed,
        rounding_trials,
        time_limit,
        compare_milp,
    )

    for ep_idx, static_inst in enumerate(inst_list):
        ep_seed = int(base_seed) + int(ep_idx)
        start = time.perf_counter()
        instance = static_to_fjsp_instance(static_inst)
        lp_res = solve_lp_rounding(
            instance,
            seed=ep_seed,
            rounding_trials=int(rounding_trials),
            time_limit=time_limit,
            polish=polish,
        )
        runtime_s = time.perf_counter() - start
        inference_times.append(runtime_s)

        ep = _lp_episode_metrics(instance, lp_res)
        if ep["success"] and validate:
            viols = validate_milp_schedule(instance, lp_res.as_schedule())
            if viols:
                raise RuntimeError(f"Invalid LP-rounding schedule on ep {ep_idx}: {viols[:3]}")
        episode_lengths.append(float(ep["l"]))
        episode_makespans.append(float(ep["makespan"]))
        episode_lower_bounds.append(float(lp_res.lp_lower_bound))
        episode_successes.append(1.0 if ep["success"] else 0.0)
        episode_timeouts.append(1.0 if ep.get("truncated") else 0.0)

        opt: Optional[float] = None
        milp_lb: Optional[float] = None
        lp_to_opt: Optional[float] = None
        sol_to_opt: Optional[float] = None
        if compare_milp:
            milp = solve_makespan(
                instance,
                time_limit=milp_time_limit if milp_time_limit is not None else time_limit,
            )
            milp_lb = float(milp.lower_bound) if np.isfinite(milp.lower_bound) else None
            if milp.status == "Optimal" and np.isfinite(milp.makespan):
                opt = float(milp.makespan)
                lp_to_opt = _gap(opt - float(lp_res.lp_lower_bound), opt)
                sol_to_opt = _gap(float(lp_res.makespan) - opt, opt)

        records.append(
            LpEpisodeRecord(
                episode=int(ep_idx),
                seed=ep_seed,
                lp_lower_bound=float(lp_res.lp_lower_bound),
                makespan=float(lp_res.makespan),
                runtime_s=float(runtime_s),
                rounding_trials=int(rounding_trials),
                best_rule=str(lp_res.best_rule or ""),
                n_fractional=int(lp_res.n_fractional),
                lp_status=str(lp_res.lp_status),
                max_constraint_violation=float(lp_res.max_constraint_violation),
                assignment_sum_violation=float(lp_res.assignment_sum_violation),
                opt=opt,
                milp_lower_bound=milp_lb,
                lp_to_opt_gap=lp_to_opt,
                sol_to_opt_gap=sol_to_opt,
                rule_makespans=dict(lp_res.rule_makespans),
            )
        )

    result = _aggregate_eval(
        episode_lengths,
        episode_makespans,
        episode_successes,
        episode_timeouts,
        inference_times,
        episode_lower_bounds=episode_lower_bounds,
    )
    result.mean_episode_time_s = result.mean_inference_time_s
    logger.info("LP-rounding evaluation finished:\n%s", result.format_summary())
    return result, records


def print_eval_result(result: EvalResult, title: str = "FJSP PPO Evaluation Results") -> None:
    """Print evaluation metrics to stdout."""
    print("=" * 60)
    print(title)
    print("=" * 60)
    print(result.format_summary())
    print("=" * 60)


def sample_masked_random_actions(
    action_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one action per env uniformly among valid mask entries."""
    mask = np.asarray(action_mask, dtype=np.float32)
    if mask.ndim == 1:
        mask = mask.reshape(1, -1)
    if mask.ndim != 2:
        raise ValueError(f"action_mask must be 1D or 2D, got shape {mask.shape}")

    n_envs = mask.shape[0]
    actions = np.zeros(n_envs, dtype=np.int64)
    for i in range(n_envs):
        valid = np.flatnonzero(mask[i] > 0.5)
        if valid.size == 0:
            raise ValueError(f"empty action mask for env {i}")
        actions[i] = int(rng.choice(valid))
    return actions


def _aggregate_eval(
    episode_lengths,
    episode_makespans,
    episode_successes,
    episode_timeouts,
    inference_times,
    *,
    episode_lower_bounds: Sequence[float] = (),
    episode_is_optimal: Sequence[bool] = (),
    n_optimal: int = 0,
) -> EvalResult:
    n_success = int(sum(1 for s in episode_successes if s > 0.5))
    n_timeout = int(sum(1 for t in episode_timeouts if t > 0.5))
    n_failure = max(0, int(len(episode_successes) - n_success - n_timeout))
    success_makespans = [
        m
        for m, s in zip(episode_makespans, episode_successes)
        if s > 0.5 and np.isfinite(m)
    ]
    return EvalResult(
        mean_makespan=float(np.mean(success_makespans))
        if success_makespans
        else float("inf"),
        std_makespan=float(np.std(success_makespans)) if success_makespans else float("nan"),
        mean_ep_length=float(np.mean(episode_lengths)),
        std_ep_length=float(np.std(episode_lengths)),
        success_rate=float(np.mean(episode_successes)),
        mean_inference_time_s=safe_mean(np.asarray(inference_times, dtype=np.float64)),
        n_episodes=len(episode_makespans),
        n_success=n_success,
        n_failure=n_failure,
        n_timeout=n_timeout,
        episode_makespans=tuple(float(m) for m in episode_makespans),
        episode_lower_bounds=tuple(float(lb) for lb in episode_lower_bounds),
        episode_is_optimal=tuple(bool(o) for o in episode_is_optimal),
        n_optimal=int(n_optimal),
    )


__all__ = [
    "EvalResult",
    "LpEpisodeRecord",
    "evaluate_heuristic_fjsp",
    "evaluate_lp_rounding_fjsp",
    "evaluate_milp_fjsp",
    "evaluate_policy_fjsp",
    "evaluate_random_fjsp",
    "print_eval_result",
    "sample_masked_random_actions",
]
