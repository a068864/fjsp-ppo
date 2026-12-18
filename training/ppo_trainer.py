"""Native PyTorch PPO trainer over ``BatchedFJSPEnv`` and ``TensorRolloutBuffer``."""

from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from config import TrainConfig
from envs.batched_fjsp_env import BatchedFJSPEnv, BatchedObs
from models.actor_critic import FJSPActorCritic
from training.checkpoints import (
    load_best_score_record,
    load_policy_checkpoint,
    optim_path_for,
    save_best_score,
    save_checkpoint,
)
from training.evaluate import EvalResult, evaluate_policy_fjsp
from training.multi_scale_eval import MultiStratumEvalResult, evaluate_multi_stratum
from training.rollout_buffer import TensorRolloutBuffer
from utils import ensure_dir, get_device, get_logger

logger = get_logger(__name__)


def linear_schedule(
    initial_value: float,
    end_fraction: float = 0.3,
) -> Callable[[float], float]:
    """Linear schedule over ``progress_remaining`` in ``[1, 0]``."""
    end_fraction = float(end_fraction)
    if not 0.0 <= end_fraction <= 1.0:
        raise ValueError(f"end_fraction must be in [0, 1], got {end_fraction}")

    def schedule(progress_remaining: float) -> float:
        p = min(max(float(progress_remaining), 0.0), 1.0)
        return float(initial_value * (end_fraction + (1.0 - end_fraction) * p))

    return schedule


def cosine_schedule(
    initial_value: float,
    end_fraction: float = 0.1,
    warmup_fraction: float = 0.05,
) -> Callable[[float], float]:
    """Linear warmup followed by cosine decay over ``progress_remaining`` in ``[1, 0]``."""
    end_fraction = float(end_fraction)
    warmup_fraction = float(warmup_fraction)
    if not 0.0 <= end_fraction <= 1.0:
        raise ValueError(f"end_fraction must be in [0, 1], got {end_fraction}")
    if not 0.0 <= warmup_fraction < 1.0:
        raise ValueError(f"warmup_fraction must be in [0, 1), got {warmup_fraction}")
    min_val = float(initial_value) * end_fraction

    def schedule(progress_remaining: float) -> float:
        p_rem = min(max(float(progress_remaining), 0.0), 1.0)
        done = 1.0 - p_rem
        if warmup_fraction > 0.0 and done < warmup_fraction:
            frac = done / warmup_fraction
            return float(min_val + (float(initial_value) - min_val) * frac)
        decay_span = max(1.0 - warmup_fraction, 1e-8)
        decay_prog = min(max((done - warmup_fraction) / decay_span, 0.0), 1.0)
        cos_factor = 0.5 * (1.0 + math.cos(math.pi * decay_prog))
        return float(min_val + (float(initial_value) - min_val) * cos_factor)

    return schedule


def cosine_value_schedule(start_value: float, end_value: float) -> Callable[[float], float]:
    """Pure cosine decay from ``start_value`` to ``end_value`` over ``progress_remaining``."""
    s_val = float(start_value)
    e_val = float(end_value)

    def schedule(progress_remaining: float) -> float:
        p_rem = min(max(float(progress_remaining), 0.0), 1.0)
        done = 1.0 - p_rem
        cos_factor = 0.5 * (1.0 + math.cos(math.pi * done))
        return float(e_val + (s_val - e_val) * cos_factor)

    return schedule


def constant_schedule(initial_value: float) -> Callable[[float], float]:
    """Constant schedule."""

    def schedule(progress_remaining: float) -> float:
        del progress_remaining
        return float(initial_value)

    return schedule


def make_lr_schedule(cfg: TrainConfig) -> Callable[[float], float]:
    """Build learning-rate schedule callable from ``TrainConfig``."""
    lr = float(cfg.ppo.learning_rate)
    if cfg.lr_schedule == "cosine":
        return cosine_schedule(
            lr,
            end_fraction=float(cfg.lr_end_fraction),
            warmup_fraction=float(cfg.lr_warmup_fraction),
        )
    if cfg.lr_schedule == "linear":
        return linear_schedule(lr, end_fraction=float(cfg.lr_end_fraction))
    return constant_schedule(lr)


class PPOTrainer:
    """High-throughput native PyTorch PPO loop for FJSP."""

    def __init__(
        self,
        cfg: TrainConfig,
        env: BatchedFJSPEnv,
        *,
        policy: Optional[FJSPActorCritic] = None,
        enable_tensorboard: bool = True,
    ) -> None:
        self.cfg = cfg
        self.env = env
        self.device = get_device(cfg.device)
        self.policy = (
            policy.to(self.device)
            if policy is not None
            else FJSPActorCritic(cfg.model).to(self.device)
        )
        if cfg.model.compile_model and hasattr(torch, "compile"):
            self.policy = torch.compile(self.policy)  # type: ignore[assignment]

        self.lr_schedule = make_lr_schedule(cfg)
        self._ent_schedule = (
            cosine_value_schedule(float(cfg.ppo.ent_coef), float(cfg.ppo.ent_coef_end))
            if cfg.ppo.ent_schedule == "cosine"
            else constant_schedule(float(cfg.ppo.ent_coef))
        )
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(),
            lr=float(cfg.ppo.learning_rate),
            eps=1e-5,
        )
        self._active_group_size = int(env.group_size)
        self._bucket_pools: List[Tuple[BatchedFJSPEnv, TensorRolloutBuffer, int]] = []
        self._owned_envs: List[BatchedFJSPEnv] = []
        if cfg.multi_scale_buckets:
            for b_idx, bucket in enumerate(cfg.multi_scale_buckets):
                n_steps_k = (
                    max(1, round(int(cfg.ppo.n_steps) / max(int(bucket.n_operations), 1)))
                    * int(bucket.n_operations)
                )
                if (
                    bucket == env.env_cfg
                    and int(env.n_operations) == int(bucket.n_operations)
                    and int(env.group_size) == int(cfg.effective_group_size)
                ):
                    b_env = env
                else:
                    b_env = BatchedFJSPEnv(
                        bucket,
                        n_envs=int(cfg.n_envs),
                        seed=int(cfg.seed) + b_idx * 1009,
                        device=self.device,
                        auto_reset=True,
                        use_prefetcher=False,
                        group_size=int(cfg.effective_group_size),
                    )
                    self._owned_envs.append(b_env)
                b_buf = TensorRolloutBuffer(
                    n_steps=n_steps_k,
                    n_envs=int(cfg.n_envs),
                    n_operations=int(bucket.n_operations),
                    n_machines=int(bucket.n_machines),
                    r_cap=int(bucket.n_jobs),
                    device=self.device,
                )
                self._bucket_pools.append((b_env, b_buf, n_steps_k))
            self.buffer = self._bucket_pools[0][1]
            self._bucket_obs: List[Optional[BatchedObs]] = [None] * len(self._bucket_pools)
        else:
            self.buffer = TensorRolloutBuffer(
                n_steps=int(cfg.ppo.n_steps),
                n_envs=int(cfg.n_envs),
                n_operations=int(env.n_operations),
                n_machines=int(env.n_machines),
                r_cap=int(env.n_jobs),
                device=self.device,
            )
            self._bucket_obs = []

        self.num_timesteps = 0
        self.update_idx = 0
        self._total_target_timesteps = int(cfg.ppo.total_timesteps)
        self.best_metric = "stratified_cmax" if cfg.multi_scale_eval else str(cfg.best_metric)
        self.best_score = (
            float("inf")
            if self.best_metric in ("mean_makespan", "stratified_cmax")
            else float("-inf")
        )
        self.last_eval_result: Optional[EvalResult] = None
        self.last_multi_stratum_result: Optional[MultiStratumEvalResult] = None

        self._ep_makespans: Deque[float] = deque(maxlen=100)
        self._ep_returns: Deque[float] = deque(maxlen=100)
        self._ep_lengths: Deque[float] = deque(maxlen=100)
        self._ep_successes: Deque[float] = deque(maxlen=100)

        self._writer = None
        if enable_tensorboard and cfg.tensorboard_log:
            try:
                from torch.utils.tensorboard import SummaryWriter

                tb_dir = Path(cfg.tensorboard_log) / f"PPO_{int(cfg.seed)}"
                ensure_dir(tb_dir)
                self._writer = SummaryWriter(log_dir=str(tb_dir))
            except Exception as exc:
                logger.warning("TensorBoard disabled (%s)", exc)

    def resume_from(self, checkpoint_path: Path) -> None:
        """Load safetensors weights, optional optimizer state, and training counters."""
        loaded_policy, meta = load_policy_checkpoint(
            checkpoint_path,
            device=self.device,
            fallback_model_config=self.cfg.model,
        )
        self.policy.load_state_dict(loaded_policy.state_dict(), strict=True)
        opt_path = optim_path_for(checkpoint_path)
        if opt_path.is_file():
            opt_state = torch.load(opt_path, map_location=self.device, weights_only=True)
            self.optimizer.load_state_dict(opt_state)
        self.num_timesteps = int(meta.get("num_timesteps", 0))
        self.update_idx = int(meta.get("update_idx", 0))

        best_rec = load_best_score_record(self.cfg.checkpoint_dir)
        if best_rec is not None and best_rec.get("best_metric") == self.best_metric:
            self.best_score = float(best_rec["best_score"])
        logger.info(
            "Resumed PPOTrainer from %s (timesteps=%d, update=%d)",
            checkpoint_path,
            self.num_timesteps,
            self.update_idx,
        )

    def _update_lr(self) -> float:
        total = max(self._total_target_timesteps, 1)
        progress_remaining = max(0.0, 1.0 - float(self.num_timesteps) / float(total))
        lr = float(self.lr_schedule(progress_remaining))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    @torch.no_grad()
    def collect_rollouts(
        self,
        obs: BatchedObs,
        *,
        env: Optional[BatchedFJSPEnv] = None,
        buffer: Optional[TensorRolloutBuffer] = None,
        n_steps: Optional[int] = None,
    ) -> tuple[BatchedObs, torch.Tensor]:
        """Collect ``n_steps`` transitions across ``n_envs`` environments."""
        target_env = self.env if env is None else env
        target_buf = self.buffer if buffer is None else buffer
        steps_to_collect = int(target_buf.n_steps if n_steps is None else n_steps)

        self.policy.eval()
        target_buf.reset()
        last_dones = torch.zeros(target_env.n_envs, dtype=torch.bool, device=self.device)

        for _ in range(steps_to_collect):
            flat_actions, cand_actions, log_probs, values = self.policy.act(
                obs, deterministic=False
            )
            next_obs, rewards, dones, info = target_env.step(flat_actions)
            target_buf.add(
                obs,
                cand_actions,
                log_probs,
                values,
                rewards,
                dones,
                makespans=info["makespans"],
                success=info["success"],
            )
            self.num_timesteps += target_env.n_envs

            if bool(dones.any().item()):
                done_idx = torch.nonzero(dones, as_tuple=False).view(-1)
                mks = info["makespans"][done_idx].detach().cpu().tolist()
                rets = info["episode_returns"][done_idx].detach().cpu().tolist()
                lens = info["episode_lengths"][done_idx].detach().cpu().tolist()
                succs = info["success"][done_idx].detach().cpu().tolist()
                for mk, ret, ln, ok in zip(mks, rets, lens, succs):
                    if ok and math.isfinite(mk):
                        self._ep_makespans.append(float(mk))
                    self._ep_returns.append(float(ret))
                    self._ep_lengths.append(float(ln))
                    self._ep_successes.append(1.0 if ok else 0.0)

            obs = next_obs
            last_dones = dones

        last_values = self.policy.predict_values(obs)
        target_buf.compute_gae(
            last_values,
            last_dones,
            gamma=float(self.cfg.ppo.gamma),
            gae_lambda=float(self.cfg.ppo.gae_lambda),
        )
        self._active_group_size = int(target_env.group_size)
        if self._active_group_size > 1:
            target_buf.compute_group_hybrid_advantages(
                self._active_group_size,
                terminal_weight=float(self.cfg.ppo.terminal_weight),
            )
        return obs, last_dones

    def ppo_update(self, *, buffer: Optional[TensorRolloutBuffer] = None) -> Dict[str, float]:
        """Run ``n_epochs`` minibatch PPO SGD updates on the current buffer."""
        target_buf = self.buffer if buffer is None else buffer
        self.policy.train()
        ppo = self.cfg.ppo
        lr = self._update_lr()
        total_t = max(self._total_target_timesteps, 1)
        progress_done = min(max(float(self.num_timesteps) / float(total_t), 0.0), 1.0)
        progress_remaining = 1.0 - progress_done
        cur_ent_coef = float(self._ent_schedule(progress_remaining))
        slim_active = (
            progress_done >= float(ppo.slim_start_frac)
            and self._active_group_size >= 4
            and float(ppo.slim_coef) > 0.0
        )

        if ppo.use_popart:
            self.policy.value_head.update_stats(target_buf.returns)

        with torch.no_grad():
            y_true = target_buf.returns.reshape(-1)
            y_pred = target_buf.values.reshape(-1)
            var_y = torch.var(y_true, unbiased=False)
            explained_var = (
                float(1.0 - torch.var(y_true - y_pred, unbiased=False) / (var_y + 1e-8))
                if float(var_y.item()) > 1e-10
                else 0.0
            )

        pg_losses: List[float] = []
        v_losses: List[float] = []
        entropies: List[float] = []
        slim_losses: List[float] = []
        kls: List[float] = []
        clip_fracs: List[float] = []
        pre_norms: List[float] = []
        post_norms: List[float] = []

        early_stopped = False
        kl_early_stop = False
        epochs_completed = 0
        norm_in_mb = self._active_group_size <= 1
        mb_size = int(ppo.batch_size)
        total_trans = int(target_buf.n_steps) * int(target_buf.n_envs)
        if total_trans < mb_size:
            mb_size = total_trans

        for _epoch in range(int(ppo.n_epochs)):
            epochs_completed += 1
            epoch_kls: List[float] = []
            for mb in target_buf.get_minibatches(mb_size, normalize_advantages=norm_in_mb):
                v_norm, _v_unnorm, new_logp, entropy = self.policy.evaluate_actions(
                    mb.obs, mb.cand_actions
                )
                log_ratio = new_logp - mb.old_log_probs
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    # Unbiased Schulman k3 KL estimator
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_frac = float(
                        ((ratio - 1.0).abs() > float(ppo.clip_range)).to(torch.float32).mean().item()
                    )

                adv = mb.advantages
                surr1 = adv * ratio
                surr2 = adv * torch.clamp(
                    ratio, 1.0 - float(ppo.clip_range), 1.0 + float(ppo.clip_range)
                )
                pg_loss = -torch.min(surr1, surr2).mean()

                target_norm = self.policy.value_head.normalize(mb.returns)
                if ppo.vf_clip_range is not None:
                    old_v_norm = self.policy.value_head.normalize(mb.old_values)
                    v_clipped = old_v_norm + torch.clamp(
                        v_norm - old_v_norm, -float(ppo.vf_clip_range), float(ppo.vf_clip_range)
                    )
                    loss_unclipped = F.smooth_l1_loss(v_norm, target_norm, reduction="none")
                    loss_clipped = F.smooth_l1_loss(v_clipped, target_norm, reduction="none")
                    v_loss = 0.5 * torch.maximum(loss_unclipped, loss_clipped).mean()
                else:
                    v_loss = F.smooth_l1_loss(v_norm, target_norm)

                ent_mean = entropy.mean()
                loss = pg_loss + float(ppo.vf_coef) * v_loss - cur_ent_coef * ent_mean
                slim_val = 0.0
                if slim_active and bool(mb.slim_winner_mask.any().item()):
                    slim_term = -new_logp[mb.slim_winner_mask].mean()
                    loss = loss + float(ppo.slim_coef) * slim_term
                    slim_val = float(slim_term.item())

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                pre_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.policy.parameters(), float(ppo.max_grad_norm)
                    ).item()
                )
                post_norm = min(pre_norm, float(ppo.max_grad_norm))
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                entropies.append(float(ent_mean.item()))
                slim_losses.append(slim_val)
                kls.append(approx_kl)
                epoch_kls.append(approx_kl)
                clip_fracs.append(clip_frac)
                pre_norms.append(pre_norm)
                post_norms.append(post_norm)

                if ppo.target_kl is not None and approx_kl > 2.0 * float(ppo.target_kl):
                    early_stopped = True
                    kl_early_stop = True
                    break

            epoch_kl_exceeded = (
                ppo.target_kl is not None
                and bool(epoch_kls)
                and float(np.mean(epoch_kls)) > float(ppo.target_kl)
            )
            if epoch_kl_exceeded:
                kl_early_stop = True
            if early_stopped or epoch_kl_exceeded:
                break

        return {
            "learning_rate": lr,
            "ent_coef": cur_ent_coef,
            "policy_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "slim_loss": float(np.mean(slim_losses)) if slim_losses else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clip_fraction": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "explained_variance": explained_var,
            "grad_norm_pre_clip": float(np.mean(pre_norms)) if pre_norms else 0.0,
            "grad_norm_post_clip": float(np.mean(post_norms)) if post_norms else 0.0,
            "kl_early_stop": 1.0 if kl_early_stop else 0.0,
            "epochs_completed": float(epochs_completed),
        }

    def _maybe_save_best_score(self, score: float, *, all_feasible: bool) -> bool:
        if not all_feasible or not math.isfinite(score):
            return False
        minimize = self.best_metric in ("mean_makespan", "stratified_cmax")
        improved = (score < self.best_score) if minimize else (score > self.best_score)
        if not improved:
            return False

        self.best_score = float(score)
        save_checkpoint(
            self.policy,
            self.cfg.best_model_path(),
            config=self.cfg.to_dict(),
            optimizer=self.optimizer,
            extra={
                "best_metric": self.best_metric,
                "best_score": self.best_score,
                "num_timesteps": int(self.num_timesteps),
                "update_idx": int(self.update_idx),
            },
        )
        save_best_score(self.cfg.checkpoint_dir, self.best_score, metric=self.best_metric)
        logger.info("New best %s %.4f -> saved %s", self.best_metric, self.best_score, self.cfg.best_model_path())
        return True

    def _maybe_save_best(self, result: EvalResult) -> bool:
        if result.success_rate < 1.0:
            return False
        score = float(result.mean_makespan) if self.best_metric == "mean_makespan" else float(
            np.mean(self._ep_returns) if self._ep_returns else float("-inf")
        )
        return self._maybe_save_best_score(score, all_feasible=True)

    def _run_eval(self) -> Optional[EvalResult]:
        if self.cfg.multi_scale_eval or self.best_metric == "stratified_cmax":
            ms_res = evaluate_multi_stratum(
                self.policy,
                self.device,
                num_samples=(1,),
                n_episodes=int(self.cfg.multi_scale_eval_episodes),
                validate=True,
                include_baselines=False,
            )
            self.last_multi_stratum_result = ms_res
            strat_cmax = float(ms_res.stratified_geomean_cmax.get(1, float("inf")))
            if self._writer is not None:
                self._writer.add_scalar("eval/stratified_geomean_cmax", strat_cmax, self.num_timesteps)
                for st in ms_res.strata:
                    m = st.methods.get("PPO-K1")
                    if m is not None:
                        self._writer.add_scalar(f"eval/cmax_{st.name}", m.mean_makespan, self.num_timesteps)
            logger.info("Multi-stratum eval at update %d:\n%s", self.update_idx, ms_res.format_summary())
            self._maybe_save_best_score(strat_cmax, all_feasible=ms_res.all_feasible)
            return None

        result = evaluate_policy_fjsp(
            self.policy,
            self.cfg.env,
            n_episodes=int(self.cfg.n_eval_episodes),
            deterministic=True,
            seed=int(self.cfg.eval_seed),
            num_samples=1,
            validate=True,
        )
        self.last_eval_result = result
        self._maybe_save_best(result)
        if self._writer is not None:
            self._writer.add_scalar("eval/mean_makespan", result.mean_makespan, self.num_timesteps)
            self._writer.add_scalar("eval/success_rate", result.success_rate, self.num_timesteps)
            self._writer.add_scalar("eval/ms_per_ep", result.mean_episode_time_s * 1000.0, self.num_timesteps)
        logger.info("Eval at update %d:\n%s", self.update_idx, result.format_summary())
        return result

    def _log_update(
        self,
        stats: Dict[str, float],
        *,
        rollout_fps: float,
        total_fps: float,
        update_ms: float,
    ) -> None:
        if self._writer is not None:
            for k, v in stats.items():
                self._writer.add_scalar(f"train/{k}", v, self.num_timesteps)
            if self._ep_makespans:
                self._writer.add_scalar("rollout/makespan_mean", float(np.mean(self._ep_makespans)), self.num_timesteps)
            if self._ep_returns:
                self._writer.add_scalar("rollout/ep_rew_mean", float(np.mean(self._ep_returns)), self.num_timesteps)
            if self._ep_successes:
                self._writer.add_scalar("rollout/success_rate", float(np.mean(self._ep_successes)), self.num_timesteps)
            self._writer.add_scalar("time/fps", total_fps, self.num_timesteps)
            self._writer.add_scalar("time/rollout_fps", rollout_fps, self.num_timesteps)

        mk_s = f"{np.mean(self._ep_makespans):.2f}" if self._ep_makespans else "n/a"
        rew_s = f"{np.mean(self._ep_returns):.3f}" if self._ep_returns else "n/a"
        logger.info(
            "upd=%d steps=%d fps=%.0f (rollout=%.0f, upd=%.1fms) | Cmax=%s ret=%s | "
            "kl=%.4f ent=%.3f ev=%.3f vloss=%.4f ep=%.0f stop=%d gnorm=%.2f->%.2f lr=%.2e",
            self.update_idx,
            self.num_timesteps,
            total_fps,
            rollout_fps,
            update_ms,
            mk_s,
            rew_s,
            stats["approx_kl"],
            stats["entropy"],
            stats["explained_variance"],
            stats["value_loss"],
            stats["epochs_completed"],
            int(stats["kl_early_stop"]),
            stats["grad_norm_pre_clip"],
            stats["grad_norm_post_clip"],
            stats["learning_rate"],
        )

    def learn(self, total_timesteps: Optional[int] = None) -> FJSPActorCritic:
        """Train PPO until ``total_timesteps`` are collected."""
        ensure_dir(self.cfg.checkpoint_dir)
        target_steps = int(total_timesteps if total_timesteps is not None else self.cfg.ppo.total_timesteps)
        self._total_target_timesteps = max(target_steps, self.num_timesteps + 1)

        obs = None if self._bucket_pools else self.env.reset()

        try:
            while self.num_timesteps < target_steps:
                t_start = time.perf_counter()
                if self._bucket_pools:
                    b_idx = self.update_idx % len(self._bucket_pools)
                    b_env, b_buf, b_steps = self._bucket_pools[b_idx]
                    b_obs = self._bucket_obs[b_idx]
                    if b_obs is None:
                        b_obs = b_env.reset()
                    b_obs, _ = self.collect_rollouts(b_obs, env=b_env, buffer=b_buf, n_steps=b_steps)
                    self._bucket_obs[b_idx] = b_obs
                    steps_per_update = int(b_steps) * int(b_env.n_envs)
                    t_roll = time.perf_counter()
                    stats = self.ppo_update(buffer=b_buf)
                else:
                    assert obs is not None
                    obs, _ = self.collect_rollouts(obs)
                    steps_per_update = int(self.cfg.ppo.n_steps) * int(self.cfg.n_envs)
                    t_roll = time.perf_counter()
                    stats = self.ppo_update()
                t_end = time.perf_counter()

                self.update_idx += 1
                rollout_fps = float(steps_per_update) / max(t_roll - t_start, 1e-8)
                total_fps = float(steps_per_update) / max(t_end - t_start, 1e-8)
                update_ms = (t_end - t_roll) * 1000.0
                self._log_update(
                    stats,
                    rollout_fps=rollout_fps,
                    total_fps=total_fps,
                    update_ms=update_ms,
                )

                if self.update_idx % int(self.cfg.checkpoint_freq_updates) == 0:
                    save_checkpoint(
                        self.policy,
                        self.cfg.latest_model_path(),
                        config=self.cfg.to_dict(),
                        optimizer=self.optimizer,
                        extra={
                            "num_timesteps": int(self.num_timesteps),
                            "update_idx": int(self.update_idx),
                        },
                    )
                if self.update_idx % int(self.cfg.eval_freq_updates) == 0:
                    self._run_eval()

            # Final eval and final checkpoint
            self._run_eval()
            save_checkpoint(
                self.policy,
                self.cfg.latest_model_path(),
                config=self.cfg.to_dict(),
                optimizer=self.optimizer,
                extra={
                    "num_timesteps": int(self.num_timesteps),
                    "update_idx": int(self.update_idx),
                    "final": True,
                },
            )
            return self.policy
        finally:
            for b_env in self._owned_envs:
                b_env.close()
            if self._writer is not None:
                self._writer.flush()
                self._writer.close()


__all__ = [
    "PPOTrainer",
    "constant_schedule",
    "cosine_schedule",
    "cosine_value_schedule",
    "linear_schedule",
    "make_lr_schedule",
]
