"""Stage 3 tests: TD(lambda), normalized entropy, group-G rollouts, SLIM, and multi-scale PPO."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from config import EnvConfig, get_debug_train_config
from envs.batched_fjsp_env import BatchedFJSPEnv
from models.actor_critic import FJSPActorCritic
from training.make_env import make_batched_env
from training.multi_scale_eval import clear_stratum_cache
from training.ppo_trainer import PPOTrainer, cosine_schedule, cosine_value_schedule
from training.rollout_buffer import TensorRolloutBuffer


def test_td_lambda_bootstrapping_differs_from_monte_carlo():
    cfg = get_debug_train_config()
    env = BatchedFJSPEnv(cfg.env, n_envs=1, seed=0, auto_reset=False, use_prefetcher=False)
    policy = FJSPActorCritic(cfg.model)
    try:
        obs = env.reset(seeds=[0])
        buf_mc = TensorRolloutBuffer(4, 1, cfg.env.n_operations, cfg.env.n_machines, cfg.env.n_jobs, torch.device("cpu"))
        buf_td = TensorRolloutBuffer(4, 1, cfg.env.n_operations, cfg.env.n_machines, cfg.env.n_jobs, torch.device("cpu"))
        for t in range(4):
            fa, ca, lp, _val = policy.act(obs)
            next_obs, rew, dones, info = env.step(fa)
            fake_val = torch.tensor([float(t + 1) * 0.5])
            buf_mc.add(obs, ca, lp, fake_val, rew, dones, makespans=info["makespans"], success=info["success"])
            buf_td.add(obs, ca, lp, fake_val, rew, dones, makespans=info["makespans"], success=info["success"])
            obs = next_obs
        last_v = torch.tensor([2.5])
        last_d = torch.tensor([False])
        buf_mc.compute_gae(last_v, last_d, gamma=1.0, gae_lambda=1.0)
        buf_td.compute_gae(last_v, last_d, gamma=1.0, gae_lambda=0.97)
        assert not torch.allclose(buf_mc.returns, buf_td.returns, atol=1e-4)
    finally:
        env.close()


def test_action_count_normalized_entropy_lies_in_unit_interval():
    cfg = get_debug_train_config()
    policy = FJSPActorCritic(cfg.model)
    for env_cfg in [
        EnvConfig(n_machines=1, n_jobs=1, avg_operations_per_job=1),
        EnvConfig(n_machines=2, n_jobs=2, avg_operations_per_job=2),
        EnvConfig(n_machines=10, n_jobs=15, avg_operations_per_job=4),
    ]:
        env = BatchedFJSPEnv(env_cfg, n_envs=2, seed=0, auto_reset=False, use_prefetcher=False)
        try:
            obs = env.reset(seeds=[0, 1])
            _, cand_a, _, _ = policy.act(obs)
            _, _, _, ent = policy.evaluate_actions(obs, cand_a)
            assert bool((ent >= 0.0).all().item())
            assert bool((ent <= 1.0 + 1e-6).all().item())
        finally:
            env.close()


def test_group_8_replication_hybrid_advantages_and_slim_mask():
    cfg = get_debug_train_config()
    cfg.n_envs = 16
    cfg.group_size = 8
    env = BatchedFJSPEnv(
        cfg.env,
        n_envs=16,
        seed=0,
        auto_reset=True,
        use_prefetcher=False,
        group_size=8,
    )
    buf = TensorRolloutBuffer(
        n_steps=cfg.env.n_operations,
        n_envs=16,
        n_operations=cfg.env.n_operations,
        n_machines=cfg.env.n_machines,
        r_cap=cfg.env.n_jobs,
        device=torch.device("cpu"),
    )
    policy = FJSPActorCritic(cfg.model)
    try:
        obs = env.reset()
        # 16 envs with group_size=8 -> 2 unique episode IDs!
        assert len(set(obs.episode_ids.tolist())) == 2
        assert torch.all(obs.episode_ids[:8] == obs.episode_ids[0])
        assert torch.all(obs.episode_ids[8:] == obs.episode_ids[8])

        for _ in range(cfg.env.n_operations):
            fa, ca, lp, val = policy.act(obs, deterministic=False)
            next_obs, rew, dones, info = env.step(fa)
            buf.add(
                obs,
                ca,
                lp,
                val,
                rew,
                dones,
                makespans=info["makespans"],
                success=info["success"],
            )
            obs = next_obs

        assert len(buf._static_proc) == 2
        buf.compute_gae(policy.predict_values(obs), dones, gamma=1.0, gae_lambda=0.97)
        buf.compute_group_hybrid_advantages(8, terminal_weight=0.3)
        assert torch.isfinite(buf.advantages).all()

        # At least one group should have spread across 8 stochastic replicas
        assert int(buf.slim_winner_mask.sum().item()) in (0, cfg.env.n_operations, 2 * cfg.env.n_operations)
    finally:
        env.close()


def test_cosine_lr_and_entropy_schedules():
    lr_sched = cosine_schedule(3e-4, end_fraction=0.1, warmup_fraction=0.05)
    assert lr_sched(1.0) == pytest.approx(3e-5)
    assert lr_sched(0.95) == pytest.approx(3e-4)
    assert lr_sched(0.0) == pytest.approx(3e-5)

    ent_sched = cosine_value_schedule(0.015, 0.002)
    assert ent_sched(1.0) == pytest.approx(0.015)
    assert ent_sched(0.0) == pytest.approx(0.002)


def test_multi_scale_bucketed_trainer_end_to_end(tmp_path: Path):
    clear_stratum_cache()
    cfg = get_debug_train_config()
    cfg.n_envs = 8
    cfg.group_size = 4
    cfg.ppo.n_steps = 12
    cfg.ppo.batch_size = 32
    cfg.ppo.total_timesteps = 384
    cfg.checkpoint_dir = str(tmp_path / "ckpts")
    cfg.tensorboard_log = str(tmp_path / "logs")
    cfg.eval_freq_updates = 2
    cfg.checkpoint_freq_updates = 2
    cfg.multi_scale_eval = True
    cfg.multi_scale_eval_episodes = 1
    cfg.best_metric = "stratified_cmax"
    cfg.multi_scale_buckets = (
        EnvConfig(n_machines=4, n_jobs=3, avg_operations_per_job=4),
        EnvConfig(n_machines=6, n_jobs=4, avg_operations_per_job=4),
        EnvConfig(n_machines=5, n_jobs=6, avg_operations_per_job=3),
    )

    env = make_batched_env(cfg, n_envs=8, auto_reset=True, use_prefetcher=False)
    try:
        trainer = PPOTrainer(cfg, env, enable_tensorboard=False)
        trainer.learn(total_timesteps=384)
        assert cfg.latest_model_path().is_file()
        assert cfg.best_model_path().is_file()
        assert trainer.last_multi_stratum_result is not None
    finally:
        env.close()
        clear_stratum_cache()


def test_slim_winner_selection_and_late_stage_loss(tmp_path: Path):
    cfg = get_debug_train_config()
    cfg.device = "cpu"
    cfg.n_envs = 8
    cfg.group_size = 4
    cfg.ppo.n_steps = cfg.env.n_operations
    cfg.ppo.batch_size = 16
    cfg.ppo.n_epochs = 1
    cfg.ppo.total_timesteps = 1000
    cfg.ppo.slim_coef = 0.2
    cfg.checkpoint_dir = str(tmp_path / "ckpts")
    cfg.tensorboard_log = str(tmp_path / "logs")

    env = BatchedFJSPEnv(
        cfg.env,
        n_envs=8,
        seed=0,
        auto_reset=True,
        use_prefetcher=False,
        group_size=4,
    )
    try:
        trainer = PPOTrainer(cfg, env, enable_tensorboard=False)
        obs = env.reset()
        buf = trainer.buffer
        buf.reset()
        n_ops = cfg.env.n_operations
        for step_idx in range(n_ops):
            fa, ca, lp, val = trainer.policy.act(obs, deterministic=False)
            next_obs, rew, dones, info = env.step(fa)
            # Group 0 (slots 0..3): all tied at 20.0 -> 0 SLIM winners.
            # Group 1 (slots 4..7): slot 5 wins (12.0 < median 22.0) -> exact column 5 marked.
            mks = (
                torch.tensor([20.0, 20.0, 20.0, 20.0, 25.0, 12.0, 22.0, 24.0])
                if step_idx == n_ops - 1
                else info["makespans"]
            )
            buf.add(obs, ca, lp, val, rew, dones, makespans=mks, success=info["success"])
            obs = next_obs

        buf.compute_gae(trainer.policy.predict_values(obs), dones, gamma=1.0, gae_lambda=0.97)
        buf.compute_group_hybrid_advantages(4, terminal_weight=0.3)

        assert int(buf.slim_winner_mask[:, 0:4].sum().item()) == 0
        assert int(buf.slim_winner_mask[:, 4:8].sum().item()) == n_ops
        assert bool(buf.slim_winner_mask[:, 5].all().item())

        # Early training (<80%): SLIM must stay inactive
        trainer._total_target_timesteps = 1000
        trainer.num_timesteps = 500
        stats_early = trainer.ppo_update(buffer=buf)
        assert stats_early["slim_loss"] == 0.0

        # Late training (>=80%): SLIM must activate with strictly positive cross-entropy loss
        trainer.num_timesteps = 850
        stats_late = trainer.ppo_update(buffer=buf)
        assert stats_late["slim_loss"] > 0.0
    finally:
        env.close()


def test_train_cli_debug_multi_scale_precedence(monkeypatch: pytest.MonkeyPatch):
    import train as train_cli

    captured = {}

    def _fake_train(cfg, args):
        captured["cfg"] = train_cli.apply_args(cfg, args)
        return None

    monkeypatch.setattr(train_cli, "train", _fake_train)
    assert train_cli.main(["--debug", "--multi-scale"]) == 0
    cfg_dm = captured["cfg"]
    ref_debug = get_debug_train_config()
    assert cfg_dm.model.hidden_dim == ref_debug.model.hidden_dim
    assert cfg_dm.ppo.total_timesteps == ref_debug.ppo.total_timesteps
    assert len(cfg_dm.multi_scale_buckets) > 0
    assert cfg_dm.multi_scale_eval is True
    assert cfg_dm.best_metric == "stratified_cmax"

    assert train_cli.main(["--multi-scale"]) == 0
    cfg_ms = captured["cfg"]
    assert cfg_ms.model.hidden_dim == 128
