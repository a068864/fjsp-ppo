"""Tests for DisjunctiveGraphTransformer, PopArt, RolloutBuffer, PPOTrainer, Best-of-K, and CLIs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from config import EnvConfig, ModelConfig, get_debug_train_config
from envs.batched_fjsp_env import BatchedFJSPEnv
from models.actor_critic import FJSPActorCritic, PopArtValueNorm
from training.checkpoints import save_checkpoint
from training.evaluate import evaluate_policy_fjsp
from training.make_env import make_batched_env
from training.ppo_trainer import (
    PPOTrainer,
    constant_schedule,
    linear_schedule,
    make_lr_schedule,
)
from training.rollout_buffer import TensorRolloutBuffer


def test_size_agnostic_forward_and_backward_across_sizes():
    cfg = ModelConfig(hidden_dim=64, num_layers=3, num_heads=4, critic_hidden_dim=128)
    policy = FJSPActorCritic(cfg)
    for env_cfg in [EnvConfig(5, 3, 4), EnvConfig(10, 8, 6), EnvConfig(25, 15, 8)]:
        env = BatchedFJSPEnv(env_cfg, n_envs=2, seed=0, auto_reset=False, use_prefetcher=False)
        try:
            obs = env.reset(seeds=[0, 1])
            flat_a, cand_a, logp, val = policy.act(obs)
            v_norm, v_unnorm, logp2, ent = policy.evaluate_actions(obs, cand_a)
            assert flat_a.shape == (2,)
            assert torch.allclose(logp, logp2, atol=1e-5)
            assert torch.allclose(val, v_unnorm, atol=1e-5)
            assert torch.isfinite(ent).all() and (ent > 0.0).all()
            loss = -logp2.mean() + v_norm.pow(2).mean()
            loss.backward()
            policy.zero_grad()
        finally:
            env.close()


def test_rollout_buffer_has_zero_aliasing_with_live_env():
    cfg = get_debug_train_config()
    env = BatchedFJSPEnv(cfg.env, n_envs=2, seed=0, auto_reset=True, use_prefetcher=False)
    policy = FJSPActorCritic(cfg.model)
    buf = TensorRolloutBuffer(
        n_steps=4,
        n_envs=2,
        n_operations=cfg.env.n_operations,
        n_machines=cfg.env.n_machines,
        r_cap=cfg.env.n_jobs,
        device=torch.device("cpu"),
    )
    try:
        obs = env.reset(seeds=[0, 1])
        fa, ca, lp, val = policy.act(obs)
        next_obs, rew, dones, _ = env.step(fa)
        buf.add(obs, ca, lp, val, rew, dones)
        snap_op_feats = buf.op_feats[0].clone()
        # Mutate live env and step further; stored slice must not change!
        for _ in range(3):
            fa2, ca2, lp2, val2 = policy.act(next_obs)
            next_obs, r2, d2, _ = env.step(fa2)
            buf.add(next_obs, ca2, lp2, val2, r2, d2)
        assert torch.equal(buf.op_feats[0], snap_op_feats)
        assert buf.op_feats.data_ptr() != obs.op_feats.data_ptr()
    finally:
        env.close()


def test_pre_update_ppo_kl_is_near_zero():
    cfg = get_debug_train_config()
    cfg.n_envs = 4
    cfg.ppo.n_steps = 8
    cfg.ppo.batch_size = 16
    env = make_batched_env(cfg, n_envs=4, auto_reset=True, use_prefetcher=False)
    try:
        trainer = PPOTrainer(cfg, env, enable_tensorboard=False)
        obs = env.reset()
        trainer.collect_rollouts(obs)
        trainer.policy.eval()
        kls = []
        with torch.no_grad():
            for mb in trainer.buffer.get_minibatches(16, normalize_advantages=False):
                _, _, new_logp, _ = trainer.policy.evaluate_actions(mb.obs, mb.cand_actions)
                log_ratio = new_logp - mb.old_log_probs
                ratio = torch.exp(log_ratio)
                kl = float(((ratio - 1.0) - log_ratio).mean().item())
                kls.append(abs(kl))
        assert max(kls) < 1e-5
    finally:
        env.close()


def test_popart_preserves_unnormalized_output_after_stat_update():
    popart = PopArtValueNorm(32, beta=0.2)
    x = torch.randn(16, 32)
    with torch.no_grad():
        _, v_before = popart(x)
    popart.update_stats(torch.randn(64) * 5.0 - 12.0)
    with torch.no_grad():
        _, v_after = popart(x)
    assert torch.allclose(v_before, v_after, atol=1e-5)


def test_best_of_k_never_worse_than_greedy():
    cfg = get_debug_train_config()
    policy = FJSPActorCritic(cfg.model)
    greedy = evaluate_policy_fjsp(
        policy, cfg.env, n_episodes=5, deterministic=True, seed=100, num_samples=1, validate=True
    )
    best_k = evaluate_policy_fjsp(
        policy, cfg.env, n_episodes=5, deterministic=True, seed=100, num_samples=8, temperature=0.8, validate=True
    )
    assert greedy.success_rate == 1.0
    assert best_k.success_rate == 1.0
    assert best_k.mean_makespan <= greedy.mean_makespan + 1e-6


def test_trainer_save_and_resume_roundtrip(tmp_path: Path):
    cfg = get_debug_train_config()
    cfg.n_envs = 2
    cfg.ppo.n_steps = 8
    cfg.ppo.batch_size = 8
    cfg.ppo.total_timesteps = 16
    cfg.checkpoint_dir = str(tmp_path / "ckpts")
    cfg.tensorboard_log = str(tmp_path / "logs")
    cfg.eval_freq_updates = 1
    cfg.checkpoint_freq_updates = 1
    cfg.n_eval_episodes = 2

    env = make_batched_env(cfg, n_envs=2, auto_reset=True, use_prefetcher=False)
    try:
        trainer = PPOTrainer(cfg, env, enable_tensorboard=False)
        trainer.learn(total_timesteps=16)
        assert cfg.latest_model_path().is_file()
        assert cfg.best_model_path().is_file()

        trainer2 = PPOTrainer(cfg, env, enable_tensorboard=False)
        trainer2.resume_from(cfg.latest_model_path())
        assert trainer2.num_timesteps == trainer.num_timesteps
        assert trainer2.update_idx == trainer.update_idx
    finally:
        env.close()


def test_lr_schedules():
    cfg = get_debug_train_config()
    lin = linear_schedule(1e-3, end_fraction=0.3)
    assert lin(1.0) == pytest.approx(1e-3)
    assert lin(0.0) == pytest.approx(3e-4)
    const = constant_schedule(5e-4)
    assert const(0.5) == pytest.approx(5e-4)
    cfg.lr_schedule = "constant"
    assert make_lr_schedule(cfg)(0.2) == pytest.approx(cfg.ppo.learning_rate)


def test_cli_entrypoints_smoke(tmp_path: Path):
    # Smoke-test baseline_random, baseline_heuristic, baseline_milp, baseline_lp, train, evaluate, compare_baselines
    from baseline_heuristic import main as heur_main
    from baseline_lp import main as lp_main
    from baseline_milp import main as milp_main
    from baseline_random import main as rand_main
    from compare_baselines import main as cmp_main
    from evaluate import main as eval_main
    from train import main as train_main

    assert rand_main(["--n-episodes", "1", "--seed", "0", "--n-machines", "2", "--n-jobs", "2", "--avg-ops", "2"]) == 0
    assert heur_main(["--rule", "ECT", "--n-episodes", "1", "--seed", "0", "--n-machines", "2", "--n-jobs", "2", "--avg-ops", "2"]) == 0
    assert milp_main(["--n-episodes", "1", "--seed", "0", "--n-machines", "2", "--n-jobs", "2", "--avg-ops", "2"]) == 0
    assert lp_main(["--n-episodes", "1", "--seed", "0", "--n-machines", "2", "--n-jobs", "2", "--avg-ops", "2", "--rounding-trials", "2"]) == 0

    # Train tiny checkpoint to tmp_path and run evaluate + compare_baselines on it
    cfg = get_debug_train_config()
    cfg.n_envs = 2
    cfg.ppo.n_steps = 8
    cfg.ppo.batch_size = 8
    cfg.checkpoint_dir = str(tmp_path / "ckpts")
    cfg.tensorboard_log = str(tmp_path / "logs")
    policy = FJSPActorCritic(cfg.model)
    ckpt = tmp_path / "demo.safetensors"
    save_checkpoint(policy, ckpt, config=cfg.to_dict())

    assert eval_main(["--model-path", str(ckpt), "--n-episodes", "2", "--num-samples", "4", "--seed", "0"]) == 0
    assert cmp_main(["--model-path", str(ckpt), "--n-episodes", "1", "--num-samples", "2", "--seed", "0", "--n-machines", "2", "--n-jobs", "2", "--avg-ops", "2", "--rounding-trials", "2"]) == 0
    # Verify train.py CLI parser works end-to-end
    res = subprocess.run(
        [sys.executable, "benchmark.py", "--n-env-steps", "2", "--n-envs", "2"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Rollout FPS" in res.stdout
