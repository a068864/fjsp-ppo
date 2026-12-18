from argparse import Namespace
from pathlib import Path
import warnings

import pytest

from config import (
    EnvConfig,
    EvalConfig,
    ModelConfig,
    PPOConfig,
    TrainConfig,
    get_default_eval_config,
    get_debug_train_config,
    get_full_scale_eval_config,
    get_full_scale_train_config,
)
from envs.batched_fjsp_env import GLOBAL_FEATURE_DIM, MACH_FEATURE_DIM, OP_FEATURE_DIM, PAIR_FEATURE_DIM
from train import apply_args
from training.eval_cli import apply_shared_eval_args


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (lambda: EnvConfig(n_machines=0), "n_machines"),
        (lambda: EnvConfig(connection_drop_prob=1.1), "connection_drop_prob"),
        (lambda: EnvConfig(time_step=0.0), "time_step"),
        (lambda: EnvConfig(n_machines=2, min_eligible_machines=0), "min_eligible_machines"),
        (lambda: ModelConfig(hidden_dim=0), "hidden_dim"),
        (lambda: PPOConfig(n_steps=0), "n_steps"),
        (lambda: PPOConfig(batch_size=0), "batch_size"),
        (lambda: PPOConfig(n_epochs=0), "n_epochs"),
        (lambda: PPOConfig(clip_range=0.0), "clip_range"),
        (lambda: TrainConfig(seed=-1), "seed"),
        (lambda: TrainConfig(seed=2**32), "seed"),
        (lambda: TrainConfig(n_envs=0), "n_envs"),
        (lambda: TrainConfig(device="gpu"), "device"),
        (lambda: TrainConfig(checkpoint_freq_updates=0), "checkpoint_freq_updates"),
        (lambda: TrainConfig(eval_seed=-1), "eval_seed"),
        (lambda: TrainConfig(best_metric="nope"), "best_metric"),  # type: ignore[arg-type]
        (lambda: EvalConfig(n_episodes=0), "n_episodes"),
        (lambda: EvalConfig(num_samples=0), "num_samples"),
        (lambda: EvalConfig(device="cuda:-1"), "device"),
    ],
)
def test_config_constructors_reject_invalid_values(factory, message):
    with pytest.raises(ValueError, match=message):
        factory()


def test_default_configs_are_valid_and_ppo_batches_divide_rollout():
    train_cfg = get_debug_train_config()
    eval_cfg = get_default_eval_config()

    train_cfg.validate()
    eval_cfg.validate()
    assert train_cfg.env.n_machines == 5
    assert train_cfg.env.n_jobs == 3
    assert train_cfg.env.avg_operations_per_job == 4
    assert train_cfg.model.hidden_dim == 64
    assert train_cfg.model.num_layers == 3
    assert train_cfg.model.num_heads == 4
    assert train_cfg.model.operation_in_dim == OP_FEATURE_DIM
    assert train_cfg.model.machine_in_dim == MACH_FEATURE_DIM
    assert train_cfg.model.pair_in_dim == PAIR_FEATURE_DIM
    assert train_cfg.model.global_in_dim == GLOBAL_FEATURE_DIM
    assert (train_cfg.ppo.n_steps * train_cfg.n_envs) % train_cfg.ppo.batch_size == 0
    assert train_cfg.n_envs == 32
    assert train_cfg.group_size == 8
    assert train_cfg.ppo.n_steps == 96
    assert train_cfg.ppo.batch_size == 256
    assert train_cfg.ppo.n_epochs == 3
    assert train_cfg.ppo.gae_lambda == pytest.approx(0.97)
    assert train_cfg.ppo.total_timesteps == 245_760
    assert train_cfg.ppo.vf_clip_range is None
    assert train_cfg.ppo.ent_coef == pytest.approx(0.015)
    assert train_cfg.ppo.ent_coef_end == pytest.approx(0.002)
    assert train_cfg.ppo.vf_coef == pytest.approx(0.5)
    assert train_cfg.ppo.target_kl == pytest.approx(0.015)
    assert train_cfg.ppo.slim_coef == pytest.approx(0.15)
    assert train_cfg.ppo.max_grad_norm == 1.0
    assert train_cfg.lr_schedule == "cosine"
    assert train_cfg.lr_end_fraction == pytest.approx(0.1)
    assert train_cfg.ppo.n_steps >= train_cfg.env.n_operations
    assert train_cfg.ppo.n_steps % train_cfg.env.n_operations == 0
    assert train_cfg.ppo.total_timesteps % (train_cfg.ppo.n_steps * train_cfg.n_envs) == 0
    assert train_cfg.eval_seed == train_cfg.seed + 1_000_000
    assert train_cfg.best_metric == "mean_makespan"


@pytest.mark.parametrize("device", ["auto", "cpu", "mps", "cuda", "cuda:0"])
def test_device_strings_are_accepted(device):
    TrainConfig(device=device).validate()
    EvalConfig(device=device).validate()


def test_full_scale_train_config_geometry_and_batching():
    cfg = get_full_scale_train_config()
    cfg.validate()
    assert cfg.env.n_machines == 25
    assert cfg.env.n_jobs == 15
    assert cfg.env.avg_operations_per_job == 8
    assert cfg.model.hidden_dim == 128
    assert cfg.model.num_layers == 3
    assert cfg.model.num_heads == 4
    assert cfg.n_envs == 64
    assert cfg.n_eval_episodes == 20
    assert cfg.ppo.n_steps == 120
    assert cfg.ppo.batch_size == 512
    assert cfg.ppo.n_epochs == 3
    assert cfg.ppo.learning_rate == 3e-4
    assert cfg.ppo.gae_lambda == pytest.approx(0.97)
    assert cfg.ppo.total_timesteps == 1_228_800
    assert cfg.ppo.vf_clip_range is None
    assert cfg.ppo.ent_coef == pytest.approx(0.015)
    assert cfg.ppo.ent_coef_end == pytest.approx(0.002)
    assert cfg.ppo.vf_coef == pytest.approx(0.5)
    assert cfg.ppo.target_kl == pytest.approx(0.015)
    assert cfg.ppo.slim_coef == pytest.approx(0.15)
    assert cfg.ppo.max_grad_norm == 1.0
    assert cfg.lr_schedule == "cosine"
    assert cfg.lr_end_fraction == pytest.approx(0.1)
    assert cfg.ppo.n_steps >= cfg.env.n_operations
    assert cfg.ppo.n_steps % cfg.env.n_operations == 0
    assert cfg.ppo.total_timesteps % (cfg.ppo.n_steps * cfg.n_envs) == 0
    assert cfg.eval_seed == cfg.seed + 1_000_000
    assert (cfg.ppo.n_steps * cfg.n_envs) % cfg.ppo.batch_size == 0
    eval_cfg = get_full_scale_eval_config()
    eval_cfg.validate()
    assert eval_cfg.env.n_machines == 25
    assert eval_cfg.model.hidden_dim == cfg.model.hidden_dim
    assert eval_cfg.seed == cfg.eval_seed
    assert eval_cfg.n_episodes == 20
    assert Path(eval_cfg.model_path) == Path(cfg.checkpoint_dir) / cfg.best_model_name


def test_train_config_rejects_partial_minibatch():
    with pytest.raises(ValueError, match="n_steps\\*n_envs"):
        TrainConfig(n_envs=3, ppo=PPOConfig(n_steps=5, batch_size=4))


def test_train_cli_seed_keeps_held_out_eval_offset():
    args = Namespace(
        seed=123,
        n_envs=None,
        total_timesteps=None,
        device=None,
        resume=False,
        no_resume=False,
        n_machines=None,
        n_jobs=None,
        avg_operations_per_job=None,
    )
    cfg = apply_args(get_full_scale_train_config(), args)
    assert cfg.seed == 123
    assert cfg.eval_seed == 1_000_123


def test_train_cli_revalidates_after_mutation():
    args = Namespace(
        seed=None,
        n_envs=None,
        total_timesteps=None,
        device=None,
        resume=False,
        no_resume=False,
        n_machines=0,
        n_jobs=None,
        avg_operations_per_job=None,
    )
    with pytest.raises(ValueError, match="n_machines"):
        apply_args(get_debug_train_config(), args)


def test_eval_cli_revalidates_after_mutation():
    args = Namespace(
        n_episodes=0,
        seed=None,
        n_machines=None,
        n_jobs=None,
        avg_operations_per_job=None,
    )
    with pytest.raises(ValueError, match="n_episodes"):
        apply_shared_eval_args(get_default_eval_config(), args)


def test_direct_env_constructor_reuses_config_validation():
    from envs.batched_fjsp_env import BatchedFJSPEnv

    with pytest.raises(ValueError, match="n_jobs"):
        BatchedFJSPEnv(EnvConfig(n_machines=2, n_jobs=0))


def test_env_config_allows_min_eligible_above_n_machines():
    cfg = EnvConfig(n_machines=1, min_eligible_machines=2)
    assert cfg.min_eligible_machines == 2
    assert cfg.n_machines == 1


def test_presets_emit_no_validation_warnings():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        get_debug_train_config()
        get_full_scale_train_config()
    assert [w for w in caught if issubclass(w.category, UserWarning)] == []


def test_train_config_warns_on_short_horizon():
    with pytest.warns(UserWarning, match="shorter than episode horizon"):
        TrainConfig(
            n_envs=2,
            env=EnvConfig(5, 3, 4),
            ppo=PPOConfig(n_steps=8, batch_size=8),
        )


def test_train_config_warns_on_non_multiple_horizon():
    with pytest.warns(UserWarning, match="not a multiple of episode horizon"):
        TrainConfig(
            n_envs=2,
            env=EnvConfig(5, 3, 4),
            ppo=PPOConfig(n_steps=16, batch_size=16),
        )


def test_train_config_warns_on_timesteps_below_rollout():
    with pytest.warns(UserWarning, match="smaller than one rollout"):
        TrainConfig(
            n_envs=2,
            env=EnvConfig(5, 3, 4),
            ppo=PPOConfig(n_steps=12, batch_size=12, total_timesteps=12),
        )
