"""Central configuration for FJSP PPO training and evaluation.

All hyperparameters live here. Other modules must import from this file
instead of hard-coding constants.
"""

from __future__ import annotations

import os
import re
import tempfile
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple


def _ensure_writable_torch_cache() -> None:
    """Redirect unwritable TORCHINDUCTOR_CACHE_DIR to temp dir if needed."""
    cache_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if cache_dir:
        try:
            os.makedirs(cache_dir, exist_ok=True)
        except OSError:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(
                tempfile.gettempdir(), "torchinductor"
            )


_ensure_writable_torch_cache()

_UINT32_MAX = 2**32 - 1

_DEVICE_RE = re.compile(r"^(?:auto|cpu|mps|cuda(?::(\d+))?)$")


def _require_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _require_non_negative_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _require_probability(name: str, value: float) -> None:
    try:
        value_f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a probability in [0, 1], got {value!r}") from exc
    if not 0.0 <= value_f <= 1.0:
        raise ValueError(f"{name} must be a probability in [0, 1], got {value!r}")


def _require_positive_float(name: str, value: float) -> None:
    try:
        value_f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive float, got {value!r}") from exc
    if value_f <= 0.0:
        raise ValueError(f"{name} must be a positive float, got {value!r}")


def _require_non_negative_float(name: str, value: float) -> None:
    try:
        value_f = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be >= 0, got {value!r}") from exc
    if value_f < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


def _require_uint32(name: str, value: int) -> None:
    _require_non_negative_int(name, value)
    if int(value) > _UINT32_MAX:
        raise ValueError(f"{name} must be <= 2**32-1, got {value!r}")


def validate_device(device: str) -> None:
    """Accept only ``auto``, ``cpu``, ``mps``, ``cuda``, or ``cuda:N`` with N >= 0."""
    if not isinstance(device, str):
        raise ValueError(f"device must be a string, got {device!r}")
    match = _DEVICE_RE.fullmatch(device)
    if match is None:
        raise ValueError(
            f"device must be 'auto', 'cpu', 'mps', 'cuda', or 'cuda:N' (N>=0), "
            f"got {device!r}"
        )
    if match.group(1) is not None and int(match.group(1)) < 0:
        raise ValueError(f"device CUDA index must be >= 0, got {device!r}")


@dataclass
class EnvConfig:
    """FJSP environment instance parameters."""

    n_machines: int = 5
    n_jobs: int = 3
    avg_operations_per_job: int = 4
    max_operation_duration: int = 20
    connection_drop_prob: float = 0.6
    compatible_efficiency_std: float = 0.2
    time_step: float = 1.0
    min_eligible_machines: int = 2
    cross_job_dep_prob: float = 0.6
    shared_dep_prob: float = 0.4

    def __post_init__(self) -> None:
        self.validate()

    @property
    def n_operations(self) -> int:
        """Expected operation count used for action-space sizing."""
        return int(self.n_jobs * self.avg_operations_per_job)

    @property
    def n_actions(self) -> int:
        """Live flattened action count (Gym ``action_space`` is dummy Discrete(2))."""
        return self.n_machines * self.n_operations

    def validate(self) -> None:
        """Raise ``ValueError`` when environment parameters are inconsistent."""
        _require_positive_int("n_machines", self.n_machines)
        _require_positive_int("n_jobs", self.n_jobs)
        _require_positive_int("avg_operations_per_job", self.avg_operations_per_job)
        _require_positive_int("max_operation_duration", self.max_operation_duration)
        _require_positive_int("min_eligible_machines", self.min_eligible_machines)
        _require_probability("connection_drop_prob", self.connection_drop_prob)
        _require_probability("cross_job_dep_prob", self.cross_job_dep_prob)
        _require_probability("shared_dep_prob", self.shared_dep_prob)
        _require_positive_float("time_step", self.time_step)
        _require_non_negative_float("compatible_efficiency_std", self.compatible_efficiency_std)


@dataclass
class ModelConfig:
    """Graph transformer encoder and actor-critic hyperparameters."""

    hidden_dim: int = 128
    num_layers: int = 4
    num_heads: int = 4
    operation_in_dim: int = 15
    machine_in_dim: int = 8
    pair_in_dim: int = 8
    global_in_dim: int = 4
    ffn_mult: int = 2
    critic_hidden_dim: int = 256
    compile_model: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ``ValueError`` when model dimensions are invalid."""
        for name in (
            "hidden_dim",
            "num_layers",
            "num_heads",
            "operation_in_dim",
            "machine_in_dim",
            "pair_in_dim",
            "global_in_dim",
            "ffn_mult",
            "critic_hidden_dim",
        ):
            _require_positive_int(name, getattr(self, name))
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )


@dataclass
class PPOConfig:
    """Native PyTorch PPO hyperparameters."""

    learning_rate: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.97
    clip_range: float = 0.2
    vf_clip_range: Optional[float] = None
    n_steps: int = 120
    batch_size: int = 240
    n_epochs: int = 3
    ent_coef: float = 0.015
    ent_coef_end: float = 0.002
    ent_schedule: Literal["constant", "cosine"] = "cosine"
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0
    total_timesteps: int = 1_000_000
    target_kl: Optional[float] = 0.015
    use_popart: bool = True
    slim_coef: float = 0.15
    slim_start_frac: float = 0.80
    terminal_weight: float = 0.30

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ``ValueError`` when PPO batch/update values are invalid."""
        _require_positive_int("n_steps", self.n_steps)
        _require_positive_int("batch_size", self.batch_size)
        _require_positive_int("n_epochs", self.n_epochs)
        _require_positive_int("total_timesteps", self.total_timesteps)
        _require_positive_float("learning_rate", self.learning_rate)
        _require_positive_float("max_grad_norm", self.max_grad_norm)
        for name in ("gamma", "gae_lambda", "clip_range"):
            _require_probability(name, getattr(self, name))
        _require_positive_float("clip_range", self.clip_range)
        if self.vf_clip_range is not None:
            _require_positive_float("vf_clip_range", float(self.vf_clip_range))
        try:
            ent = float(self.ent_coef)
            ent_end = float(self.ent_coef_end)
            vf = float(self.vf_coef)
            slim = float(self.slim_coef)
        except (TypeError, ValueError) as exc:
            raise ValueError("ent_coef, ent_coef_end, vf_coef, and slim_coef must be finite floats") from exc
        if ent < 0.0 or ent_end < 0.0 or vf < 0.0 or slim < 0.0:
            raise ValueError("ent_coef, ent_coef_end, vf_coef, and slim_coef must be >= 0")
        if self.ent_schedule not in ("constant", "cosine"):
            raise ValueError(f"ent_schedule is invalid: {self.ent_schedule!r}")
        if self.target_kl is not None:
            _require_positive_float("target_kl", float(self.target_kl))
        _require_probability("slim_start_frac", self.slim_start_frac)
        _require_non_negative_float("terminal_weight", self.terminal_weight)


def _coerce(value: Any, cls: type):
    return value if isinstance(value, cls) else cls(**value)


def _eval_from_train(cfg: TrainConfig) -> EvalConfig:
    return EvalConfig(env=replace(cfg.env), model=replace(cfg.model))


# Held-out eval seeds sit far from training worker seeds (seed + rank*1000).
EVAL_SEED_OFFSET = 1_000_000


@dataclass
class TrainConfig:
    """Top-level training configuration."""

    seed: int = 42
    n_envs: int = 8
    group_size: int = 8
    deterministic_torch: bool = False
    device: str = "auto"
    tensorboard_log: str = "./logs"
    checkpoint_dir: str = "./checkpoints"
    latest_model_name: str = "latest_model.safetensors"
    best_model_name: str = "best_model.safetensors"
    checkpoint_freq_updates: int = 10
    eval_freq_updates: int = 10
    n_eval_episodes: int = 5
    # Held-out eval seed base; episode i uses eval_seed + i.
    eval_seed: Optional[int] = None
    best_metric: Literal["mean_reward", "mean_makespan", "stratified_cmax"] = "mean_makespan"
    multi_scale_eval: bool = False
    multi_scale_eval_episodes: int = 8
    lr_schedule: Literal["constant", "linear", "cosine"] = "cosine"
    lr_end_fraction: float = 0.1
    lr_warmup_fraction: float = 0.05
    resume: bool = False
    env: EnvConfig = field(default_factory=EnvConfig)
    multi_scale_buckets: Tuple[EnvConfig, ...] = ()
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    def __post_init__(self) -> None:
        self.env = _coerce(self.env, EnvConfig)
        self.model = _coerce(self.model, ModelConfig)
        self.ppo = _coerce(self.ppo, PPOConfig)
        if self.multi_scale_buckets:
            self.multi_scale_buckets = tuple(_coerce(b, EnvConfig) for b in self.multi_scale_buckets)
        else:
            self.multi_scale_buckets = ()
        if self.eval_seed is None:
            self.eval_seed = int(self.seed) + EVAL_SEED_OFFSET
        self.validate()

    @property
    def effective_group_size(self) -> int:
        """Group size applied when ``n_envs`` is divisible by ``group_size``."""
        g = int(self.group_size)
        return g if g > 1 and (int(self.n_envs) % g == 0) else 1

    def latest_model_path(self) -> Path:
        """Path to the latest training checkpoint."""
        return Path(self.checkpoint_dir) / self.latest_model_name

    def best_model_path(self) -> Path:
        """Path to the best evaluation checkpoint."""
        return Path(self.checkpoint_dir) / self.best_model_name

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    def validate(self) -> None:
        """Raise ``ValueError`` when train/eval counts or PPO batching are invalid."""
        _require_uint32("seed", self.seed)
        _require_positive_int("n_envs", self.n_envs)
        _require_positive_int("group_size", self.group_size)
        _require_positive_int("checkpoint_freq_updates", self.checkpoint_freq_updates)
        _require_positive_int("eval_freq_updates", self.eval_freq_updates)
        _require_positive_int("n_eval_episodes", self.n_eval_episodes)
        _require_positive_int("multi_scale_eval_episodes", self.multi_scale_eval_episodes)
        _require_uint32("eval_seed", int(self.eval_seed))
        max_worker_seed = int(self.seed) + (int(self.n_envs) - 1) * 1000
        if max_worker_seed > _UINT32_MAX:
            raise ValueError(
                f"worker seeds exceed 2**32-1 (seed={self.seed}, n_envs={self.n_envs})"
            )
        if self.best_metric not in ("mean_reward", "mean_makespan", "stratified_cmax"):
            raise ValueError(f"best_metric is invalid: {self.best_metric!r}")
        validate_device(self.device)
        if self.lr_schedule not in ("constant", "linear", "cosine"):
            raise ValueError(f"lr_schedule is invalid: {self.lr_schedule!r}")
        _require_probability("lr_end_fraction", self.lr_end_fraction)
        _require_probability("lr_warmup_fraction", self.lr_warmup_fraction)
        self.env.validate()
        for bucket in self.multi_scale_buckets:
            bucket.validate()
        self.model.validate()
        self.ppo.validate()
        rollout_size = int(self.ppo.n_steps) * int(self.n_envs)
        if rollout_size % int(self.ppo.batch_size) != 0:
            raise ValueError(
                f"n_steps*n_envs ({rollout_size}) must be divisible by "
                f"batch_size ({self.ppo.batch_size})"
            )
        horizon = int(self.env.n_operations)
        if int(self.ppo.n_steps) < horizon:
            warnings.warn(
                f"ppo.n_steps ({self.ppo.n_steps}) is shorter than episode horizon "
                f"J*avg_ops ({horizon}); rollouts will truncate every episode.",
                UserWarning,
                stacklevel=2,
            )
        elif int(self.ppo.n_steps) % horizon != 0:
            warnings.warn(
                f"ppo.n_steps ({self.ppo.n_steps}) is not a multiple of episode horizon "
                f"J*avg_ops ({horizon}); synchronized envs will experience phase-locked "
                "mid-episode truncation.",
                UserWarning,
                stacklevel=2,
            )
        if int(self.ppo.total_timesteps) < rollout_size:
            warnings.warn(
                f"ppo.total_timesteps ({self.ppo.total_timesteps}) is smaller than one "
                f"rollout n_steps*n_envs ({rollout_size}).",
                UserWarning,
                stacklevel=2,
            )


@dataclass
class EvalConfig:
    """Evaluation configuration."""

    seed: int = 42
    n_episodes: int = 20
    deterministic: bool = True
    num_samples: int = 1
    sample_temperature: float = 0.7
    model_path: str = "./checkpoints/best_model.safetensors"
    device: str = "auto"
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self) -> None:
        self.env = _coerce(self.env, EnvConfig)
        self.model = _coerce(self.model, ModelConfig)
        self.validate()

    def validate(self) -> None:
        """Raise ``ValueError`` when evaluation parameters are invalid."""
        _require_uint32("seed", self.seed)
        _require_positive_int("n_episodes", self.n_episodes)
        _require_positive_int("num_samples", self.num_samples)
        _require_positive_float("sample_temperature", self.sample_temperature)
        validate_device(self.device)
        if not isinstance(self.model_path, str) or not self.model_path:
            raise ValueError(f"model_path must be a non-empty string, got {self.model_path!r}")
        self.env.validate()
        self.model.validate()


# Demo / smoke-test instance (EnvConfig field defaults): 5×3×4.
DEBUG_SCALE_ENV = EnvConfig()

# Full-scale instance for serious runs.
FULL_SCALE_ENV = EnvConfig(
    n_machines=25,
    n_jobs=15,
    avg_operations_per_job=8,
)


DEFAULT_MULTI_SCALE_BUCKETS: Tuple[EnvConfig, ...] = (
    EnvConfig(n_machines=6, n_jobs=6, avg_operations_per_job=4),
    EnvConfig(n_machines=12, n_jobs=24, avg_operations_per_job=6),
    EnvConfig(
        n_machines=15,
        n_jobs=16,
        avg_operations_per_job=8,
        min_eligible_machines=1,
        connection_drop_prob=0.90,
    ),
    EnvConfig(
        n_machines=25,
        n_jobs=15,
        avg_operations_per_job=8,
        cross_job_dep_prob=0.6,
        shared_dep_prob=0.4,
    ),
    EnvConfig(
        n_machines=8,
        n_jobs=24,
        avg_operations_per_job=7,
        max_operation_duration=99,
        cross_job_dep_prob=0.0,
        shared_dep_prob=0.0,
    ),
)


def get_debug_train_config() -> TrainConfig:
    """Small demo config: tiny FJSP instance + fast native PPO run."""
    return TrainConfig(
        n_envs=32,
        group_size=8,
        checkpoint_freq_updates=8,
        eval_freq_updates=8,
        n_eval_episodes=20,
        lr_schedule="cosine",
        lr_end_fraction=0.1,
        lr_warmup_fraction=0.05,
        env=replace(DEBUG_SCALE_ENV),
        model=ModelConfig(
            hidden_dim=64,
            num_layers=3,
            num_heads=4,
            critic_hidden_dim=128,
        ),
        ppo=PPOConfig(
            learning_rate=3e-4,
            gamma=1.0,
            gae_lambda=0.97,
            clip_range=0.2,
            vf_clip_range=None,
            n_steps=96,
            batch_size=256,
            n_epochs=3,
            ent_coef=0.015,
            ent_coef_end=0.002,
            ent_schedule="cosine",
            vf_coef=0.5,
            max_grad_norm=1.0,
            target_kl=0.015,
            total_timesteps=245_760,
            use_popart=True,
            slim_coef=0.15,
        ),
    )


def get_full_scale_train_config() -> TrainConfig:
    """Serious-run config: 25×15×8, 1,228,800 steps, eval every 8 updates.

    Shares ``./checkpoints`` and ``./logs`` with demo runs — the policy is
    size-agnostic, so artifact dirs are not split by instance size.
    """
    return TrainConfig(
        n_envs=64,
        group_size=8,
        n_eval_episodes=20,
        checkpoint_freq_updates=8,
        eval_freq_updates=8,
        lr_schedule="cosine",
        lr_end_fraction=0.1,
        lr_warmup_fraction=0.05,
        env=replace(FULL_SCALE_ENV),
        model=ModelConfig(
            hidden_dim=128,
            num_layers=3,
            num_heads=4,
            critic_hidden_dim=256,
        ),
        ppo=PPOConfig(
            learning_rate=3e-4,
            gamma=1.0,
            gae_lambda=0.97,
            clip_range=0.2,
            vf_clip_range=None,
            n_steps=120,
            batch_size=512,
            n_epochs=3,
            ent_coef=0.015,
            ent_coef_end=0.002,
            ent_schedule="cosine",
            vf_coef=0.5,
            max_grad_norm=1.0,
            target_kl=0.015,
            total_timesteps=1_228_800,
            use_popart=True,
            slim_coef=0.15,
        ),
    )


def get_multi_scale_train_config() -> TrainConfig:
    """Size- and regime-agnostic multi-bucket training configuration."""
    cfg = get_full_scale_train_config()
    cfg.multi_scale_buckets = tuple(replace(b) for b in DEFAULT_MULTI_SCALE_BUCKETS)
    cfg.best_metric = "stratified_cmax"
    cfg.multi_scale_eval = True
    cfg.multi_scale_eval_episodes = 8
    cfg.checkpoint_freq_updates = 10
    cfg.eval_freq_updates = 10
    cfg.lr_schedule = "cosine"
    cfg.lr_warmup_fraction = 0.05
    cfg.lr_end_fraction = 0.05
    cfg.ppo = PPOConfig(
        learning_rate=4e-4,
        gamma=1.0,
        gae_lambda=0.97,
        clip_range=0.2,
        vf_clip_range=None,
        n_steps=120,
        batch_size=256,
        n_epochs=4,
        ent_coef=0.008,
        ent_coef_end=0.0005,
        ent_schedule="cosine",
        vf_coef=0.5,
        max_grad_norm=1.0,
        target_kl=0.02,
        total_timesteps=1_218_560,
        use_popart=True,
        slim_coef=0.20,
        slim_start_frac=0.60,
        terminal_weight=0.40,
    )
    cfg.validate()
    return cfg


def get_default_eval_config() -> EvalConfig:
    """Return the default evaluation configuration (demo-scale 5×3×4)."""
    return _eval_from_train(get_debug_train_config())


def get_full_scale_eval_config() -> EvalConfig:
    """Evaluation config matching ``get_full_scale_train_config()``."""
    train = get_full_scale_train_config()
    return EvalConfig(
        seed=int(train.eval_seed),
        n_episodes=20,
        model_path=f"{train.checkpoint_dir}/{train.best_model_name}",
        env=replace(train.env),
        model=replace(train.model),
    )
