"""Safe atomic safetensors + JSON metadata checkpoint helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from config import EvalConfig, ModelConfig
from models.actor_critic import FJSPActorCritic
from utils import get_logger

logger = get_logger(__name__)

PathLike = Union[str, Path]

CHECKPOINT_META_SUFFIX = ".meta.json"
BEST_SCORE_NAME = "best_score.json"


def file_sha256(path: PathLike) -> str:
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def meta_path_for(checkpoint_path: PathLike) -> Path:
    """Sidecar metadata path for a checkpoint file."""
    path = Path(checkpoint_path)
    return path.with_name(path.name + CHECKPOINT_META_SUFFIX)


def optim_path_for(checkpoint_path: PathLike) -> Path:
    """Optional optimizer state path next to a checkpoint file."""
    path = Path(checkpoint_path)
    return path.with_name(path.stem + ".optim.pt")


def best_score_path(checkpoint_dir: PathLike) -> Path:
    """Path to persisted best evaluation score."""
    return Path(checkpoint_dir) / BEST_SCORE_NAME


def atomic_replace(src: PathLike, dst: PathLike) -> None:
    """Atomically replace ``dst`` with ``src`` (same-directory rename)."""
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src_path, dst_path)


def atomic_write_bytes(path: PathLike, data: bytes) -> None:
    """Write bytes via a temp file in the destination directory, then replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: PathLike, payload: Mapping[str, Any]) -> None:
    """Atomically write a JSON document."""
    data = json.dumps(dict(payload), indent=2, sort_keys=True).encode("utf-8")
    atomic_write_bytes(path, data)


def write_checkpoint_metadata(
    checkpoint_path: PathLike,
    *,
    config: Mapping[str, Any],
    model_config: Optional[Mapping[str, Any]] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write sidecar metadata next to a checkpoint file."""
    path = Path(checkpoint_path)
    meta: Dict[str, Any] = {
        "format": "safetensors_v1",
        "checkpoint": path.name,
        "config": dict(config),
    }
    if model_config is not None:
        meta["model_config"] = dict(model_config)
    elif isinstance(config.get("model"), Mapping):
        meta["model_config"] = dict(config["model"])
    if extra:
        meta.update(dict(extra))
    if path.is_file():
        meta["sha256"] = file_sha256(path)
    out = meta_path_for(path)
    atomic_write_json(out, meta)
    return out


def read_checkpoint_metadata(checkpoint_path: PathLike) -> Dict[str, Any]:
    """Load sidecar metadata for a checkpoint."""
    path = meta_path_for(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint metadata: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_best_score(checkpoint_dir: PathLike) -> Optional[float]:
    """Return the persisted best score, or None if absent."""
    payload = load_best_score_record(checkpoint_dir)
    if payload is None or "best_score" not in payload:
        return None
    return float(payload["best_score"])


def load_best_score_record(checkpoint_dir: PathLike) -> Optional[Dict[str, Any]]:
    """Return the full best-score JSON payload, or None if absent."""
    path = best_score_path(checkpoint_dir)
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return dict(json.load(handle))


def save_best_score(
    checkpoint_dir: PathLike,
    best_score: float,
    *,
    metric: str = "mean_makespan",
) -> Path:
    """Persist the best evaluation score atomically."""
    path = best_score_path(checkpoint_dir)
    payload: Dict[str, Any] = {
        "best_metric": str(metric),
        "best_score": float(best_score),
    }
    atomic_write_json(path, payload)
    return path


def atomic_save_safetensors(model: torch.nn.Module, path: PathLike) -> None:
    """Atomically save ``model.state_dict()`` in safetensors format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.safetensors", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        safetensors_save_file(state_dict, str(tmp))
        atomic_replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_save_optimizer(optimizer: torch.optim.Optimizer, path: PathLike) -> None:
    """Atomically save optimizer state using ``torch.save``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.pt", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        torch.save(optimizer.state_dict(), str(tmp))
        atomic_replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def save_checkpoint(
    model: FJSPActorCritic,
    path: PathLike,
    *,
    config: Optional[Mapping[str, Any]] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> None:
    """Atomically save safetensors weights, optional optimizer state, and JSON metadata."""
    path = Path(path)
    atomic_save_safetensors(model, path)
    if optimizer is not None:
        atomic_save_optimizer(optimizer, optim_path_for(path))
    model_cfg = asdict(model.cfg) if hasattr(model, "cfg") else None
    if config is not None or model_cfg is not None:
        write_checkpoint_metadata(
            path,
            config=config or {},
            model_config=model_cfg,
            extra=extra,
        )


def _load_model_config(raw: Mapping[str, Any]) -> ModelConfig:
    """Construct ``ModelConfig`` ignoring removed legacy metadata keys."""
    valid_keys = {f.name for f in fields(ModelConfig)}
    return ModelConfig(**{k: v for k, v in raw.items() if k in valid_keys})


def load_policy_checkpoint(
    path: PathLike,
    device: Union[str, torch.device] = "cpu",
    *,
    fallback_model_config: Optional[ModelConfig] = None,
) -> Tuple[FJSPActorCritic, Dict[str, Any]]:
    """Safely load a ``FJSPActorCritic`` checkpoint from safetensors + JSON metadata."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    meta: Dict[str, Any] = {}
    meta_file = meta_path_for(ckpt_path)
    if meta_file.is_file():
        meta = read_checkpoint_metadata(ckpt_path)

    if "model_config" in meta:
        model_cfg = _load_model_config(meta["model_config"])
    elif isinstance(meta.get("config"), Mapping) and isinstance(meta["config"].get("model"), Mapping):
        model_cfg = _load_model_config(meta["config"]["model"])
    elif fallback_model_config is not None:
        model_cfg = fallback_model_config
    else:
        model_cfg = ModelConfig()

    dev = torch.device(device)
    policy = FJSPActorCritic(model_cfg).to(dev)
    state_dict = safetensors_load_file(str(ckpt_path), device=str(dev))
    policy.load_state_dict(state_dict, strict=True)
    policy.eval()
    return policy, meta


def resolve_model_path(cfg: EvalConfig, *, explicit: bool = False) -> Path:
    """Resolve checkpoint path; configured ``best_model.safetensors`` may fall back to ``latest_model.safetensors``."""
    path = Path(cfg.model_path)
    if path.is_file():
        return path
    if explicit:
        raise FileNotFoundError(f"No checkpoint found at explicit path {path}.")

    latest = path.with_name("latest_model.safetensors")
    if path.name == "best_model.safetensors" and latest.is_file():
        logger.warning("Model %s not found; falling back to sibling %s", path, latest)
        return latest

    raise FileNotFoundError(
        f"No checkpoint found at {path}. Train a model first with train.py."
    )


__all__ = [
    "BEST_SCORE_NAME",
    "CHECKPOINT_META_SUFFIX",
    "atomic_replace",
    "atomic_save_optimizer",
    "atomic_save_safetensors",
    "atomic_write_bytes",
    "atomic_write_json",
    "best_score_path",
    "file_sha256",
    "load_best_score",
    "load_best_score_record",
    "load_policy_checkpoint",
    "meta_path_for",
    "optim_path_for",
    "read_checkpoint_metadata",
    "resolve_model_path",
    "save_best_score",
    "save_checkpoint",
    "write_checkpoint_metadata",
]
