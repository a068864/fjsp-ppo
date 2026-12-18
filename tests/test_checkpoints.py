"""Tests for atomic safetensors + JSON metadata checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from config import get_debug_train_config
from models.actor_critic import FJSPActorCritic
from training.checkpoints import (
    atomic_write_bytes,
    file_sha256,
    load_best_score,
    load_best_score_record,
    load_policy_checkpoint,
    meta_path_for,
    save_best_score,
    save_checkpoint,
    write_checkpoint_metadata,
)


def test_atomic_write_replaces_existing(tmp_path: Path):
    target = tmp_path / "latest_model.safetensors"
    atomic_write_bytes(target, b"v1")
    assert target.read_bytes() == b"v1"
    atomic_write_bytes(target, b"v2-longer")
    assert target.read_bytes() == b"v2-longer"


def test_interrupted_temp_does_not_clobber(tmp_path: Path, monkeypatch):
    target = tmp_path / "latest_model.safetensors"
    atomic_write_bytes(target, b"good")

    def _boom(*_args, **_kwargs):
        raise OSError("simulated interrupt")

    monkeypatch.setattr("training.checkpoints.atomic_replace", _boom)
    with pytest.raises(OSError, match="simulated interrupt"):
        atomic_write_bytes(target, b"bad")
    assert target.read_bytes() == b"good"
    assert list(tmp_path.glob(".latest_model.safetensors.*.tmp")) == []


def test_best_score_roundtrip(tmp_path: Path):
    assert load_best_score(tmp_path) is None
    save_best_score(tmp_path, -1.5)
    assert load_best_score(tmp_path) == pytest.approx(-1.5)


def test_best_score_persists_metric_name(tmp_path: Path):
    save_best_score(tmp_path, 42.5, metric="mean_makespan")
    record = load_best_score_record(tmp_path)
    assert record is not None
    assert record["best_metric"] == "mean_makespan"
    assert record["best_score"] == pytest.approx(42.5)
    assert load_best_score(tmp_path) == pytest.approx(42.5)


def test_checkpoint_metadata_writes_config_and_sha256(tmp_path: Path):
    ckpt = tmp_path / "latest_model.safetensors"
    ckpt.write_bytes(b"weights")
    cfg = {"env": {"n_machines": 5}, "seed": 1}
    write_checkpoint_metadata(ckpt, config=cfg)
    meta = json.loads(meta_path_for(ckpt).read_text(encoding="utf-8"))
    assert meta["config"] == cfg
    assert meta["format"] == "safetensors_v1"
    assert meta["sha256"] == file_sha256(ckpt)


def test_sha256_is_bound_to_bytes_at_save(tmp_path: Path):
    ckpt = tmp_path / "latest_model.safetensors"
    ckpt.write_bytes(b"weights-a")
    cfg = {"env": {"n_machines": 5}}
    write_checkpoint_metadata(ckpt, config=cfg)
    meta = json.loads(meta_path_for(ckpt).read_text(encoding="utf-8"))
    assert meta["sha256"] == file_sha256(ckpt)
    ckpt.write_bytes(b"weights-b")
    assert meta["sha256"] != file_sha256(ckpt)


def test_safetensors_save_and_load_roundtrip(tmp_path: Path):
    cfg = get_debug_train_config()
    policy = FJSPActorCritic(cfg.model)
    optim = torch.optim.Adam(policy.parameters(), lr=1e-3)
    ckpt = tmp_path / "best_model.safetensors"

    save_checkpoint(
        policy,
        ckpt,
        config=cfg.to_dict(),
        optimizer=optim,
        extra={"num_timesteps": 1024, "update_idx": 2},
    )
    loaded, meta = load_policy_checkpoint(ckpt, device="cpu")
    assert meta["num_timesteps"] == 1024
    assert meta["update_idx"] == 2
    for k, v in policy.state_dict().items():
        assert torch.allclose(v, loaded.state_dict()[k])


def test_load_policy_checkpoint_ignores_legacy_model_config_keys(tmp_path: Path):
    cfg = get_debug_train_config()
    policy = FJSPActorCritic(cfg.model)
    ckpt = tmp_path / "legacy_meta.safetensors"
    save_checkpoint(policy, ckpt, config=cfg.to_dict())

    meta_file = meta_path_for(ckpt)
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["model_config"]["dropout"] = 0.0
    meta["model_config"]["predictor_type"] = "bilinear"
    meta_file.write_text(json.dumps(meta), encoding="utf-8")

    loaded, _ = load_policy_checkpoint(ckpt, device="cpu")
    for k, v in policy.state_dict().items():
        assert torch.allclose(v, loaded.state_dict()[k])
