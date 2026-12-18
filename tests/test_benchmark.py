"""Throughput benchmark CLI and metrics tests."""

from __future__ import annotations

import json

import benchmark
from config import get_debug_train_config
from train import apply_args, parse_args
from training.benchmark import measure_training_baseline, process_rss_bytes


def test_parse_args_full_scale_flag():
    args = parse_args(["--full-scale"])
    assert args.full_scale is True
    assert parse_args([]).full_scale is False


def test_parse_args_debug_flag():
    args = parse_args(["--debug"])
    assert args.debug is True
    assert parse_args([]).debug is False


def test_parse_args_deterministic_flag():
    assert parse_args(["--deterministic"]).deterministic is True
    assert parse_args([]).deterministic is False
    cfg = apply_args(get_debug_train_config(), parse_args(["--deterministic"]))
    assert cfg.deterministic_torch is True
    assert get_debug_train_config().deterministic_torch is False


def test_process_rss_bytes_is_positive():
    assert process_rss_bytes() > 0


def test_measure_training_baseline_returns_finite_metrics():
    cfg = get_debug_train_config()
    cfg.n_envs = 2
    cfg.device = "cpu"
    cfg.ppo.n_steps = 4
    cfg.ppo.batch_size = 4
    metrics = measure_training_baseline(cfg, n_env_steps=4, warmup_steps=2)
    assert metrics.fps > 0.0
    assert metrics.env_only_fps > 0.0
    assert metrics.rollout_fps > 0.0
    assert metrics.train_fps > 0.0
    assert metrics.train_total_fps == metrics.train_fps
    assert metrics.env_only_fps >= metrics.rollout_fps >= metrics.train_total_fps
    assert metrics.update_ms > 0.0
    assert metrics.ppo_update_ms == metrics.update_ms
    assert metrics.warmup_steps == 2
    assert metrics.warmup_elapsed_s > 0.0
    assert metrics.infer_k1_ms_ep > 0.0
    assert metrics.infer_k16_ms_ep > 0.0
    assert metrics.rss_mb > 0.0
    assert metrics.n_env_steps == 4
    assert metrics.n_envs == 2
    assert metrics.cuda_alloc_mb >= 0.0
    assert metrics.n_machines == cfg.env.n_machines


def test_benchmark_cli_json_export(tmp_path):
    """Gate 4: benchmark.py CLI writes valid multi-phase JSON report."""
    out_file = tmp_path / "bench.json"
    rc = benchmark.main(
        [
            "--n-env-steps",
            "4",
            "--warmup-steps",
            "1",
            "--n-envs",
            "2",
            "--device",
            "cpu",
            "--json-out",
            str(out_file),
        ]
    )
    assert rc == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["env_only_fps"] >= payload["rollout_fps"] >= payload["train_total_fps"] > 0.0
    assert payload["warmup_steps"] == 1
    assert "gpu_backend" in payload
    assert "amp_dtype" in payload
