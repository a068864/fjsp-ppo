"""Tests for visualize_env.py offline HTML environment & schedule visualization."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

import visualize_env


def _extract_payload(html_text: str) -> dict:
    match = re.search(
        r'<script type="application/json" id="fjsp-data">(.*?)</script>',
        html_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Missing embedded #fjsp-data JSON block"
    return json.loads(match.group(1))


def test_visualize_structure_only_custom_instance(tmp_path: Path) -> None:
    out_html = tmp_path / "viz_struct.html"
    args = visualize_env.parse_args(
        [
            "--n-machines",
            "4",
            "--n-jobs",
            "3",
            "--avg-ops",
            "3",
            "--seed",
            "123",
            "--skip-ppo",
            "--rules",
            "none",
            "--out",
            str(out_html),
        ]
    )
    written = visualize_env.generate_visualization(args)
    assert written == out_html
    text = out_html.read_text(encoding="utf-8")
    assert '<meta name="color-scheme" content="light dark">' in text
    assert 'role="tablist"' in text

    payload = _extract_payload(text)
    assert payload["meta"]["stratum"] == "custom"
    assert payload["meta"]["seed"] == 123
    assert payload["meta"]["n_machines"] == 4
    assert payload["meta"]["n_jobs"] == 3
    assert payload["meta"]["n_operations"] == 9
    assert len(payload["operations"]) == 9
    assert len(payload["jobs"]) == 3
    assert len(payload["edges"]) > 0
    assert payload["schedules"] == []


def test_visualize_stratum_with_heuristics_and_milp(tmp_path: Path) -> None:
    out_html = tmp_path / "viz_s1_milp.html"
    args = visualize_env.parse_args(
        [
            "--stratum",
            "S1_balanced",
            "--episode-idx",
            "2",
            "--skip-ppo",
            "--rules",
            "CP",
            "CR_ECT",
            "--include-milp",
            "--time-limit",
            "5",
            "--device",
            "cpu",
            "--out",
            str(out_html),
        ]
    )
    visualize_env.generate_visualization(args)
    payload = _extract_payload(out_html.read_text(encoding="utf-8"))

    assert payload["meta"]["stratum"] == "S1_balanced"
    assert payload["meta"]["seed"] == 2_100_002
    n_ops = payload["meta"]["n_operations"]
    names = [s["name"] for s in payload["schedules"]]
    assert names == ["H-CP", "H-CR_ECT", "MILP"]

    cp_lb = payload["meta"]["cp_lower_bound"]
    for sched in payload["schedules"]:
        assert sched["feasible"] is True
        assert sched["violations"] == []
        assert len(sched["bars"]) == n_ops
        assert sched["makespan"] >= cp_lb - 1e-5


def test_visualize_with_ppo_best_of_k(tmp_path: Path) -> None:
    ckpt = Path("./checkpoints/best_model.safetensors")
    if not ckpt.exists():
        pytest.skip("Default checkpoint not present")

    out_html = tmp_path / "viz_ppo.html"
    args = visualize_env.parse_args(
        [
            "--stratum",
            "S1_balanced",
            "--episode-idx",
            "0",
            "--num-samples",
            "4",
            "--rules",
            "CP",
            "--device",
            "cpu",
            "--out",
            str(out_html),
        ]
    )
    visualize_env.generate_visualization(args)
    payload = _extract_payload(out_html.read_text(encoding="utf-8"))

    by_name = {s["name"]: s for s in payload["schedules"]}
    assert {"PPO-K1", "PPO-K4", "H-CP"}.issubset(by_name.keys())
    assert by_name["PPO-K1"]["feasible"] is True
    assert by_name["PPO-K4"]["feasible"] is True
    assert by_name["PPO-K4"]["makespan"] <= by_name["PPO-K1"]["makespan"] + 1e-6
