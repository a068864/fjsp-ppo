from argparse import Namespace

import pytest

from config import get_default_eval_config, get_full_scale_eval_config
from envs.batched_fjsp_env import BatchedFJSPEnv
from envs.instance_gen import generate_instance
from heuristics import RULES
from models.actor_critic import FJSPActorCritic
from training.eval_cli import (
    apply_shared_eval_args,
    eval_config_from_args,
)
from training.evaluate import (
    EvalResult,
    evaluate_heuristic_fjsp,
    evaluate_policy_fjsp,
    evaluate_random_fjsp,
)


def test_apply_shared_eval_args_overrides_env_and_episodes():
    cfg = get_default_eval_config()
    args = Namespace(
        n_episodes=3,
        seed=7,
        n_machines=4,
        n_jobs=2,
        avg_operations_per_job=3,
    )
    cfg = apply_shared_eval_args(cfg, args)
    assert cfg.n_episodes == 3
    assert cfg.seed == 7
    assert cfg.env.n_machines == 4
    assert cfg.env.n_jobs == 2
    assert cfg.env.avg_operations_per_job == 3


def test_apply_shared_eval_args_full_scale_upgrades_demo_config():
    demo = get_default_eval_config()
    full = get_full_scale_eval_config()
    args = Namespace(full_scale=True)
    cfg = apply_shared_eval_args(demo, args)
    assert cfg.env.n_machines == full.env.n_machines
    assert cfg.env.n_jobs == full.env.n_jobs
    assert cfg.env.avg_operations_per_job == full.env.avg_operations_per_job
    assert cfg.model.hidden_dim == full.model.hidden_dim
    assert cfg.model.num_layers == full.model.num_layers
    assert cfg.seed == full.seed
    assert cfg.model_path == full.model_path


def test_apply_shared_eval_args_full_scale_then_size_overrides():
    args = Namespace(full_scale=True, n_machines=10)
    cfg = apply_shared_eval_args(get_default_eval_config(), args)
    assert cfg.env.n_machines == 10
    assert cfg.env.n_jobs == 15
    assert cfg.env.avg_operations_per_job == 8


def test_eval_config_from_args_full_scale():
    assert eval_config_from_args(None).env.n_machines == 5
    assert eval_config_from_args(Namespace(full_scale=False)).env.n_machines == 5
    full = eval_config_from_args(Namespace(full_scale=True))
    assert full.env.n_machines == 25
    assert full.seed == 1_000_042
    assert full.model_path == "./checkpoints/best_model.safetensors"


def test_heuristic_milp_and_lp_cli_full_scale_upgrades_demo_config():
    from baseline_heuristic import parse_args as parse_heuristic
    from baseline_lp import parse_args as parse_lp
    from baseline_milp import parse_args as parse_milp

    for parse, extra in (
        (parse_heuristic, ["--rule", "SPT"]),
        (parse_milp, []),
        (parse_lp, ["--rounding-trials", "4"]),
    ):
        args = parse([*extra, "--full-scale"])
        cfg = apply_shared_eval_args(get_default_eval_config(), args)
        assert cfg.env.n_machines == 25
        assert cfg.env.n_jobs == 15
        assert cfg.env.avg_operations_per_job == 8


def test_eval_cli_override_changes_env_size():
    args = Namespace(
        n_episodes=None,
        seed=None,
        n_machines=10,
        n_jobs=8,
        avg_operations_per_job=6,
    )
    cfg = apply_shared_eval_args(get_default_eval_config(), args)
    benv = BatchedFJSPEnv(
        cfg.env,
        n_envs=1,
        seed=cfg.seed,
        device="cpu",
        auto_reset=False,
        use_prefetcher=False,
    )
    try:
        assert benv.n_machines == 10
        assert benv.n_jobs == 8
        assert benv.n_operations == 48
        obs = benv.reset(seeds=[cfg.seed])
        assert obs.action_mask.shape[-1] == 10 * 8 * 6
    finally:
        benv.close()


def test_ppo_random_heuristics_share_distinct_instance_suite():
    """Same eval_seed / n_episodes -> identical distinct instances across agents."""
    eval_cfg = get_default_eval_config()
    eval_cfg.seed = 77
    eval_cfg.n_episodes = 3
    eval_cfg.env.n_machines = 2
    eval_cfg.env.n_jobs = 2
    eval_cfg.env.avg_operations_per_job = 2

    instances = [generate_instance(eval_cfg.env, eval_cfg.seed + i) for i in range(eval_cfg.n_episodes)]
    assert len(instances) == 3
    assert not all(
        (instances[0].base_times == instances[1].base_times).all()
        for _ in [0]
    )

    policy = FJSPActorCritic(eval_cfg.model)
    p1 = evaluate_policy_fjsp(policy, eval_cfg, n_episodes=3, deterministic=True, seed=eval_cfg.seed)
    p2 = evaluate_policy_fjsp(policy, eval_cfg, n_episodes=3, deterministic=True, seed=eval_cfg.seed, instances=instances)
    assert p1.success_rate == 1.0
    assert p1.episode_makespans == pytest.approx(p2.episode_makespans)

    r1 = evaluate_random_fjsp(eval_cfg, n_episodes=3, seed=eval_cfg.seed)
    r2 = evaluate_random_fjsp(eval_cfg, n_episodes=3, seed=eval_cfg.seed, instances=instances)
    assert r1.episode_makespans == pytest.approx(r2.episode_makespans)

    for rule in sorted(RULES):
        h1 = evaluate_heuristic_fjsp(eval_cfg, rule=rule, n_episodes=3, seed=eval_cfg.seed)
        h2 = evaluate_heuristic_fjsp(eval_cfg, rule=rule, n_episodes=3, seed=eval_cfg.seed, instances=instances)
        assert h1.episode_makespans == pytest.approx(h2.episode_makespans), rule


def test_eval_result_reports_success_failure_timeout_counts():
    result = EvalResult(
        mean_makespan=10.0,
        std_makespan=0.0,
        mean_ep_length=5.0,
        std_ep_length=0.0,
        success_rate=0.5,
        mean_inference_time_s=0.01,
        n_episodes=4,
        n_success=2,
        n_failure=1,
        n_timeout=1,
    )
    text = result.format_summary()
    assert "successful-episode makespan" in text.lower() or "Successful-episode makespan" in text
    assert "reward" not in text.lower()
    assert "success" in text.lower()
    assert result.n_success == 2
    assert result.n_failure == 1
    assert result.n_timeout == 1


def test_compare_baselines_cli_flags():
    from compare_baselines import parse_args as parse_compare

    args = parse_compare(
        ["--num-samples", "8", "--temperature", "0.6", "--rounding-trials", "4", "--full-scale"]
    )
    assert args.num_samples == 8
    assert args.temperature == pytest.approx(0.6)
    assert args.rounding_trials == 4
    assert args.full_scale is True
    cfg = apply_shared_eval_args(get_default_eval_config(), args)
    assert cfg.env.n_machines == 25


def test_compare_table_reports_episode_latency_not_mixed_ms_step(capsys):
    """Constructive times are per step; MILP/LP times are per instance."""
    from compare_baselines import _episode_time_s, _print_table

    ppo = {
        "method": "PPO",
        "mean_makespan": 53.0,
        "std_makespan": 1.0,
        "success_rate": 1.0,
        "mean_ep_length": 12.0,
        "mean_inference_time_s": 0.006,
        "time_is_per_episode": False,
    }
    milp = {
        "method": "MILP",
        "mean_makespan": 50.0,
        "std_makespan": 1.0,
        "success_rate": 1.0,
        "mean_ep_length": 12.0,
        "mean_inference_time_s": 0.096,
        "time_is_per_episode": True,
    }
    assert _episode_time_s(ppo) == pytest.approx(0.072)
    assert _episode_time_s(milp) == pytest.approx(0.096)

    _print_table([milp, ppo])
    text = capsys.readouterr().out
    assert "ms/ep" in text
    assert "ms/step" not in text
    assert "LB_LP" not in text
    assert "Cmax/LB" not in text
    assert "72.000" in text
    assert "96.000" in text
    assert "  6.000" not in text


def test_compare_table_lists_lp_rules_even_if_worse(capsys):
    from compare_baselines import _lp_rule_row, _print_table
    from training.evaluate import EvalResult

    template = EvalResult(
        mean_makespan=50.0,
        std_makespan=1.0,
        mean_ep_length=12.0,
        std_ep_length=0.0,
        success_rate=1.0,
        mean_inference_time_s=0.02,
        n_episodes=2,
        n_success=2,
    )
    lrpt = _lp_rule_row("LRPT", [50.0, 52.0], template)
    cp = _lp_rule_row("CP", [60.0, 62.0], template)
    assert lrpt["method"] == "LP-LRPT"
    assert cp["method"] == "LP-CP"
    assert float(cp["mean_makespan"]) > float(lrpt["mean_makespan"])
    _print_table([lrpt, cp])
    text = capsys.readouterr().out
    assert "LP-LRPT" in text
    assert "LP-CP" in text


def test_compare_baselines_pareto_csv_and_json_export(tmp_path):
    """Pareto comparison exports CSV and JSON with LB gap and win rate columns."""
    import csv
    import json
    from compare_baselines import main as compare_main

    csv_path = tmp_path / "pareto.csv"
    json_path = tmp_path / "pareto.json"
    rc = compare_main(
        [
            "--skip-ppo",
            "--n-episodes",
            "2",
            "--n-machines",
            "3",
            "--n-jobs",
            "2",
            "--avg-ops",
            "2",
            "--rounding-trials",
            "5",
            "--csv-out",
            str(csv_path),
            "--json-out",
            str(json_path),
        ]
    )
    assert rc == 0
    assert csv_path.is_file()
    assert json_path.is_file()

    with csv_path.open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    methods = {r["method"] for r in csv_rows}
    assert {"MILP", "LP-Rounding", "LP-Alpha", "H-ECT", "H-CR_ECT", "Random"}.issubset(methods)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["n_episodes"] == 2
    assert len(payload["rows"]) == len(csv_rows)
    milp_row = next(r for r in payload["rows"] if r["method"] == "MILP")
    assert milp_row["lb_gap_pct"] >= -1e-4
    assert milp_row["win_rate"] == pytest.approx(1.0)
