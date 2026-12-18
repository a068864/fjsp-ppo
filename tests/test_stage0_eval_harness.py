"""Stage 0 tests: stratified eval and trainer best selection."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from config import EnvConfig, get_debug_train_config
from models.actor_critic import FJSPActorCritic
from training.make_env import make_batched_env
from training.multi_scale_eval import (
    DEFAULT_STRATA,
    StratumSpec,
    _summarize_method,
    clear_stratum_cache,
    evaluate_multi_stratum,
)
from training.ppo_trainer import PPOTrainer


def test_multi_stratum_eval_and_trainer_best_selection(tmp_path: Path):
    clear_stratum_cache()

    cfg = get_debug_train_config()
    policy = FJSPActorCritic(cfg.model)
    ms_res = evaluate_multi_stratum(
        policy,
        "cpu",
        num_samples=(1, 4),
        n_episodes=2,
        validate=True,
    )
    assert ms_res.all_feasible is True
    assert [s.name for s in DEFAULT_STRATA] == [
        "S1_balanced",
        "S2_dag",
        "S3_congested",
        "S4_sparse",
        "S5_large_ood",
    ]
    assert len(ms_res.strata) == len(DEFAULT_STRATA)
    for st in ms_res.strata:
        k1 = st.methods["PPO-K1"]
        k4 = st.methods["PPO-K4"]
        assert k1.success_rate == 1.0
        assert k4.success_rate == 1.0
        assert k4.mean_makespan <= k1.mean_makespan + 1e-6
        assert math.isfinite(k1.mean_makespan)
        assert math.isfinite(k1.median_makespan)
        assert "H-CP" in st.methods
    assert math.isfinite(ms_res.stratified_geomean_cmax[1])
    assert math.isfinite(ms_res.stratified_geomean_cmax[4])
    table_md = ms_res.format_markdown_table()
    assert "Gap to Ref%" not in table_md
    assert "Med Gap%" not in table_md
    assert "H-CP Win%" not in table_md

    # Trainer _run_eval selects best_model by stratified_cmax without fake EvalResult
    cfg.n_envs = 2
    cfg.ppo.n_steps = 8
    cfg.ppo.batch_size = 8
    cfg.checkpoint_dir = str(tmp_path / "ckpts")
    cfg.tensorboard_log = str(tmp_path / "logs")
    cfg.best_metric = "mean_makespan"
    cfg.multi_scale_eval = True
    cfg.multi_scale_eval_episodes = 1
    env = make_batched_env(cfg, n_envs=2, auto_reset=True, use_prefetcher=False)
    try:
        trainer = PPOTrainer(cfg, env, enable_tensorboard=False)
        assert trainer.best_metric == "stratified_cmax"
        eval_ret = trainer._run_eval()
        assert eval_ret is None
        assert trainer.last_eval_result is None
        assert cfg.best_model_path().is_file()
        assert trainer.last_multi_stratum_result is not None
        assert math.isfinite(trainer.best_score)

        # compare_baselines --multi-scale-eval writes --csv-out (reuses warm n_episodes=1 cache)
        import compare_baselines

        csv_path = tmp_path / "multi_scale.csv"
        c_args = compare_baselines.parse_args(
            [
                "--multi-scale-eval",
                "--skip-ppo",
                "--n-episodes",
                "1",
                "--csv-out",
                str(csv_path),
            ]
        )
        rows, _ = compare_baselines.run_comparison(
            compare_baselines.eval_config_from_args(c_args), c_args
        )
        assert len(rows) > 0
        assert csv_path.is_file()
        csv_lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(csv_lines) == len(rows) + 1
    finally:
        env.close()
        clear_stratum_cache()


def test_multi_stratum_eval_with_milp_optimality_gap():
    clear_stratum_cache()
    try:
        cfg = get_debug_train_config()
        policy = FJSPActorCritic(cfg.model)
        tiny_strata = (
            StratumSpec(
                name="T1_2x2x2",
                env_cfg=EnvConfig(n_machines=2, n_jobs=2, avg_operations_per_job=2),
                seed_base=900_000,
            ),
            StratumSpec(
                name="T2_3x2x2",
                env_cfg=EnvConfig(n_machines=3, n_jobs=2, avg_operations_per_job=2),
                seed_base=901_000,
            ),
        )
        ms_res = evaluate_multi_stratum(
            policy,
            "cpu",
            num_samples=(1, 4),
            n_episodes=2,
            strata=tiny_strata,
            validate=True,
            include_milp=True,
            milp_time_limit=10.0,
        )
        assert len(ms_res.strata) == 2
        for st in ms_res.strata:
            assert st.milp_n_optimal == 2
            assert st.milp_mean_lb is not None and st.milp_mean_lb > 0.0
            assert "MILP" in st.methods
            milp_m = st.methods["MILP"]
            assert milp_m.mean_opt_gap_pct == pytest.approx(0.0, abs=1e-4)
            assert milp_m.exact_opt_pct == pytest.approx(100.0)
            assert milp_m.speedup_vs_milp == pytest.approx(1.0)
            for m in st.methods.values():
                assert m.mean_opt_gap_pct is not None and m.mean_opt_gap_pct >= 0.0
                assert m.median_opt_gap_pct is not None and m.median_opt_gap_pct >= 0.0
                assert m.exact_opt_pct is not None
                assert m.speedup_vs_milp is not None and m.speedup_vs_milp > 0.0
            assert st.methods["PPO-K4"].mean_opt_gap_pct <= st.methods["PPO-K1"].mean_opt_gap_pct + 1e-4

        table_md = ms_res.format_markdown_table()
        assert "MILP LB" in table_md
        assert "Opt Gap (vs LB)" in table_md
        assert "Exact Opt%" in table_md
        assert "Speedup" in table_md

        payload = ms_res.to_dict()
        assert "mean_opt_gap_by_method" in payload
        assert "milp_mean_lb" in payload["strata"][0]

        # When no episodes are proven optimal, exact_opt_pct is None while LB gaps stay finite
        unproven = _summarize_method(
            "PPO-K1",
            [11.0, 12.0],
            success_rate=1.0,
            ms_per_ep=5.0,
            milp_lbs=[10.0, 10.0],
            milp_is_opt=[False, False],
            milp_ms_per_ep=100.0,
        )
        assert unproven.exact_opt_pct is None
        assert unproven.mean_opt_gap_pct == pytest.approx(15.0)
        assert unproven.median_opt_gap_pct == pytest.approx(15.0)
        assert unproven.speedup_vs_milp == pytest.approx(20.0)

        import compare_baselines

        c_args = compare_baselines.parse_args(
            ["--multi-scale-eval", "--include-milp", "--time-limit", "30"]
        )
        assert c_args.include_milp is True
        assert c_args.time_limit == pytest.approx(30.0)
    finally:
        clear_stratum_cache()
