"""Unit and smoke tests for classic FJSP dispatching-rule heuristic baselines."""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest
import torch

from baseline_heuristic import parse_args
from config import EnvConfig, get_default_eval_config
from envs.batched_fjsp_env import BatchedFJSPEnv
from heuristics import (
    OPERATION_PRIMARY_RULES,
    RULES,
    select_heuristic_actions_batched,
)
from solvers.milp import validate_milp_schedule
from training.evaluate import evaluate_heuristic_fjsp


def _make_single_batched_env(
    n_machines: int,
    n_jobs: int,
    avg_ops: int,
    *,
    seed: int = 0,
) -> BatchedFJSPEnv:
    return BatchedFJSPEnv(
        EnvConfig(n_machines=n_machines, n_jobs=n_jobs, avg_operations_per_job=avg_ops),
        n_envs=1,
        seed=seed,
        device="cpu",
        auto_reset=False,
        use_prefetcher=False,
        record_completed_schedules=True,
    )


def _select_one(benv: BatchedFJSPEnv, rule: str) -> int:
    return int(select_heuristic_actions_batched(benv, rule)[0].item())


def test_spt_and_lpt_prefer_min_and_max_effective_proc():
    b = _make_single_batched_env(2, 2, 1, seed=0)
    b.reset(seeds=[0])
    b.elig_mask.fill_(True)
    b.proc_times[0] = torch.tensor([[10.0, 2.5], [9.0, 9.0]], dtype=b._sched_dtype)
    # Valid op 0 on m0=10.0, m1=2.5; op 1 on m0=9.0, m1=9.0
    # Flat indices: (m0,o0)=0, (m0,o1)=1, (m1,o0)=2, (m1,o1)=3
    assert _select_one(b, "SPT") == 2
    assert _select_one(b, "LPT") == 0
    b.close()


def test_ect_uses_true_gap_insertion_not_append():
    """ECT must score earliest feasible insertion completion time."""
    b = _make_single_batched_env(2, 2, 1, seed=0)
    b.reset(seeds=[0])
    b.elig_mask.fill_(True)
    b.proc_times[0] = torch.tensor([[3.0, 4.0], [5.0, 5.0]], dtype=b._sched_dtype)
    # Put an interval [5.0, 10.0] on machine 0 so [0, 5] is an idle gap!
    b.mach_start[0, 0, 0] = 5.0
    b.mach_end[0, 0, 0] = 10.0
    b.mach_count[0, 0] = 1
    b.mach_free[0, 0] = 10.0
    b.mach_load[0, 0] = 5.0
    # Machine 1 has [0, 4] busy so earliest start on m1 is 4.0 -> ECT(m1, op0) = 8.0
    b.mach_start[0, 1, 0] = 0.0
    b.mach_end[0, 1, 0] = 4.0
    b.mach_count[0, 1] = 1
    b.mach_free[0, 1] = 4.0
    b.mach_load[0, 1] = 4.0

    # op0 on m0 fits inside gap [0, 5] -> finishes at 3.0 < 8.0 on m1!
    assert _select_one(b, "ECT") == 0
    b.close()


def test_batched_vs_single_heuristic_parity_and_schedule_validity():
    cfg = EnvConfig(n_machines=4, n_jobs=3, avg_operations_per_job=3)
    benv1 = BatchedFJSPEnv(cfg, n_envs=1, seed=0, device="cpu", auto_reset=False, use_prefetcher=False, record_completed_schedules=True)
    benv2 = BatchedFJSPEnv(cfg, n_envs=2, seed=0, device="cpu", auto_reset=False, use_prefetcher=False, record_completed_schedules=True)
    for rule in sorted(RULES):
        benv1.reset(seeds=[5])
        benv2.reset(seeds=[5, 6])
        done = False
        while not done:
            a_single = select_heuristic_actions_batched(benv1, rule)
            a_batch = select_heuristic_actions_batched(benv2, rule)
            assert int(a_single[0].item()) == int(a_batch[0].item()), rule
            _, _, dones1, _ = benv1.step(a_single)
            benv2.step(a_batch)
            done = bool(dones1[0].item())
        assert validate_milp_schedule(benv1.get_instance(0), benv1.get_schedule_result(0)) == []
        assert validate_milp_schedule(benv2.get_instance(0), benv2.get_schedule_result(0)) == []
        assert validate_milp_schedule(benv2.get_instance(1), benv2.get_schedule_result(1)) == []
    benv1.close()
    benv2.close()


def test_empty_mask_raises():
    cfg = EnvConfig(n_machines=2, n_jobs=2, avg_operations_per_job=1)
    benv = BatchedFJSPEnv(cfg, n_envs=1, seed=0, auto_reset=False, use_prefetcher=False)
    benv.reset(seeds=[0])
    benv.scheduled.fill_(True)
    with pytest.raises(ValueError, match="empty"):
        select_heuristic_actions_batched(benv, "SPT")
    benv.close()


def test_unknown_rule_raises():
    b = _make_single_batched_env(2, 1, 2, seed=0)
    b.reset(seeds=[0])
    with pytest.raises(ValueError, match="unknown rule"):
        _select_one(b, "NOT_A_RULE")
    b.close()


def test_cli_rule_validation():
    with pytest.raises(SystemExit):
        parse_args([])
    with pytest.raises(SystemExit):
        parse_args(["--rule", "NOPE"])
    args = parse_args(["--rule", "spt", "--n-episodes", "1"])
    assert args.rule == "SPT"
    assert "SPT" in RULES
    assert parse_args(["--rule", "SPT", "--full-scale"]).full_scale is True


def test_tie_breaks_lowest_action_index():
    b = _make_single_batched_env(2, 2, 1, seed=0)
    b.reset(seeds=[0])
    b.elig_mask.fill_(True)
    b.proc_times[0].fill_(5.0)
    assert _select_one(b, "SPT") == 0
    b.close()


def test_heuristic_smoke_rollout():
    cfg = get_default_eval_config()
    cfg.n_episodes = 1
    cfg.env.n_machines = 2
    cfg.env.n_jobs = 2
    cfg.env.avg_operations_per_job = 2
    result = evaluate_heuristic_fjsp(cfg, rule="SPT", n_episodes=1)
    assert result.n_episodes == 1
    assert np.isfinite(result.mean_makespan)


def test_all_heuristics_repeatable_on_held_out_seed():
    cfg = get_default_eval_config()
    cfg.seed = 23
    cfg.n_episodes = 2
    cfg.env.n_machines = 2
    cfg.env.n_jobs = 2
    cfg.env.avg_operations_per_job = 2

    for rule in sorted(RULES):
        a = evaluate_heuristic_fjsp(cfg, rule=rule, n_episodes=cfg.n_episodes)
        b = evaluate_heuristic_fjsp(cfg, rule=rule, n_episodes=cfg.n_episodes)
        assert a.mean_makespan == pytest.approx(b.mean_makespan), rule
        assert a.mean_ep_length == pytest.approx(b.mean_ep_length), rule


def test_two_stage_rules_never_collapse_to_machine_0_under_load():
    """Gate 1a: When Machine 0 is heavily loaded and Machine 1 is idle, pick Machine 1."""
    b = _make_single_batched_env(2, 2, 1, seed=0)
    for rule in OPERATION_PRIMARY_RULES:
        b.reset(seeds=[0])
        b.elig_mask.fill_(True)
        b.proc_times[0] = torch.tensor([[5.0, 5.0], [5.0, 5.0]], dtype=b._sched_dtype)
        # Machine 0 has [0, 100] busy; Machine 1 is completely idle
        b.mach_start[0, 0, 0] = 0.0
        b.mach_end[0, 0, 0] = 100.0
        b.mach_count[0, 0] = 1
        b.mach_free[0, 0] = 100.0
        b.mach_load[0, 0] = 100.0

        action = _select_one(b, rule)
        chosen_machine = action // b.n_operations
        assert chosen_machine == 1, f"{rule} collapsed onto Machine 0 despite load=100.0"
    b.close()


def test_two_stage_rules_prefer_faster_machine_1_when_both_idle():
    """Gate 1b: When Machine 0 is slower (1.5x) than Machine 1 (0.5x), pick Machine 1."""
    b = _make_single_batched_env(2, 2, 1, seed=0)
    for rule in OPERATION_PRIMARY_RULES:
        b.reset(seeds=[0])
        b.elig_mask.fill_(True)
        b.proc_times[0] = torch.tensor([[7.5, 2.5], [7.5, 2.5]], dtype=b._sched_dtype)
        b.p_min[0] = torch.tensor([2.5, 2.5], dtype=b._sched_dtype)
        b.cp_min[0] = torch.tensor([10.0, 2.5], dtype=b._sched_dtype)

        action = _select_one(b, rule)
        chosen_machine = action // b.n_operations
        assert chosen_machine == 1, f"{rule} picked slower Machine 0 over Machine 1"
    b.close()


def test_est_gap_hole_filling_and_cr_ect():
    """EST_GAP fills zero-frontier-push holes; CR_ECT balances CP against ECT."""
    b = _make_single_batched_env(2, 2, 1, seed=0)
    b.reset(seeds=[0])
    b.elig_mask.fill_(True)
    b.proc_times[0] = torch.tensor([[3.0, 3.0], [3.0, 3.0]], dtype=b._sched_dtype)
    # Machine 0 has gap [0, 5] before [5, 10]; Machine 1 is idle [0, inf)
    b.mach_start[0, 0, 0] = 5.0
    b.mach_end[0, 0, 0] = 10.0
    b.mach_count[0, 0] = 1
    b.mach_free[0, 0] = 10.0
    b.mach_load[0, 0] = 5.0
    # EST_GAP must pick Machine 0 to fill the [0, 5] zero-frontier-push hole
    assert _select_one(b, "EST_GAP") // b.n_operations == 0

    # CR_ECT: op 1 has higher cp_min than op 0, Machine 1 is faster for op 1
    b.reset(seeds=[0])
    b.rem_preds.zero_()
    b.elig_mask.fill_(True)
    b.proc_times[0] = torch.tensor([[4.0, 4.0], [8.0, 2.0]], dtype=b._sched_dtype)
    b.cp_min[0] = torch.tensor([4.0, 20.0], dtype=b._sched_dtype)
    # op 1 on m1 gives 20 - 2 = 18 (highest cp_min - ect)
    assert _select_one(b, "CR_ECT") == 1 * b.n_operations + 1
    b.close()


def test_select_heuristic_actions_batched_has_zero_item_calls():
    """Batched heuristic selector must not call .item() inside tensor selection."""
    tree = ast.parse(inspect.getsource(select_heuristic_actions_batched))
    item_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "item"
    ]
    assert item_calls == []
