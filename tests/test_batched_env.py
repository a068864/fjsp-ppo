"""Tests for BatchedFJSPEnv: parity, gap insertion, reward telescoping, immutability."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from config import DEBUG_SCALE_ENV, EnvConfig
from envs.batched_fjsp_env import BatchedFJSPEnv, compute_earliest_insertion_batch
from heuristics import select_heuristic_actions_batched
from solvers.milp import FJSPInstance, decode_assignment_schedule, solve_makespan, validate_milp_schedule


def test_batched_env_n1_vs_n2_slot_parity():
    cfg = DEBUG_SCALE_ENV
    benv1 = BatchedFJSPEnv(
        cfg,
        n_envs=1,
        seed=0,
        device="cpu",
        auto_reset=False,
        use_prefetcher=False,
        record_completed_schedules=True,
    )
    benv2 = BatchedFJSPEnv(
        cfg,
        n_envs=2,
        seed=0,
        device="cpu",
        auto_reset=False,
        use_prefetcher=False,
        record_completed_schedules=True,
    )
    try:
        obs1 = benv1.reset(seeds=[13])
        obs2 = benv2.reset(seeds=[13, 14])
        np.testing.assert_allclose(obs1.op_feats[0].numpy(), obs2.op_feats[0].numpy(), atol=1e-6)
        np.testing.assert_allclose(obs1.mach_feats[0].numpy(), obs2.mach_feats[0].numpy(), atol=1e-6)
        np.testing.assert_allclose(obs1.global_feats[0].numpy(), obs2.global_feats[0].numpy(), atol=1e-6)

        done = False
        while not done:
            a1 = select_heuristic_actions_batched(benv1, "ECT")
            a2 = select_heuristic_actions_batched(benv2, "ECT")
            assert int(a1[0].item()) == int(a2[0].item())
            obs1, r1, dones1, info1 = benv1.step(a1)
            obs2, r2, dones2, info2 = benv2.step(a2)
            assert float(r1[0].item()) == pytest.approx(float(r2[0].item()), abs=1e-6)
            done = bool(dones1[0].item())
            assert done == bool(dones2[0].item())
            np.testing.assert_allclose(obs1.op_feats[0].numpy(), obs2.op_feats[0].numpy(), atol=1e-6)
            np.testing.assert_allclose(obs1.mach_feats[0].numpy(), obs2.mach_feats[0].numpy(), atol=1e-6)
        assert float(info1["makespans"][0].item()) == pytest.approx(float(info2["makespans"][0].item()), abs=1e-6)
        assert validate_milp_schedule(benv1.get_instance(0), benv1.get_schedule_result(0)) == []
        assert validate_milp_schedule(benv2.get_instance(0), benv2.get_schedule_result(0)) == []
        assert validate_milp_schedule(benv2.get_instance(1), benv2.get_schedule_result(1)) == []
    finally:
        benv1.close()
        benv2.close()


def test_gap_insertion_strictly_dominates_append_only_decoding():
    """Construct a classic gap-insertion instance where append-only fails OPT."""
    # Machine 0 runs op0=[0, 10] -> op1=[10, 14] on M0? Let's make op0 on M1=[0, 10],
    # op1 (pred=op0) on M0=[10, 15], and op2 (independent) on M0=[0, 5] AFTER op1!
    # Append-only puts op2 at [15, 20] -> Cmax=20; gap-insertion slips op2 into [0, 5] -> Cmax=15 = OPT!
    instance = FJSPInstance(
        n_operations=3,
        n_machines=2,
        proc_times=np.array([[10.0, 10.0], [5.0, 99.0], [5.0, 99.0]], dtype=np.float64),
        eligibility=np.array([[False, True], [True, False], [True, False]]),
        precedences=((0, 1),),
    )
    order = ((0, 1), (1, 0), (2, 0))
    append_res = decode_assignment_schedule(instance, order)
    assert append_res.makespan == pytest.approx(20.0)

    # Now test vectorized gap insertion directly on the same sequence:
    mach_start = torch.full((1, 2, 3), float("inf"), dtype=torch.float64)
    mach_end = torch.full((1, 2, 3), float("inf"), dtype=torch.float64)
    mach_count = torch.zeros((1, 2), dtype=torch.int32)

    # op0 on m1: [0, 10]
    s0, _, _ = compute_earliest_insertion_batch(
        mach_start[:, 1], mach_end[:, 1], mach_count[:, 1], torch.tensor([0.0], dtype=torch.float64), torch.tensor([10.0], dtype=torch.float64)
    )
    mach_start[0, 1, 0], mach_end[0, 1, 0], mach_count[0, 1] = s0[0], s0[0] + 10.0, 1

    # op1 on m0 with ready=10: [10, 15]
    s1, _, _ = compute_earliest_insertion_batch(
        mach_start[:, 0], mach_end[:, 0], mach_count[:, 0], torch.tensor([10.0], dtype=torch.float64), torch.tensor([5.0], dtype=torch.float64)
    )
    mach_start[0, 0, 0], mach_end[0, 0, 0], mach_count[0, 0] = s1[0], s1[0] + 5.0, 1

    # op2 on m0 with ready=0, proc=5 -> fits in [0, 10] gap -> starts at 0.0!
    s2, slot2, _ = compute_earliest_insertion_batch(
        mach_start[:, 0], mach_end[:, 0], mach_count[:, 0], torch.tensor([0.0], dtype=torch.float64), torch.tensor([5.0], dtype=torch.float64)
    )
    assert float(s2[0].item()) == pytest.approx(0.0)
    assert int(slot2[0].item()) == 0
    milp = solve_makespan(instance)
    assert milp.makespan == pytest.approx(15.0)


def test_telescoping_potential_reward_and_immutable_pbar():
    cfg = EnvConfig(n_machines=5, n_jobs=3, avg_operations_per_job=4)
    benv = BatchedFJSPEnv(
        cfg,
        n_envs=1,
        seed=0,
        device="cpu",
        auto_reset=False,
        use_prefetcher=False,
        record_completed_schedules=True,
    )
    try:
        for seed in range(10):
            obs = benv.reset(seeds=[seed])
            p_bar0 = float(obs.p_bar[0].item())
            lb0 = float(benv.lb_initial[0].item())
            p_min_col0 = obs.op_feats[0, :, 2].numpy().copy()

            total_r = 0.0
            steps = 0
            done = False
            while not done:
                valid = np.flatnonzero(obs.action_mask[0].numpy() > 0.5)
                assert len(valid) > 0, "Zero dead-ends allowed"
                a = int(valid[steps % len(valid)])
                obs, rew, dones, _info = benv.step([a])
                r = float(rew[0].item())
                done = bool(dones[0].item())
                assert r <= 1e-6, f"Potential reward must be <= 0, got {r}"
                assert float(obs.p_bar[0].item()) == pytest.approx(p_bar0, abs=1e-9)
                unsched = obs.assigned_mach[0].numpy() < 0
                np.testing.assert_allclose(obs.op_feats[0, unsched, 2].numpy(), p_min_col0[unsched], atol=1e-6)
                if (~unsched).any():
                    np.testing.assert_allclose(obs.op_feats[0, ~unsched].numpy(), 0.0, atol=1e-7)
                np.testing.assert_allclose(obs.p_min_norm[0].numpy(), p_min_col0, atol=1e-6)
                total_r += r
                steps += 1

            assert steps == cfg.n_operations
            res = benv.get_schedule_result(0)
            assert validate_milp_schedule(benv.get_instance(0), res) == []
            expected_return = -(res.makespan - lb0) / p_bar0
            assert total_r == pytest.approx(expected_return, abs=1e-5)
    finally:
        benv.close()
