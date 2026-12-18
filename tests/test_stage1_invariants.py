"""Stage 1 invariant tests: t_0 shift invariance, multi-hop EST, and monotone LB."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from config import EnvConfig, get_debug_train_config
from envs.batched_fjsp_env import BatchedFJSPEnv
from heuristics import select_heuristic_actions_batched
from models.actor_critic import FJSPActorCritic
from solvers.milp import validate_milp_schedule


def _shift_env_timestamps(env: BatchedFJSPEnv, delta: float) -> None:
    """Add constant +delta to all finite schedule timestamps in ``env``."""
    sched = env.scheduled
    env.op_start[sched] += delta
    env.op_end[sched] += delta
    # Unscheduled op_est of ops with scheduled parents (or nonzero op_est) shifts by delta;
    # at mid-episode, any unscheduled op with a scheduled parent has op_est > 0 or >= 0.
    # For exact time-translation invariance of a schedule shifted by +delta, all release
    # times (including op_est of unscheduled ops with scheduled preds, and machine intervals)
    # shift by +delta. For root ops with no preds, their earliest start is 0 unless
    # shifted; in a mid-episode shift, shifting all finite mach intervals and op_est by +delta
    # translates the entire active frontier by +delta.
    finite_ms = torch.isfinite(env.mach_start)
    env.mach_start[finite_ms] += delta
    finite_me = torch.isfinite(env.mach_end)
    env.mach_end[finite_me] += delta
    env.mach_free[env.mach_count > 0] += delta
    # If a machine has count == 0, its mach_free was 0.0; its effective mach_free is max(mach_free, t_0),
    # which is already shifted by t_0! And op_est for unscheduled ops shifts by +delta:
    env.op_est[~sched] += delta
    env.cmax_partial += delta
    env.lb_current = env._compute_lb()


@pytest.mark.parametrize(
    "env_cfg",
    [
        EnvConfig(n_machines=6, n_jobs=6, avg_operations_per_job=4, cross_job_dep_prob=0.6),
        EnvConfig(
            n_machines=5,
            n_jobs=12,
            avg_operations_per_job=5,
            max_operation_duration=50,
            cross_job_dep_prob=0.0,
            shared_dep_prob=0.0,
        ),
    ],
)
def test_frontier_shift_invariance_property(env_cfg: EnvConfig):
    """Shifting all active timestamps by +Delta leaves features and logits identical."""
    model_cfg = get_debug_train_config().model
    policy = FJSPActorCritic(model_cfg)
    policy.eval()

    env_a = BatchedFJSPEnv(env_cfg, n_envs=2, seed=11, auto_reset=False, use_prefetcher=False)
    env_b = BatchedFJSPEnv(env_cfg, n_envs=2, seed=11, auto_reset=False, use_prefetcher=False)
    try:
        env_a.reset(seeds=[11, 22])
        env_b.reset(seeds=[11, 22])
        n_steps = env_cfg.n_operations // 2
        for _ in range(n_steps):
            act = select_heuristic_actions_batched(env_a, "ECT")
            env_a.step(act)
            env_b.step(act)

        obs_a = env_a.build_obs()
        _shift_env_timestamps(env_b, 500.0)
        obs_b = env_b.build_obs()

        unsched = ~env_a.scheduled
        assert torch.allclose(obs_a.op_feats[unsched], obs_b.op_feats[unsched], atol=1e-5)
        assert torch.allclose(obs_a.mach_feats, obs_b.mach_feats, atol=1e-5)
        assert torch.allclose(obs_a.ready_pair_feats, obs_b.ready_pair_feats, atol=1e-5)
        assert torch.allclose(obs_a.global_feats, obs_b.global_feats, atol=1e-5)

        with torch.no_grad():
            hm_a, ho_a = policy.encoder(obs_a)
            logits_a, _ = policy._actor_cand_logits(hm_a, ho_a, obs_a)
            hm_b, ho_b = policy.encoder(obs_b)
            logits_b, _ = policy._actor_cand_logits(hm_b, ho_b, obs_b)
        assert torch.allclose(logits_a, logits_b, atol=1e-5)
    finally:
        env_a.close()
        env_b.close()


def test_multihop_est_and_cp_min_match_reference_topological_dp():
    """Verify dist_pmin and est_prop match exact topological DP across steps."""
    cfg = EnvConfig(
        n_machines=6,
        n_jobs=6,
        avg_operations_per_job=5,
        cross_job_dep_prob=0.8,
        shared_dep_prob=0.6,
    )
    env = BatchedFJSPEnv(cfg, n_envs=2, seed=7, auto_reset=False, use_prefetcher=False)
    try:
        env.reset(seeds=[7, 19])
        # Verify cp_min[u] == max_v (dist_pmin[u, v] + p_min[v])
        for b in range(2):
            inst = env._static_instances[b]
            assert inst is not None
            cp_from_dist = np.max(inst.dist_pmin + inst.p_min[None, :], axis=1)
            np.testing.assert_allclose(cp_from_dist, inst.cp_min, atol=1e-9)

        N = cfg.n_operations
        check_steps = {0, N // 3, (2 * N) // 3}
        for step_idx in range(N):
            if step_idx in check_steps:
                frontier = env._compute_frontier_state()
                s_mr = frontier[7]
                elig_mr = frontier[5]
                ready_ops_idx = frontier[2]
                ready_valid = frontier[3]
                est_prop = frontier[11]

                for b in range(2):
                    inst = env._static_instances[b]
                    assert inst is not None
                    sched_b = env.scheduled[b].cpu().numpy()
                    op_est_b = env.op_est[b].cpu().numpy()
                    s0 = np.where(~sched_b, op_est_b, -np.inf)

                    r_idx = ready_ops_idx[b].cpu().numpy()
                    r_val = ready_valid[b].cpu().numpy()
                    elig_b = elig_mr[b].cpu().numpy()
                    s_b = s_mr[b].cpu().numpy()
                    for r_pos in range(len(r_idx)):
                        if not r_val[r_pos]:
                            continue
                        op_r = int(r_idx[r_pos])
                        ms_r = s_b[elig_b[:, r_pos], r_pos]
                        if ms_r.size > 0:
                            s0[op_r] = float(np.min(ms_r))

                    est_dp = s0.copy()
                    for v in inst.topo_order.tolist():
                        if sched_b[v]:
                            est_dp[v] = 0.0
                            continue
                        best = est_dp[v]
                        for u in range(N):
                            if not sched_b[u] and inst.adj_pred[u, v]:
                                cand = est_dp[u] + inst.p_min[u]
                                if cand > best:
                                    best = cand
                        est_dp[v] = best
                    np.testing.assert_allclose(est_prop[b].cpu().numpy(), est_dp, atol=1e-9)

            act = select_heuristic_actions_batched(env, "ECT")
            env.step(act)
    finally:
        env.close()


@pytest.mark.parametrize(
    "env_cfg",
    [
        EnvConfig(
            n_machines=10,
            n_jobs=30,
            avg_operations_per_job=8,
            max_operation_duration=99,
            cross_job_dep_prob=0.0,
            shared_dep_prob=0.0,
        ),
        EnvConfig(
            n_machines=15,
            n_jobs=20,
            avg_operations_per_job=8,
            min_eligible_machines=1,
            connection_drop_prob=0.90,
        ),
    ],
)
def test_monotone_lb_telescoping_and_feasibility_on_hard_regimes(env_cfg: EnvConfig):
    """Rewards are <= 0, telescope to -(Cmax - LB0)/p_bar, and schedules are 100% valid."""
    env = BatchedFJSPEnv(
        env_cfg,
        n_envs=2,
        seed=0,
        auto_reset=False,
        use_prefetcher=False,
        record_completed_schedules=True,
    )
    try:
        env.reset(seeds=[101, 202])
        lb0 = env.lb_initial.clone()
        pbar = env.p_bar.clone()
        ep_ret = torch.zeros(2, dtype=torch.float64)
        dones = torch.zeros(2, dtype=torch.bool)
        while not bool(dones.all().item()):
            act = select_heuristic_actions_batched(env, "CR_ECT")
            _obs, rew, dones, info = env.step(act)
            assert bool((rew <= 1e-6).all().item()), f"Positive reward {rew}"
            ep_ret += rew.to(torch.float64)

        mks = info["makespans"].to(torch.float64)
        expected = -(mks - lb0) / pbar
        assert torch.allclose(ep_ret, expected, atol=1e-4)
        for b in range(2):
            assert validate_milp_schedule(env.get_instance(b), env.get_schedule_result(b)) == []
    finally:
        env.close()
