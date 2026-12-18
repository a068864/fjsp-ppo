"""Stage 2 tests: parameter budget, component isolation, and size transfer."""

from __future__ import annotations

import pytest
import torch

from config import EnvConfig, ModelConfig
from envs.batched_fjsp_env import BatchedFJSPEnv, BatchedObs
from heuristics import select_heuristic_actions_batched
from models.actor_critic import FJSPActorCritic


@pytest.mark.parametrize(
    ("hidden_dim", "num_layers", "num_heads", "critic_hidden_dim", "baseline_max"),
    [
        (64, 3, 4, 128, 178_506),
        (128, 4, 4, 256, 833_354),
    ],
)
def test_parameter_budget_never_exceeds_baseline(
    hidden_dim: int,
    num_layers: int,
    num_heads: int,
    critic_hidden_dim: int,
    baseline_max: int,
):
    cfg = ModelConfig(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        critic_hidden_dim=critic_hidden_dim,
    )
    model = FJSPActorCritic(cfg)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params <= baseline_max, (
        f"Param budget exceeded for ({hidden_dim}, {num_layers}): {total_params} > {baseline_max}"
    )


def test_scheduled_ops_and_disconnected_components_have_zero_leakage():
    """Appending scheduled ops or disjoint unscheduled components does not alter Component A."""
    cfg = ModelConfig(hidden_dim=64, num_layers=3, num_heads=4, critic_hidden_dim=128)
    model = FJSPActorCritic(cfg)
    model.eval()

    env_a = BatchedFJSPEnv(
        EnvConfig(n_machines=3, n_jobs=2, avg_operations_per_job=3),
        n_envs=1,
        seed=5,
        auto_reset=False,
        use_prefetcher=False,
    )
    try:
        env_a.reset(seeds=[5])
        for _ in range(2):
            env_a.step(select_heuristic_actions_batched(env_a, "ECT"))
        obs_a = env_a.build_obs()
        with torch.no_grad():
            hm_a, ho_a = model.encoder(obs_a)

        # Scheduled op embeddings must be identically 0.0
        sched_a = obs_a.assigned_mach[0] >= 0
        assert bool(sched_a.any().item())
        assert torch.all(ho_a[0, sched_a] == 0.0)

        # Case 1: Append 4 dummy scheduled ops (eligible on existing machines) -> zero leakage!
        N_a = obs_a.n_operations
        M_a = obs_a.n_machines
        N_dum = 4
        N_aug = N_a + N_dum
        o2o_1 = torch.zeros((1, N_aug, N_aug), dtype=torch.int8)
        o2o_1[:, :N_a, :N_a] = obs_a.o2o_rel_id
        o2o_1[:, N_a:, N_a:] = torch.eye(N_dum, dtype=torch.int8).unsqueeze(0)

        obs_sched = BatchedObs(
            proc_times_norm=torch.cat([obs_a.proc_times_norm, torch.ones((1, N_dum, M_a)) * 9.0], dim=1),
            elig_mask=torch.cat([obs_a.elig_mask, torch.ones((1, N_dum, M_a), dtype=torch.bool)], dim=1),
            o2o_rel_id=o2o_1,
            p_min_norm=torch.cat([obs_a.p_min_norm, torch.ones((1, N_dum)) * 9.0], dim=1),
            p_bar=obs_a.p_bar,
            op_feats=torch.cat([obs_a.op_feats, torch.randn((1, N_dum, obs_a.op_feats.size(-1)))], dim=1),
            mach_feats=obs_a.mach_feats,
            global_feats=obs_a.global_feats,
            assigned_mach=torch.cat([obs_a.assigned_mach, torch.zeros((1, N_dum), dtype=torch.long)], dim=1),
            ready_ops_idx=obs_a.ready_ops_idx,
            ready_valid=obs_a.ready_valid,
            ready_pair_feats=obs_a.ready_pair_feats,
            ready_elig_mask=obs_a.ready_elig_mask,
            action_mask=obs_a.action_mask,
            episode_ids=obs_a.episode_ids,
        )
        with torch.no_grad():
            hm_1, ho_1 = model.encoder(obs_sched)
        assert torch.allclose(hm_1, hm_a, atol=1e-5)
        assert torch.allclose(ho_1[:, :N_a], ho_a, atol=1e-5)
        assert torch.all(ho_1[:, N_a:] == 0.0)

        # Case 2: Append 3 unscheduled ops on 2 disjoint machines (zero shared machines, o2o=0)
        N_b = 3
        M_b = 2
        proc_2 = torch.zeros((1, N_a + N_b, M_a + M_b), dtype=torch.float32)
        proc_2[:, :N_a, :M_a] = obs_a.proc_times_norm
        proc_2[:, N_a:, M_a:] = 2.5
        elig_2 = torch.zeros((1, N_a + N_b, M_a + M_b), dtype=torch.bool)
        elig_2[:, :N_a, :M_a] = obs_a.elig_mask
        elig_2[:, N_a:, M_a:] = True
        o2o_2 = torch.zeros((1, N_a + N_b, N_a + N_b), dtype=torch.int8)
        o2o_2[:, :N_a, :N_a] = obs_a.o2o_rel_id
        o2o_2[:, N_a:, N_a:] = torch.eye(N_b, dtype=torch.int8).unsqueeze(0)

        obs_disjoint = BatchedObs(
            proc_times_norm=proc_2,
            elig_mask=elig_2,
            o2o_rel_id=o2o_2,
            p_min_norm=torch.cat([obs_a.p_min_norm, torch.full((1, N_b), 2.5)], dim=1),
            p_bar=obs_a.p_bar,
            op_feats=torch.cat([obs_a.op_feats, torch.randn((1, N_b, obs_a.op_feats.size(-1)))], dim=1),
            mach_feats=torch.cat([obs_a.mach_feats, torch.randn((1, M_b, obs_a.mach_feats.size(-1)))], dim=1),
            global_feats=obs_a.global_feats,
            assigned_mach=torch.cat([obs_a.assigned_mach, torch.full((1, N_b), -1, dtype=torch.long)], dim=1),
            ready_ops_idx=obs_a.ready_ops_idx,
            ready_valid=obs_a.ready_valid,
            ready_pair_feats=obs_a.ready_pair_feats,
            ready_elig_mask=obs_a.ready_elig_mask,
            action_mask=obs_a.action_mask,
            episode_ids=obs_a.episode_ids,
        )
        with torch.no_grad():
            hm_2, ho_2 = model.encoder(obs_disjoint)
        assert torch.allclose(hm_2[:, :M_a], hm_a, atol=1e-5)
        assert torch.allclose(ho_2[:, :N_a], ho_a, atol=1e-5)
    finally:
        env_a.close()


def test_size_transfer_and_terminal_value_prediction():
    cfg = ModelConfig(hidden_dim=64, num_layers=3, num_heads=4, critic_hidden_dim=128)
    model = FJSPActorCritic(cfg)
    for env_cfg in [EnvConfig(5, 3, 4), EnvConfig(10, 20, 6), EnvConfig(25, 15, 8)]:
        env = BatchedFJSPEnv(env_cfg, n_envs=2, seed=0, auto_reset=False, use_prefetcher=False)
        try:
            obs = env.reset(seeds=[0, 1])
            flat_a, cand_a, logp, val = model.act(obs)
            v_norm, v_unnorm, logp2, ent = model.evaluate_actions(obs, cand_a)
            assert flat_a.shape == (2,)
            assert torch.allclose(logp, logp2, atol=1e-5)
            assert torch.allclose(val, v_unnorm, atol=1e-5)
            assert torch.isfinite(ent).all()
            loss = -logp2.mean() + v_norm.pow(2).mean()
            loss.backward()
            model.zero_grad()

            # Terminal state predict_values must be finite
            if env_cfg.n_operations <= 12:
                dones = torch.zeros(2, dtype=torch.bool)
                while not bool(dones.all().item()):
                    act = select_heuristic_actions_batched(env, "ECT")
                    obs, _r, dones, _i = env.step(act)
                v_term = model.predict_values(obs)
                assert torch.isfinite(v_term).all()
        finally:
            env.close()
