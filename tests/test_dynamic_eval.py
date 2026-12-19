"""Mandatory verification gates for eval-only dynamic machine FJSP benchmark.

Covers all 5 gates:
  1. Independent trace verifier (unit checks + all 5 regimes under both policies).
  2. Bit-for-bit static parity (events = ()) for PPO Greedy & all 15 dispatch rules.
  3. Causal non-anticipativity before t_1.
  4. Starvation & actor mask safety (full outage, partial mid-epoch starvation, sparse elig).
  5. Null-event split drift report (t_1 = 0.5 * C_ref, unchanged M_active).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch

from config import EnvConfig, FULL_SCALE_ENV
from envs.batched_fjsp_env import BatchedFJSPEnv
from envs.dynamic_epoch import (
    DynamicEnvPool,
    DynamicScenario,
    DynamicScheduleResult,
    HeuristicEpochPolicy,
    InProgressPolicy,
    MachineEvent,
    MaskedRandomEpochPolicy,
    PPOEpochPolicy,
    REGIMES,
    compute_reference_cmax,
    generate_dynamic_scenario,
    run_dynamic_episode,
    verify_dynamic_schedule,
)
from envs.instance_gen import build_static_instance_data, generate_instance
from heuristics import RULES, select_heuristic_actions_batched
from training.checkpoints import load_policy_checkpoint

CKPT_PATH = Path("checkpoints/best_model.safetensors")


@pytest.fixture(scope="module")
def ppo_model():
    assert CKPT_PATH.is_file(), f"Missing frozen checkpoint: {CKPT_PATH}"
    model, _meta = load_policy_checkpoint(CKPT_PATH, device="cpu")
    model.eval()
    return model


def _make_tiny_base_instance(seed: int = 777):
    """3-op, 3-machine instance (op0 -> op1, op2 independent) for sharp verifier unit tests."""
    return build_static_instance_data(
        seed=seed,
        n_operations=3,
        n_machines=3,
        n_jobs=2,
        time_step=1.0,
        base_times=np.array([10.0, 5.0, 4.0], dtype=np.float64),
        efficiency=np.ones((3, 3), dtype=np.float32),
        proc_times=np.array(
            [
                [10.0, 10.0, 10.0],
                [5.0, 5.0, 5.0],
                [4.0, 4.0, 4.0],
            ],
            dtype=np.float64,
        ),
        elig_mask=np.array(
            [
                [True, True, False],
                [True, False, True],
                [True, True, True],
            ],
            dtype=bool,
        ),
        job_sequences=((0, 1), (2,)),
        typed_deps=((0, 1, 1),),
    )


def _run_direct_static(env_cfg: EnvConfig, inst, *, model=None, rule=None):
    cfg = replace(
        env_cfg,
        n_machines=int(inst.n_machines),
        n_jobs=int(inst.n_jobs),
        time_step=float(inst.time_step),
    )
    env = BatchedFJSPEnv(
        cfg,
        n_envs=1,
        seed=int(inst.seed),
        device="cpu",
        auto_reset=False,
        use_prefetcher=False,
        n_operations=int(inst.n_operations),
    )
    try:
        obs = env.reset(instances=[inst])
        done = False
        while not done:
            if model is not None:
                with torch.no_grad():
                    act, _, _, _ = model.act(obs, deterministic=True)
            else:
                act = select_heuristic_actions_batched(env, rule, validate=True)
            obs, _rew, dones, _info = env.step(act)
            done = bool(dones[0].item())
        return (
            float(env.cmax_partial[0].item()),
            env.assigned_mach[0].detach().cpu().numpy().copy(),
            env.op_start[0].detach().cpu().numpy().copy(),
            env.op_end[0].detach().cpu().numpy().copy(),
        )
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Gate 1: Independent Trace Verifier
# ---------------------------------------------------------------------------
def test_verifier_catches_all_violations_and_validates_regimes(ppo_model):
    inst = _make_tiny_base_instance()
    init_active = (0, 1)  # machine 2 joins at t=6.0

    # Valid static-ish schedule on init machines
    good = DynamicScheduleResult(
        makespan=15.0,
        op_machine=(0, 0, 1),
        op_start=(0.0, 10.0, 0.0),
        op_end=(10.0, 15.0, 4.0),
        n_epochs=1,
        n_preemptions=0,
        n_starvation_fast_forwards=0,
        solve_time_s=0.0,
    )
    assert verify_dynamic_schedule(inst, init_active, (), good) == []

    # 1. Missing op (length mismatch)
    bad_len = replace(good, op_machine=(0, 0))
    assert verify_dynamic_schedule(inst, init_active, (), bad_len)

    # 2. Ineligible machine (op0 cannot run on m2)
    events_join = (MachineEvent(timestamp=0.0, machine_id=2, kind="UP"),)
    bad_elig = replace(good, op_machine=(2, 0, 1))
    assert any("ineligible" in v for v in verify_dynamic_schedule(inst, init_active, events_join, bad_elig))

    # 3. Wrong duration
    bad_dur = replace(good, op_end=(11.0, 15.0, 4.0), makespan=15.0)
    assert any("duration" in v for v in verify_dynamic_schedule(inst, init_active, (), bad_dur))

    # 4. Precedence violation (op1 starts before op0 finishes)
    bad_dag = replace(good, op_start=(0.0, 9.0, 0.0), op_end=(10.0, 14.0, 4.0), makespan=14.0)
    assert any("precedence" in v for v in verify_dynamic_schedule(inst, init_active, (), bad_dag))

    # 5. Machine overlap (op2 overlaps op0 on m0)
    bad_ov = replace(good, op_machine=(0, 0, 0), op_start=(0.0, 10.0, 5.0), op_end=(10.0, 15.0, 9.0))
    assert any("overlap" in v for v in verify_dynamic_schedule(inst, init_active, (), bad_ov))

    # 6. Execution inside [0, t_join)
    join_at_6 = (MachineEvent(timestamp=6.0, machine_id=2, kind="UP"),)
    bad_join = replace(good, op_machine=(0, 0, 2), op_start=(0.0, 10.0, 5.0), op_end=(10.0, 15.0, 9.0))
    assert any("offline window" in v for v in verify_dynamic_schedule(inst, init_active, join_at_6, bad_join))

    # 7. Outage [5.0, 12.0): op0 runs [0, 10] on m0
    outage = (
        MachineEvent(timestamp=5.0, machine_id=0, kind="DOWN"),
        MachineEvent(timestamp=12.0, machine_id=0, kind="UP"),
    )
    # PREEMPT_RESTART forbids overlap with [5, 12)
    assert any(
        "offline window" in v
        for v in verify_dynamic_schedule(
            inst, init_active, outage, good, in_progress_policy=InProgressPolicy.PREEMPT_RESTART
        )
    )
    # FINISH_IN_PROGRESS allows op0 [0, 10] to finish, forbids op1 starting at 10 in [5, 12)
    assert any(
        "starts at" in v
        for v in verify_dynamic_schedule(
            inst, init_active, outage, good, in_progress_policy=InProgressPolicy.FINISH_IN_PROGRESS
        )
    )
    # FINISH_IN_PROGRESS passes when op1 waits until machine 0 recovers at 12.0
    good_fip = replace(good, op_start=(0.0, 12.0, 0.0), op_end=(10.0, 17.0, 4.0), makespan=17.0)
    assert (
        verify_dynamic_schedule(
            inst, init_active, outage, good_fip, in_progress_policy=InProgressPolicy.FINISH_IN_PROGRESS
        )
        == []
    )

    # 8. Wrong reported makespan
    bad_cmax = replace(good, makespan=99.0)
    assert any("makespan mismatch" in v for v in verify_dynamic_schedule(inst, init_active, (), bad_cmax))

    # End-to-end across all 5 regimes and both InProgressPolicy modes
    cfg = EnvConfig(n_machines=6, n_jobs=6, avg_operations_per_job=4)
    ppo = PPOEpochPolicy(ppo_model, num_samples=1)
    mor = HeuristicEpochPolicy("MOR")
    pool = DynamicEnvPool()
    try:
        for reg in REGIMES:
            sc = generate_dynamic_scenario(cfg, 2025, reg)
            for ip in (InProgressPolicy.PREEMPT_RESTART, InProgressPolicy.FINISH_IN_PROGRESS):
                for pol in (ppo, mor):
                    res = run_dynamic_episode(sc, pol, cfg, in_progress_policy=ip, env_pool=pool)
                    viols = verify_dynamic_schedule(
                        sc.base_instance, sc.initial_active_machines, sc.events, res, in_progress_policy=ip
                    )
                    assert viols == [], f"{reg} / {ip.value} / {pol.name}: {viols[:3]}"
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# Gate 2: Bit-for-Bit Static Parity (events = ())
# ---------------------------------------------------------------------------
def test_bit_for_bit_static_parity(ppo_model):
    cfg = EnvConfig(n_machines=6, n_jobs=6, avg_operations_per_job=4)
    seeds = (101, 202)
    ppo = PPOEpochPolicy(ppo_model, num_samples=1)
    pool = DynamicEnvPool()
    try:
        for seed in seeds:
            inst = generate_instance(cfg, seed)
            c_ref = compute_reference_cmax(inst, cfg)
            sc = DynamicScenario(
                base_instance=inst,
                initial_active_machines=tuple(range(inst.n_machines)),
                events=(),
                c_ref=c_ref,
                regime="static_control",
            )

            # PPO Greedy exact parity
            d_cmax, d_m, d_s, d_e = _run_direct_static(cfg, inst, model=ppo_model)
            r_ppo = run_dynamic_episode(sc, ppo, cfg, env_pool=pool)
            assert verify_dynamic_schedule(inst, sc.initial_active_machines, (), r_ppo) == []
            assert r_ppo.n_epochs == 1
            assert r_ppo.makespan == pytest.approx(d_cmax, abs=1e-9)
            np.testing.assert_array_equal(np.asarray(r_ppo.op_machine), d_m)
            np.testing.assert_allclose(np.asarray(r_ppo.op_start), d_s, atol=1e-9, rtol=0.0)
            np.testing.assert_allclose(np.asarray(r_ppo.op_end), d_e, atol=1e-9, rtol=0.0)

            # All 15 dispatching rules exact parity
            for rule in RULES:
                d_cmax, d_m, d_s, d_e = _run_direct_static(cfg, inst, rule=rule)
                r_h = run_dynamic_episode(sc, HeuristicEpochPolicy(rule), cfg, env_pool=pool)
                assert verify_dynamic_schedule(inst, sc.initial_active_machines, (), r_h) == []
                assert r_h.n_epochs == 1
                assert r_h.makespan == pytest.approx(d_cmax, abs=1e-9), f"rule={rule}"
                np.testing.assert_array_equal(np.asarray(r_h.op_machine), d_m)
                np.testing.assert_allclose(np.asarray(r_h.op_start), d_s, atol=1e-9, rtol=0.0)
                np.testing.assert_allclose(np.asarray(r_h.op_end), d_e, atol=1e-9, rtol=0.0)
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# Gate 3: Causal Non-Anticipativity
# ---------------------------------------------------------------------------
def test_causal_non_anticipativity(ppo_model):
    cfg = EnvConfig(n_machines=8, n_jobs=8, avg_operations_per_job=5)
    policies = (
        PPOEpochPolicy(ppo_model, num_samples=1),
        HeuristicEpochPolicy("MOR"),
        HeuristicEpochPolicy("ECT"),
        HeuristicEpochPolicy("EST_GAP"),
    )
    pool = DynamicEnvPool()
    try:
        for reg in ("perm_dropout", "unanticipated_join", "temp_outage", "mixed_churn"):
            sc = generate_dynamic_scenario(cfg, 303, reg)
            t1 = min(ev.timestamp for ev in sc.events)
            down_at_t1 = {
                ev.machine_id for ev in sc.events if abs(ev.timestamp - t1) <= 1e-9 and ev.kind == "DOWN"
            }
            sc_static = DynamicScenario(
                base_instance=sc.base_instance,
                initial_active_machines=sc.initial_active_machines,
                events=(),
                c_ref=sc.c_ref,
                regime="static_control",
            )

            for pol in policies:
                r_stat = run_dynamic_episode(sc_static, pol, cfg, env_pool=pool)
                for ip in (InProgressPolicy.PREEMPT_RESTART, InProgressPolicy.FINISH_IN_PROGRESS):
                    r_dyn = run_dynamic_episode(sc, pol, cfg, in_progress_policy=ip, env_pool=pool)
                    assert (
                        verify_dynamic_schedule(
                            sc.base_instance,
                            sc.initial_active_machines,
                            sc.events,
                            r_dyn,
                            in_progress_policy=ip,
                        )
                        == []
                    )

                    checked = 0
                    for op in range(sc.base_instance.n_operations):
                        s_st = r_stat.op_start[op]
                        e_st = r_stat.op_end[op]
                        m_st = r_stat.op_machine[op]
                        if s_st >= t1 - 1e-12:
                            continue
                        if ip == InProgressPolicy.PREEMPT_RESTART and any(
                            ev.kind == "DOWN"
                            and ev.machine_id == m_st
                            and s_st < ev.timestamp < e_st - 1e-12
                            for ev in sc.events
                        ):
                            # Preempted in-progress op on a machine going DOWN before e_st
                            continue
                        assert r_dyn.op_machine[op] == m_st, (
                            f"{reg}/{pol.name}/{ip.value}/op={op}: machine mismatch"
                        )
                        assert r_dyn.op_start[op] == pytest.approx(s_st, abs=1e-9)
                        assert r_dyn.op_end[op] == pytest.approx(e_st, abs=1e-9)
                        checked += 1
                    assert checked > 0, f"Expected non-empty prefix before t1={t1} in {reg}"

                # Also verify strictly against first-event-only slice for PREEMPT_RESTART
                first_group = tuple(ev for ev in sc.events if abs(ev.timestamp - t1) <= 1e-9)
                sc_first = DynamicScenario(
                    base_instance=sc.base_instance,
                    initial_active_machines=sc.initial_active_machines,
                    events=first_group,
                    c_ref=sc.c_ref,
                    regime=f"{reg}_t1_only",
                )
                r_first = run_dynamic_episode(
                    sc_first, pol, cfg, in_progress_policy=InProgressPolicy.PREEMPT_RESTART, env_pool=pool
                )
                for op in range(sc.base_instance.n_operations):
                    s_st, e_st, m_st = r_stat.op_start[op], r_stat.op_end[op], r_stat.op_machine[op]
                    if s_st >= t1 - 1e-12:
                        continue
                    if m_st in down_at_t1 and e_st > t1 + 1e-12:
                        continue
                    assert r_first.op_machine[op] == m_st
                    assert r_first.op_start[op] == pytest.approx(s_st, abs=1e-9)
                    assert r_first.op_end[op] == pytest.approx(e_st, abs=1e-9)
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# Gate 4: Starvation & Actor Mask Safety
# ---------------------------------------------------------------------------
def test_starvation_and_actor_mask_safety(ppo_model):
    pool = DynamicEnvPool()
    try:
        # Case A: Total simultaneous blackout [0.25*C_ref, 0.55*C_ref) across ALL machines
        cfg_a = EnvConfig(n_machines=5, n_jobs=5, avg_operations_per_job=4)
        inst_a = generate_instance(cfg_a, 404)
        c_ref_a = compute_reference_cmax(inst_a, cfg_a)
        events_a = tuple(
            MachineEvent(timestamp=0.25 * c_ref_a, machine_id=m, kind="DOWN") for m in range(5)
        ) + tuple(
            MachineEvent(timestamp=0.55 * c_ref_a, machine_id=m, kind="UP") for m in range(5)
        )
        sc_a = DynamicScenario(
            base_instance=inst_a,
            initial_active_machines=tuple(range(5)),
            events=events_a,
            c_ref=c_ref_a,
            regime="full_blackout",
        )
        for pol in (
            PPOEpochPolicy(ppo_model, num_samples=1),
            PPOEpochPolicy(ppo_model, num_samples=4, temperature=0.7),
            MaskedRandomEpochPolicy(base_seed=404),
            HeuristicEpochPolicy("ECT"),
            HeuristicEpochPolicy("EST_GAP"),
        ):
            res = run_dynamic_episode(sc_a, pol, cfg_a, env_pool=pool)
            assert res.n_starvation_fast_forwards >= 1
            assert verify_dynamic_schedule(inst_a, sc_a.initial_active_machines, events_a, res) == []

        # Case B: Sparse eligibility + high multi-machine temporary outage (triggers mid-epoch starvation)
        cfg_b = EnvConfig(
            n_machines=8,
            n_jobs=8,
            avg_operations_per_job=5,
            min_eligible_machines=1,
            connection_drop_prob=0.80,
        )
        for seed in (505, 506, 507):
            inst_b = generate_instance(cfg_b, seed)
            c_ref_b = compute_reference_cmax(inst_b, cfg_b)
            # Knock out 6 of 8 machines in overlapping temporary outages
            events_b = tuple(
                MachineEvent(timestamp=0.10 * c_ref_b, machine_id=m, kind="DOWN") for m in range(6)
            ) + tuple(
                MachineEvent(timestamp=0.40 * c_ref_b, machine_id=m, kind="UP") for m in range(6)
            )
            sc_b = DynamicScenario(
                base_instance=inst_b,
                initial_active_machines=tuple(range(8)),
                events=events_b,
                c_ref=c_ref_b,
                regime="sparse_outage",
            )
            for pol in (
                PPOEpochPolicy(ppo_model, num_samples=1),
                PPOEpochPolicy(ppo_model, num_samples=4, temperature=0.7),
                HeuristicEpochPolicy("MOR"),
            ):
                res = run_dynamic_episode(sc_b, pol, cfg_b, env_pool=pool)
                assert (
                    verify_dynamic_schedule(inst_b, sc_b.initial_active_machines, events_b, res) == []
                )
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# Gate 5: Null-Event Split Drift Report
# ---------------------------------------------------------------------------
def test_null_event_split_drift_report(ppo_model, capsys):
    ppo = PPOEpochPolicy(ppo_model, num_samples=1)
    pool = DynamicEnvPool()
    configs = (
        ("25x15x8", FULL_SCALE_ENV, (1000042, 1000043, 1000044, 1000045, 1000046)),
        ("12x24x6", EnvConfig(n_machines=12, n_jobs=24, avg_operations_per_job=6), (100, 101, 102)),
    )
    all_abs_drifts = []
    try:
        for label, cfg, seeds in configs:
            for seed in seeds:
                inst = generate_instance(cfg, seed)
                c_ref = compute_reference_cmax(inst, cfg)
                t1 = 0.5 * c_ref
                sc = DynamicScenario(
                    base_instance=inst,
                    initial_active_machines=tuple(range(inst.n_machines)),
                    events=(),
                    c_ref=c_ref,
                    regime="null_split",
                )
                r_static = run_dynamic_episode(sc, ppo, cfg, env_pool=pool)
                r_split = run_dynamic_episode(sc, ppo, cfg, extra_checkpoints=(t1,), env_pool=pool)
                assert verify_dynamic_schedule(inst, sc.initial_active_machines, (), r_split) == []
                assert r_split.n_epochs == 2
                drift_pct = (r_split.makespan - r_static.makespan) / r_static.makespan * 100.0
                all_abs_drifts.append(abs(drift_pct))
                print(
                    f"[Gate 5] {label} seed={seed} t1={t1:.2f} | "
                    f"static={r_static.makespan:.3f} split={r_split.makespan:.3f} "
                    f"delta={drift_pct:+.3f}%"
                )
        mean_abs = float(np.mean(all_abs_drifts))
        max_abs = float(np.max(all_abs_drifts))
        print(f"[Gate 5] Summary: mean|drift|={mean_abs:.3f}%, max|drift|={max_abs:.3f}%")
        assert max_abs < 5.0
    finally:
        pool.close()
