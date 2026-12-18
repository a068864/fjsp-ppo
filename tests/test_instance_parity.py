"""Verify bit/float32 parity with legacy instance generator and async prefetcher."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from config import DEBUG_SCALE_ENV, FULL_SCALE_ENV
from envs.batched_fjsp_env import BatchedFJSPEnv
from envs.instance_gen import (
    InstancePrefetcher,
    generate_instance,
    static_to_fjsp_instance,
)

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "legacy_instances_golden.npz"

# The golden fixture stores float32-duration-derived values. A single float32 ULP
# is ~1.2e-7 relative (and ~1.9e-6 absolute at the 20.0 duration cap), so an
# atol-only check fails whenever torch's vectorized randn/exp (AVX2 vs AVX512
# builds, different CPU generations) rounds one sample differently. rtol=1e-6
# still rejects any real RNG-stream divergence, which shows up as O(1) errors.
FLOAT32_KWARGS = {"rtol": 1e-6, "atol": 1e-6}


def test_golden_fixture_exists():
    assert GOLDEN_PATH.is_file(), f"Missing golden fixture at {GOLDEN_PATH}"


@pytest.mark.parametrize("tag,cfg", [("demo", DEBUG_SCALE_ENV), ("full", FULL_SCALE_ENV)])
def test_instance_generator_matches_legacy_golden_seeds(tag, cfg):
    golden = np.load(GOLDEN_PATH)
    for seed in range(20):
        inst = generate_instance(cfg, seed)
        np.testing.assert_allclose(inst.proc_times, golden[f"{tag}_{seed}_proc"], **FLOAT32_KWARGS)
        np.testing.assert_array_equal(inst.elig_mask, golden[f"{tag}_{seed}_elig"])
        prec = (
            np.array(inst.precedences, dtype=np.int64)
            if inst.precedences
            else np.zeros((0, 2), dtype=np.int64)
        )
        np.testing.assert_array_equal(prec, golden[f"{tag}_{seed}_prec"])
        np.testing.assert_allclose(inst.base_times, golden[f"{tag}_{seed}_base"], **FLOAT32_KWARGS)
        np.testing.assert_allclose(inst.efficiency, golden[f"{tag}_{seed}_eff"], **FLOAT32_KWARGS)

        fjsp_inst = static_to_fjsp_instance(generate_instance(cfg, seed))
        np.testing.assert_allclose(fjsp_inst.proc_times, golden[f"{tag}_{seed}_proc"], **FLOAT32_KWARGS)
        np.testing.assert_array_equal(fjsp_inst.eligibility, golden[f"{tag}_{seed}_elig"])


def test_batched_env_reset_matches_golden():
    golden = np.load(GOLDEN_PATH)
    benv = BatchedFJSPEnv(
        DEBUG_SCALE_ENV,
        n_envs=1,
        seed=0,
        device="cpu",
        auto_reset=False,
        use_prefetcher=False,
    )
    try:
        for seed in (0, 5, 19):
            benv.reset(seeds=[seed])
            inst = benv.get_instance(0)
            np.testing.assert_allclose(inst.proc_times, golden[f"demo_{seed}_proc"], **FLOAT32_KWARGS)
            np.testing.assert_array_equal(inst.eligibility, golden[f"demo_{seed}_elig"])
    finally:
        benv.close()


def test_instance_prefetcher_produces_valid_distinct_instances():
    pf = InstancePrefetcher(DEBUG_SCALE_ENV, seed=99, prefetch_size=8)
    try:
        a = pf.get()
        b = pf.get()
        assert a.n_operations == DEBUG_SCALE_ENV.n_operations
        assert b.n_operations == DEBUG_SCALE_ENV.n_operations
        assert not np.allclose(a.base_times, b.base_times)
    finally:
        pf.close()
