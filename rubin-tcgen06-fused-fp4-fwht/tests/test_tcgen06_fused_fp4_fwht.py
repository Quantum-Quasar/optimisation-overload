"""
Unit, numerical-parity, and falsification tests for rubin-tcgen06-fused-fp4-fwht.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

import datapath_sim as ds
import pareto_model as pm


def test_fp4_and_fp6_splitplane_bit_exact_roundtrip() -> None:
    fp4 = np.arange(16, dtype=np.uint8)
    assert np.array_equal(ds.unpack_fp4_nibbles(ds.pack_fp4_nibbles(fp4)), fp4)

    fp6 = np.arange(64, dtype=np.uint8)
    p4, p2 = ds.pack_fp6_splitplane(fp6)
    assert p4.size == 32 and p2.size == 16
    assert np.array_equal(ds.unpack_fp6_splitplane(p4, p2), fp6)
    assert ds.FP4_TABLE.size == 16
    assert ds.FP6_TABLE.size == 64
    assert float(np.max(ds.FP6_TABLE)) == 28.0
    assert float(np.max(ds.FP4_TABLE)) == 6.0


def test_signbit_hyscale_disjoint_and_exact_span() -> None:
    ue4 = np.arange(127, dtype=np.uint8)
    ue5 = np.arange(128, 128 + 124, dtype=np.uint8)
    assert set(ue4.tolist()).isdisjoint(set(ue5.tolist()))
    assert np.array_equal(ds.decode_signbit_hyscale(ue4), ds.UE4M3_TABLE)
    assert np.array_equal(ds.decode_signbit_hyscale(ue5), ds.UE5M2_TABLE)
    assert abs((ds.UE5M2_MAX_POS / ds.UE5M2_MIN_POS) / (ds.UE4M3_MAX_POS / ds.UE4M3_MIN_POS) - 16384.0) < 1e-9


def test_fwht32_exact_int_involution_and_fp64_matrix_parity() -> None:
    rng = np.random.default_rng(7)
    v = rng.integers(-500, 500, size=(8, 32), dtype=np.int64)
    assert np.array_equal(ds.fwht32_exact_int_butterfly(ds.fwht32_exact_int_butterfly(v)), 32 * v)

    x = rng.standard_normal((16, 32))
    y_hw, trace = ds.fwht32_hardware_pipeline(x, rademacher_mask=None, bypass_en=False)
    y_ref = x @ ds.fwht32_matrix_reference().T
    assert float(np.max(np.abs(y_hw - y_ref))) < 1e-14
    assert trace.stages == 5
    assert trace.butterflies_per_stage == 16
    assert trace.total_butterflies == 80
    assert trace.total_add_sub_ops == 160
    assert trace.multipliers == 0


def test_fwht32_bypass_mux_zero_butterflies() -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((8, 13))
    y, trace = ds.fwht32_hardware_pipeline(x, bypass_en=True)
    assert np.array_equal(y, x)
    assert trace.stages == 0 and trace.total_butterflies == 0


def test_tmem_bandwidth_multipliers() -> None:
    bw = pm.compute_tmem_bandwidth_multipliers()
    assert bw["FP4-HyScale-B32"]["tmem_bw_mult_vs_fp16"] > 3.76
    assert abs(bw["FP6-E3M2-SplitPlane"]["tmem_bw_mult_vs_fp16"] - (8.0 / 3.0)) < 1e-12
    assert bw["FP4-HyScale-B32"]["tmem_bw_mult_vs_fp8"] > 1.88
    assert abs(bw["FP6-E3M2-SplitPlane"]["tmem_bw_mult_vs_fp8"] - (4.0 / 3.0)) < 1e-12


def test_dead_end_d1_n256_area_explosion() -> None:
    r32 = pm.model_tcgen06_area_overhead(hadamard_n=32, sm_area_mm2=4.20)
    r64 = pm.model_tcgen06_area_overhead(hadamard_n=64, sm_area_mm2=4.20)
    r256 = pm.model_tcgen06_area_overhead(hadamard_n=256, sm_area_mm2=4.20)
    assert r32.within_2pct_budget and r32.sm_area_overhead_pct < 2.0
    assert not r64.within_2pct_budget
    assert not r256.within_2pct_budget and r256.sm_area_overhead_pct > 25.0


def test_dead_end_d2_no_sr_stagnation() -> None:
    d2 = ds.run_dead_end_d2_no_sr_training(seed=123, steps=300)
    assert d2["tcgen06_vosr_small_subspace_mse"] < 0.001
    assert d2["rtne_stagnation_ratio_vs_vosr"] > 20.0


def test_dead_end_d3_e4m3_only_c9_underflow() -> None:
    d3 = ds.run_dead_end_d3_e4m3_only_check(seed=42)
    assert d3["hyscale_underflow_pct"] == 0.0
    assert d3["hyscale_overflow_pct"] == 0.0
    assert d3["e4m3_only_underflow_pct"] > 40.0
    assert d3["hyscale_small_row_sqnr_db"] > d3["e4m3_only_small_row_sqnr_db"] + 15.0


def test_dead_end_d4_no_bypass_small_k() -> None:
    d4 = ds.run_dead_end_d4_no_bypass_check(seed=99)
    assert d4["K=8"]["wasted_mma_compute_pct"] == 75.0
    assert d4["K=16"]["wasted_mma_compute_pct"] == 50.0
    assert d4["K=24"]["wasted_mma_compute_pct"] == 25.0
    assert d4["K=8"]["sqnr_bypass_db"] > 16.0
    assert d4["K=8"]["sqnr_packed_no_bypass_corrupt_db"] < 0.0


def test_w6a4_eliminates_blackwell_batch_crossover_cliff() -> None:
    sweep = pm.run_pareto_frontier_sweep()
    for row in sweep["batch_sweep_w6a4"]:
        assert row["iso_tcgen06_w6a4_us"] < row["b200_fp8_us"]
        assert row["rubin_tcgen06_w6a4_us"] < row["b200_fp8_us"]
        if row["B"] >= 128:
            assert row["b200_w6a16_sw_us"] > row["b200_fp8_us"]
