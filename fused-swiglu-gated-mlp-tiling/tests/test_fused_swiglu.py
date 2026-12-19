"""Unit and parity tests for `fused-swiglu-gated-mlp-tiling`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import SMEM_CAP_BYTES, run_all_benchmarks, verify_exact_swiglu_mlp_parity


def test_exact_fp64_swiglu_mlp_parity() -> None:
    p = verify_exact_swiglu_mlp_parity(seed=2026)
    assert p["alg1_max_err"] < 1e-13
    assert p["alg2_max_err"] < 1e-13


def test_zero_intermediate_4d_hbm_traffic() -> None:
    for r in run_all_benchmarks():
        a1, a2, d1, d2 = r["alg1"], r["alg2"], r["d1"], r["d2"]
        assert a1.intermediate_hbm_bytes == 0
        assert a2.intermediate_hbm_bytes == 0
        assert d1.intermediate_hbm_bytes == 3 * d2.intermediate_hbm_bytes


def test_shared_x_cuts_activation_hbm_over_9x() -> None:
    for r in run_all_benchmarks():
        a1, a2 = r["alg1"], r["alg2"]
        assert a2.activation_hbm_bytes < a1.activation_hbm_bytes
        assert a2.hbm_act_traffic_reduction_vs_d1 >= 9.0


def test_full_dff_staging_overflows_228kb_smem() -> None:
    for r in run_all_benchmarks():
        a1, a2, d3 = r["alg1"], r["alg2"], r["d3"]
        assert a1.smem_stage_bytes <= SMEM_CAP_BYTES and not a1.smem_overflow
        assert a2.smem_stage_bytes <= SMEM_CAP_BYTES and not a2.smem_overflow
        assert d3.smem_stage_bytes > SMEM_CAP_BYTES and d3.smem_overflow


def test_fused_strictly_improves_arithmetic_intensity() -> None:
    for r in run_all_benchmarks():
        a2, d1, d2 = r["alg2"], r["d1"], r["d2"]
        assert a2.arithmetic_intensity > d2.arithmetic_intensity > d1.arithmetic_intensity


def test_fused_beats_all_three_dead_ends_on_latency() -> None:
    for r in run_all_benchmarks():
        a2, d1, d2, d3 = r["alg2"], r["d1"], r["d2"], r["d3"]
        assert a2.latency_us < d1.latency_us
        assert a2.latency_us < d2.latency_us
        assert d3.latency_us / a2.latency_us >= 2.0
