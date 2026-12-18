"""
silent-data-corruption-sdc-guard/tests/test_sdc_abft.py

Unit, numerical-parity, and falsification tests for Wave 22:
Low-Overhead ABFT Checksums for FP8/FP4 Tensor Core GEMMs Against SDC Bit-Flips.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from sdc_abft import (
    AllOnesABFT,
    FixedThresholdABFT,
    FP8_E4M3_TABLE,
    FP8_E5M2_TABLE,
    RandProjFP32ABFT,
    TileGuardABFT,
    abft_extra_flops,
    abft_overhead_pct,
    dmr_extra_flops,
    gemm_flops,
    inject_antisymmetric_dual_flip,
    inject_bf16_bitflip,
    inject_fp32_bitflip,
    inject_fp8_e4m3_bitflip,
    quantize_bf16,
    quantize_fp4_e2m1,
    quantize_fp8_e4m3,
    simulate_cluster_sdc_recovery,
    tensor_core_gemm,
    tiled_abft_overhead_pct,
)


def test_flop_overhead_inv_n_scaling():
    for N in [512, 1024, 2048, 4096]:
        r = 2
        assert N * abft_extra_flops(N, N, N, r) == 3 * r * gemm_flops(N, N, N)
        assert abft_extra_flops(N, N, N, r) < dmr_extra_flops(N, N, N)
    assert abft_overhead_pct(4096, 4096, 4096, r=2) < 0.15
    assert abft_overhead_pct(512, 512, 512, r=2) < 1.20
    assert tiled_abft_overhead_pct(4096, 4096, 4096, r=2, num_tiles=8) < 0.50


def test_quantizers_and_tables():
    # OCP FP8-E4M3FN: 254 finite codes, max finite = 448.0, 2 NaNs (0x7F, 0xFF)
    assert int(np.sum(np.isfinite(FP8_E4M3_TABLE))) == 254
    assert float(np.nanmax(FP8_E4M3_TABLE)) == 448.0
    assert np.isnan(FP8_E4M3_TABLE[0x7F]) and np.isnan(FP8_E4M3_TABLE[0xFF])

    # OCP FP8-E5M2: 248 finite codes, max finite = 57344.0
    assert int(np.sum(np.isfinite(FP8_E5M2_TABLE))) == 248
    assert float(np.nanmax(np.where(np.isfinite(FP8_E5M2_TABLE), FP8_E5M2_TABLE, np.nan))) == 57344.0

    # BF16 RTNE preserves exact powers of two and rounds within 2^-8 relative error
    rng = np.random.default_rng(7)
    x = rng.standard_normal(1000).astype(np.float32)
    q_bf16 = quantize_bf16(x)
    rel_err = np.abs(q_bf16 - x) / np.maximum(np.abs(x), 1e-30)
    assert float(np.max(rel_err)) <= 2.0 ** -8 + 1e-6

    # MXFP4-E2M1 quantization preserves shape and finite values
    q_fp4 = quantize_fp4_e2m1(x.reshape(10, 100), block_size=32)
    assert q_fp4.shape == (10, 100)
    assert np.all(np.isfinite(q_fp4))


def test_rademacher_continuous_sketch_properties():
    rng = np.random.default_rng(123)
    guard = RandProjFP32ABFT(r=2)
    U = guard.draw_sketch(1024, rng)
    assert U.shape == (2, 1024)
    # Bounded strictly away from zero: |U| in [1.0, 1.5]
    assert float(np.min(np.abs(U))) >= 1.0
    assert float(np.max(np.abs(U))) <= 1.5 + 1e-6
    # Continuous support => distinct entries
    assert len(np.unique(U[0])) == 1024


def test_exact_checksum_linearity_integer_matrices():
    rng = np.random.default_rng(99)
    A = rng.integers(-5, 6, size=(32, 48)).astype(np.float32)
    B = rng.integers(-5, 6, size=(48, 24)).astype(np.float32)
    u = rng.integers(-3, 4, size=(2, 32)).astype(np.float32)
    lhs = (u @ A) @ B
    rhs = u @ (A @ B)
    assert np.array_equal(lhs, rhs)


@pytest.mark.parametrize("in_fmt,out_fmt", [
    ("fp8_e4m3", "fp32"),
    ("fp4_e2m1", "fp32"),
    ("fp8_e4m3", "bf16"),
])
def test_clean_zero_false_positives_across_scales(in_fmt: str, out_fmt: str):
    rng = np.random.default_rng(101)
    guard = RandProjFP32ABFT(r=2, z_alpha=6.0, output_fmt=out_fmt)
    for scale in [1e-2, 1.0, 1e2]:
        A = (rng.standard_normal((64, 128)) * scale).astype(np.float32)
        B = (rng.standard_normal((128, 64)) * scale).astype(np.float32)
        Aq, Bq, C = tensor_core_gemm(A, B, input_fmt=in_fmt, output_fmt=out_fmt)
        res = guard.check(Aq, Bq, C, rng)
        assert not res.detected, f"Unexpected FP at scale={scale}, max_ratio={res.max_ratio}"


def test_single_bitflip_detection_and_nan_handling():
    rng = np.random.default_rng(202)
    guard = RandProjFP32ABFT(r=2, z_alpha=6.0, output_fmt="fp32")
    A = rng.standard_normal((64, 128)).astype(np.float32)
    B = rng.standard_normal((128, 64)).astype(np.float32)
    Aq, Bq, C = tensor_core_gemm(A, B, input_fmt="fp8_e4m3", output_fmt="fp32")

    # Test sign bit (31) and every exponent bit (23..30)
    r_i, c_j = 10, 20
    while abs(float(C[r_i, c_j])) < 0.5:
        r_i = (r_i + 1) % 64
    for bit in [31, 30, 29, 28, 27, 26, 25, 24, 23]:
        C_bad = inject_fp32_bitflip(C, r_i, c_j, bit)
        res = guard.check(Aq, Bq, C_bad, rng)
        assert res.detected, f"Missed FP32 bit {bit} flip!"

    # Explicit NaN injection must be flagged
    C_nan = C.copy()
    C_nan[5, 7] = np.nan
    res_nan = guard.check(Aq, Bq, C_nan, rng)
    assert res_nan.detected and res_nan.has_nonfinite


def test_fp8_bitflip_injector_and_detection():
    rng = np.random.default_rng(303)
    guard = RandProjFP32ABFT(r=2, z_alpha=6.0, output_fmt="fp32")
    A = rng.standard_normal((64, 128)).astype(np.float32)
    B = rng.standard_normal((128, 64)).astype(np.float32)
    Aq, Bq, C = tensor_core_gemm(A, B, input_fmt="fp8_e4m3", output_fmt="fp32")
    C_bad = inject_fp8_e4m3_bitflip(C, 3, 9, bit_pos=7)  # sign flip in FP8
    assert guard.check(Aq, Bq, C_bad, rng).detected


def test_tileguard_detects_and_recovers_only_corrupted_tile():
    rng = np.random.default_rng(404)
    tg = TileGuardABFT(tile_rows=64, r=2, z_alpha=6.0, output_fmt="bf16")
    A = rng.standard_normal((256, 128)).astype(np.float32)
    B = rng.standard_normal((128, 64)).astype(np.float32)
    Aq, Bq, C = tensor_core_gemm(A, B, input_fmt="fp8_e4m3", output_fmt="bf16")

    # Inject catastrophic exponent flip in tile 2 (rows 128..191)
    r_i, c_j = 140, 15
    while abs(float(C[r_i, c_j])) < 2.0:
        r_i += 1
    C_bad = inject_bf16_bitflip(C, r_i, c_j, bit_pos=13)
    res = tg.check_and_recover(Aq, Bq, C_bad, rng)
    assert res.detected
    assert res.recomputed_tiles == [2]
    assert res.recovered_clean
    assert np.array_equal(res.C_clean, C)


def test_dead_end_all_ones_misses_antisymmetric_dual_flips():
    rng = np.random.default_rng(505)
    all_ones = AllOnesABFT(output_fmt="fp32")
    rand_guard = RandProjFP32ABFT(r=2, z_alpha=6.0, output_fmt="fp32")
    A = rng.standard_normal((64, 128)).astype(np.float32)
    B = rng.standard_normal((128, 64)).astype(np.float32)
    Aq, Bq, C = tensor_core_gemm(A, B, input_fmt="fp8_e4m3", output_fmt="fp32")

    C_dual = inject_antisymmetric_dual_flip(C, 4, 29, 11, delta=12.5)
    assert not all_ones.check(Aq, Bq, C_dual).detected
    assert rand_guard.check(Aq, Bq, C_dual, rng).detected


def test_dead_end_fixed_threshold_fails_both_regimes():
    rng = np.random.default_rng(606)
    # Tight fixed threshold false-alarms on clean K=8192 BF16 GEMM
    A_big = rng.standard_normal((32, 8192)).astype(np.float32)
    B_big = rng.standard_normal((8192, 32)).astype(np.float32)
    Aq_b, Bq_b, C_b = tensor_core_gemm(A_big, B_big, input_fmt="bf16", output_fmt="bf16")
    assert FixedThresholdABFT(tau_fixed=1e-2).check(Aq_b, Bq_b, C_b, rng).detected

    # Loose fixed threshold misses sign flip on small-scale layer
    A_sm = (rng.standard_normal((32, 64)) * 0.05).astype(np.float32)
    B_sm = (rng.standard_normal((64, 32)) * 0.05).astype(np.float32)
    Aq_s, Bq_s, C_s = tensor_core_gemm(A_sm, B_sm, input_fmt="fp8_e4m3", output_fmt="fp32")
    C_s_bad = inject_fp32_bitflip(C_s, 3, 5, 31)
    assert not FixedThresholdABFT(tau_fixed=10.0).check(Aq_s, Bq_s, C_s_bad, rng).detected


def test_cluster_goodput_simulation():
    sim = simulate_cluster_sdc_recovery(seed=42)
    assert sim["randproj_abft_rollback"].effective_goodput_pct > 99.5
    assert sim["dmr_2x"].effective_goodput_pct == 50.0
    assert sim["loss_spike_only"].effective_goodput_pct < 90.0
    assert sim["randproj_abft_rollback"].wasted_gpu_hours < sim["loss_spike_only"].wasted_gpu_hours / 100.0
