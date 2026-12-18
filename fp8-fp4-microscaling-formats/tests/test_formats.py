"""Deterministic bit-level and quantitative test suite for FP8/MX/NVFP4 formats."""

from __future__ import annotations

import math
import numpy as np
import pytest

from distributions import (
    make_gaussian,
    make_llm_channel_outlier,
    make_llm_weight,
    make_student_t,
    make_wide_dynamic_range_gradient,
)
from formats import (
    E8M0_NAN_CODE,
    FP4_E2M1,
    FP6_E2M3,
    FP6_E3M2,
    FP8_E4M3,
    FP8_E5M2,
    decode_e8m0,
    decode_float,
    encode_e8m0,
    encode_float,
    quantize_dequantize_scalar,
)
from quantizers import (
    apply_rademacher_hadamard,
    effective_bits_per_element,
    invert_rademacher_hadamard,
    make_rademacher_signs,
    quantize_fp8_channel,
    quantize_fp8_tensor,
    quantize_fp8_tile,
    quantize_mx,
    quantize_nvfp4,
    quantize_with_hadamard,
    quantized_gemm_rel_error,
    sqnr_db,
)


@pytest.mark.parametrize(
    "spec,expected_max,expected_min_sub,expected_n_codes",
    [
        (FP4_E2M1, 6.0, 0.5, 16),
        (FP6_E3M2, 28.0, 0.0625, 64),
        (FP6_E2M3, 7.5, 0.125, 64),
        (FP8_E4M3, 448.0, 2.0 ** -9, 256),
        (FP8_E5M2, 57344.0, 2.0 ** -16, 256),
    ],
)
def test_exhaustive_bit_exact_roundtrip(spec, expected_max, expected_min_sub, expected_n_codes):
    """Every finite bit-code in every format must decode and re-encode bit-identically."""
    assert spec.max_normal == expected_max
    assert spec.min_subnormal == expected_min_sub
    assert len(spec.decode_lut) == expected_n_codes

    all_codes = np.arange(expected_n_codes, dtype=np.uint8)
    decoded = decode_float(all_codes, spec)

    finite_mask = np.isfinite(decoded)
    re_encoded = encode_float(decoded[finite_mask], spec, saturate=True)
    assert np.array_equal(re_encoded, all_codes[finite_mask])

    # Positive finite values must be strictly increasing
    assert np.all(np.diff(spec.pos_vals) > 0.0)


def test_fp8_special_values_e4m3_and_e5m2():
    # E4M3FN: no Inf, 0x7F and 0xFF are NaN, 0x7E is +448.0, 0xFE is -448.0
    assert math.isnan(decode_float(np.uint8(0x7F), FP8_E4M3))
    assert math.isnan(decode_float(np.uint8(0xFF), FP8_E4M3))
    assert decode_float(np.uint8(0x7E), FP8_E4M3) == 448.0
    assert decode_float(np.uint8(0xFE), FP8_E4M3) == -448.0
    assert not np.any(np.isinf(FP8_E4M3.decode_lut))

    # E5M2: 0x7C is +Inf, 0xFC is -Inf, 0x7D..0x7F are NaN, 0x7B is +57344.0
    assert decode_float(np.uint8(0x7C), FP8_E5M2) == np.inf
    assert decode_float(np.uint8(0xFC), FP8_E5M2) == -np.inf
    assert decode_float(np.uint8(0x7B), FP8_E5M2) == 57344.0
    for nan_code in (0x7D, 0x7E, 0x7F, 0xFD, 0xFE, 0xFF):
        assert math.isnan(decode_float(np.uint8(nan_code), FP8_E5M2))

    # Non-saturating overflow to Inf at 61440.0 for E5M2
    assert decode_float(encode_float(np.array([61440.0]), FP8_E5M2, saturate=False), FP8_E5M2)[0] == np.inf
    assert decode_float(encode_float(np.array([61440.0]), FP8_E5M2, saturate=True), FP8_E5M2)[0] == 57344.0


def test_fp4_e2m1_rtne_ties_to_even():
    # Exact midpoints between adjacent FP4 E2M1 values
    midpoints = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -5.0])
    expected = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, -0.0, -1.0, -4.0])
    got = quantize_dequantize_scalar(midpoints, FP4_E2M1)
    assert np.array_equal(got, expected)
    # Sign of -0.0 preserved
    assert np.signbit(got[7])


def test_e8m0_exhaustive_roundtrip():
    codes = np.arange(255, dtype=np.uint8)
    vals = decode_e8m0(codes)
    assert vals[127] == 1.0
    assert vals[128] == 2.0
    assert vals[126] == 0.5
    assert np.array_equal(encode_e8m0(vals, mode="ceil"), codes)
    assert np.array_equal(encode_e8m0(vals, mode="floor"), codes)
    assert math.isnan(decode_e8m0(np.array([E8M0_NAN_CODE]))[0])


def test_rademacher_fwht_orthogonality_and_gemm_invariance():
    rng = np.random.default_rng(99)
    X = rng.standard_normal((16, 128))
    W = rng.standard_normal((24, 128))
    for h_size in (16, 32, 64, 128):
        signs = make_rademacher_signs(h_size, seed=2026)
        X_rot = apply_rademacher_hadamard(X, h_size, signs)
        X_rec = invert_rademacher_hadamard(X_rot, h_size, signs)
        assert float(np.max(np.abs(X - X_rec))) < 1e-13
        W_rot = apply_rademacher_hadamard(W, h_size, signs)
        assert float(np.max(np.abs((X @ W.T) - (X_rot @ W_rot.T)))) < 1e-12


def test_effective_bits_metadata_accounting():
    assert math.isclose(effective_bits_per_element(4, 8, 32), 4.25)
    assert math.isclose(effective_bits_per_element(6, 8, 32), 6.25)
    assert math.isclose(effective_bits_per_element(8, 8, 32), 8.25)
    assert math.isclose(effective_bits_per_element(4, 8, 8), 5.0)
    assert math.isclose(effective_bits_per_element(4, 8, 16, 32, 131072), 4.5 + 32.0 / 131072.0)
    assert math.isclose(effective_bits_per_element(8, 32, 128 * 128), 8.0 + 32.0 / 16384.0)


def test_dead_ends_and_dominance_invariants():
    shape = (64, 512)
    X_g = make_gaussian(shape, seed=42)
    X_t3 = make_student_t(shape, df=3.0, seed=42)
    X_out = make_llm_channel_outlier(shape, outlier_frac=0.02, outlier_sigma=12.0, seed=42)
    W = make_llm_weight((64, 512), seed=123)
    G = make_wide_dynamic_range_gradient(shape, seed=77)

    # 1. NVFP4 (E4M3 scale) beats MXFP4 (E8M0 scale) by >2.5 dB at equal B=32 on heavy-tailed Student-t
    sq_mx32_t3 = sqnr_db(X_t3, quantize_mx(X_t3, FP4_E2M1, block_size=32, e8m0_mode="ceil").dequant)
    sq_nv32_t3 = sqnr_db(X_t3, quantize_nvfp4(X_t3, block_size=32).dequant)
    assert (sq_nv32_t3 - sq_mx32_t3) > 2.5

    # 2. MXFP4 raw collapses under +/-12sigma outliers; Hadamard-32 recovers >4 dB and cuts GEMM error >20%
    q_mx4 = lambda z, clip_alpha=1.0: quantize_mx(z, FP4_E2M1, block_size=32, e8m0_mode="ceil", clip_alpha=clip_alpha)
    sq_raw = sqnr_db(X_out, q_mx4(X_out).dequant)
    sq_had = sqnr_db(X_out, quantize_with_hadamard(X_out, q_mx4, hadamard_size=32).dequant)
    assert (sq_had - sq_raw) > 4.0
    err_raw = quantized_gemm_rel_error(X_out, W, q_mx4, q_mx4, hadamard_size=None)
    err_had = quantized_gemm_rel_error(X_out, W, q_mx4, q_mx4, hadamard_size=32)
    assert err_had < 0.80 * err_raw

    # 3. Dead end: B=8 E8M0 (5.0 eff bits) is Pareto-dominated by NVFP4 B=16 (4.5 eff bits) AND MXFP6-E2M3 B=32 in SQNR/bit
    r_mx4_b8 = quantize_mx(X_g, FP4_E2M1, block_size=8, e8m0_mode="ceil")
    r_nv4_b16 = quantize_nvfp4(X_g, block_size=16)
    r_mx6_b32 = quantize_mx(X_g, FP6_E2M3, block_size=32, e8m0_mode="ceil")
    sq_mx4_b8 = sqnr_db(X_g, r_mx4_b8.dequant)
    sq_nv4_b16 = sqnr_db(X_g, r_nv4_b16.dequant)
    sq_mx6_b32 = sqnr_db(X_g, r_mx6_b32.dequant)
    assert r_mx4_b8.effective_bits == 5.0
    assert r_nv4_b16.effective_bits < r_mx4_b8.effective_bits
    assert sq_nv4_b16 > sq_mx4_b8
    assert (sq_mx6_b32 / r_mx6_b32.effective_bits) > (sq_mx4_b8 / r_mx4_b8.effective_bits)

    # 4. Dead end: E4M3 per-tensor underflow collapse (>25% UF) on wide-dynamic-range backward gradients
    r_e4_t = quantize_fp8_tensor(G, FP8_E4M3)
    r_e5_t = quantize_fp8_tensor(G, FP8_E5M2)
    r_mxe4 = quantize_mx(G, FP8_E4M3, block_size=32, e8m0_mode="ceil")
    assert r_e4_t.underflow_rate > 0.25
    assert r_e5_t.underflow_rate < 0.01
    assert r_mxe4.underflow_rate < 0.001

    # 5. DeepSeek-V3 1x128 / 128x128 tile FP8 E4M3 beats per-tensor FP8 E4M3 on outlier tensors
    r_tile = quantize_fp8_tile(X_out, FP8_E4M3, (1, 128))
    r_tens = quantize_fp8_tensor(X_out, FP8_E4M3)
    assert sqnr_db(X_out, r_tile.dequant) > sqnr_db(X_out, r_tens.dequant) + 1.0
