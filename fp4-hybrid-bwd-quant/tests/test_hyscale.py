"""Unit and numerical-parity tests for fp4-hybrid-bwd-quant."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from formats_hyscale import (
    FP4_DECODE_LUT,
    UE4M3_FINITE,
    UE4M3_MAX,
    UE4M3_MIN_NORMAL,
    UE5M2_FINITE,
    UE5M2_MAX,
    UE5M2_MIN_SUBNORMAL,
    compute_dynabias_tensor_scale,
    compute_sqnr_db,
    decode_fp4,
    decode_signbit_hyscale,
    dual_axis_hadamard_2d,
    encode_fp4_rtne,
    encode_fp4_sr,
    encode_signbit_hyscale,
    encode_ue4m3,
    encode_ue5m2,
    quantize_fp4_block,
    rademacher_hadamard_matrix,
)
from training_sim import (
    make_dense_gaussian_tensor,
    make_outlier_12sigma_tensor,
    make_wide_grad_tensor,
)


def test_fp4_exhaustive_roundtrip():
    for code in range(16):
        val = FP4_DECODE_LUT[code]
        re_code = int(encode_fp4_rtne(np.array([val]))[0])
        assert float(decode_fp4(np.array([re_code]))[0]) == float(val)


def test_signbit_hyscale_exhaustive_finite_codes():
    # All 127 UE4M3 finite codes
    for c in range(127):
        v = float(UE4M3_FINITE[c])
        assert int(encode_ue4m3(np.array([v]), mode="nearest")[0]) == c
    # All 124 UE5M2 finite codes
    for c in range(124):
        v = float(UE5M2_FINITE[c])
        assert int(encode_ue5m2(np.array([v]), mode="nearest")[0]) == c


def test_signbit_hyscale_bit7_routing_and_zero_overhead():
    scales = np.array([0.0, UE5M2_MIN_SUBNORMAL, 1e-3, UE4M3_MIN_NORMAL, 10.0, UE4M3_MAX, 1000.0, UE5M2_MAX])
    codes = encode_signbit_hyscale(scales, mode="ceil")
    decoded = decode_signbit_hyscale(codes)
    # Bit 7 == 0 for 0 and [2^-6, 448]; bit 7 == 1 for (0, 2^-6) and (448, 57344]
    assert (codes[0] & 0x80) == 0
    assert (codes[1] & 0x80) == 0x80
    assert (codes[2] & 0x80) == 0x80
    assert (codes[3] & 0x80) == 0
    assert (codes[4] & 0x80) == 0
    assert (codes[5] & 0x80) == 0
    assert (codes[6] & 0x80) == 0x80
    assert (codes[7] & 0x80) == 0x80
    assert np.all(decoded >= scales)


def test_dynabias_eliminates_9_decade_underflow():
    g_wide = make_wide_grad_tensor(rows=128, cols=256, min_exp10=-7.0, max_exp10=2.0, seed=42)
    hy16 = quantize_fp4_block(g_wide, method="dynabias_hyscale", block_size=16, hadamard_seed=101)
    nv16 = quantize_fp4_block(g_wide, method="nvfp4_e4m3", block_size=16, hadamard_seed=101)

    assert hy16.scale_underflow_rate == 0.0
    assert hy16.scale_overflow_rate == 0.0
    assert hy16.effective_bits_per_elem == 4.5
    assert nv16.scale_underflow_rate > 0.35
    assert compute_sqnr_db(g_wide[:50], hy16.dequant[:50]) > 19.0
    assert compute_sqnr_db(g_wide[:50], nv16.dequant[:50]) < 5.0


def test_dead_end_global_loss_scaling_fails_on_wide_grads():
    g_wide = make_wide_grad_tensor(rows=128, cols=256, min_exp10=-7.0, max_exp10=2.0, seed=42)
    ls = quantize_fp4_block(
        g_wide, method="nvfp4_loss_scale", block_size=16, hadamard_seed=101, global_loss_scale=1000.0
    )
    assert ls.scale_overflow_rate > 0.25
    assert compute_sqnr_db(g_wide, ls.dequant) < 2.0


def test_dead_end_uniform_e5m2_loses_sqnr_on_dense_activations():
    x_dense = make_dense_gaussian_tensor(rows=128, cols=256, seed=44)
    hy = quantize_fp4_block(x_dense, method="dynabias_hyscale", block_size=16)
    e5 = quantize_fp4_block(x_dense, method="uniform_e5m2", block_size=16)
    assert hy.e4m3_block_fraction == 1.0
    assert compute_sqnr_db(x_dense, hy.dequant) > compute_sqnr_db(x_dense, e5.dequant)


def test_vo_sr_unbiasedness_and_variance_bound():
    rng = np.random.default_rng(999)
    # Test non-uniform interval [4.0, 6.0] at x = 4.7
    x = 4.7
    draws = decode_fp4(encode_fp4_sr(np.full(150_000, x), rng))
    exact_var = (x - 4.0) * (6.0 - x)
    assert abs(float(np.mean(draws)) - x) < 0.01
    assert abs(float(np.var(draws)) - exact_var) < 0.01
    assert float(np.var(draws)) <= ((6.0 - 4.0) ** 2) / 4.0 + 0.01


def test_dual_axis_hadamard_exact_invariance():
    q16 = rademacher_hadamard_matrix(16, seed=7)
    q32 = rademacher_hadamard_matrix(32, seed=8)
    rng = np.random.default_rng(10)
    w = rng.standard_normal((64, 32))
    w_rot = dual_axis_hadamard_2d(w, q32, q16)
    w_rec = dual_axis_hadamard_2d(w_rot, q32.T, q16.T)
    assert np.max(np.abs(w - w_rec)) < 1e-12


def test_breaks_at_11_decades_exceeds_theoretical_ceiling():
    g_11 = make_wide_grad_tensor(rows=128, cols=256, min_exp10=-9.0, max_exp10=2.0, seed=45)
    res = quantize_fp4_block(g_11, method="dynabias_hyscale", block_size=16, hadamard_seed=103)
    assert res.scale_underflow_rate > 0.05


def test_hadamard_rescues_12sigma_outliers():
    g_out = make_outlier_12sigma_tensor(rows=128, cols=256, seed=43)
    rot = quantize_fp4_block(g_out, method="dynabias_hyscale", block_size=32, hadamard_seed=102)
    raw = quantize_fp4_block(g_out, method="mxfp4_e8m0", block_size=32, hadamard_seed=None)
    assert compute_sqnr_db(g_out, rot.dequant) > compute_sqnr_db(g_out, raw.dequant) + 4.0
