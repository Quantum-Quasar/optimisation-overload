"""Pytest suite for Compounded BitNet 1.58-bit TL1 LUT + AWQ + RMSNorm Absorption Super-Kernel."""

from __future__ import annotations

import numpy as np
import pytest

from sim import (
    bitnet_ternary_quantize,
    build_tl1_lut,
    compute_awq_scales,
    explicit_ternary_gemm,
    generate_outlier_workload,
    pack_2bit_bytes,
    pack_5trit_bytes,
    pack_tl1_pairs,
    prequant_fused_rmsnorm_awq,
    rmsnorm_dense_baseline,
    run_full_ablation,
    tl1_lut_gemm,
)


def test_rmsnorm_and_awq_prequant_exact_invariance() -> None:
    wl = generate_outlier_workload(batch=64, d_in=128, d_out=128, outlier_scale=50.0, seed=11)
    y_base, _ = rmsnorm_dense_baseline(wl)
    w_abs = wl.gamma[:, None] * wl.w
    s_awq, _ = compute_awq_scales(wl.x, w_abs, eps=wl.eps)
    y_fused, _ = prequant_fused_rmsnorm_awq(wl, s_awq)
    assert float(np.max(np.abs(y_base - y_fused))) < 1e-12


def test_tl1_9entry_lut_all_nine_combinations_exact() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((16, 2))
    lut = build_tl1_lut(x)  # (16, 1, 9)
    for w0 in (-1, 0, 1):
        for w1 in (-1, 0, 1):
            idx = (w0 + 1) * 3 + (w1 + 1)
            expected = w0 * x[:, 0] + w1 * x[:, 1]
            np.testing.assert_allclose(lut[:, 0, idx], expected, atol=1e-14, rtol=0.0)


def test_tl1_lut_gemm_matches_explicit_ternary_exact() -> None:
    rng = np.random.default_rng(19)
    x = rng.standard_normal((48, 128))
    q_w = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(128, 96))
    w_scale = rng.uniform(0.1, 2.0, size=(96,))
    packed = pack_tl1_pairs(q_w)

    y_lut, mults, _ = tl1_lut_gemm(x, packed, w_scale)
    y_ref = explicit_ternary_gemm(x, q_w, w_scale)
    assert mults == 0
    assert float(np.max(np.abs(y_lut - y_ref))) < 1e-12


def test_awq_outlier_channel_mse_collapse_over_3x() -> None:
    m = run_full_ablation(batch=128, d_in=256, d_out=256, outlier_scale=50.0, seed=101)
    assert m["outlier_mse_reduction"] > 3.0
    assert m["mse_compounded"] < m["mse_unscaled"]
    assert m["outlier_zero_rate_unscaled"] > 0.95
    assert m["outlier_zero_rate_awq"] < 0.60


def test_zero_inner_weight_mults_accounting() -> None:
    m = run_full_ablation(batch=64, d_in=128, d_out=128, outlier_scale=50.0, seed=42)
    assert m["naive_weight_mults"] == 64 * 128 * 128
    assert m["tl1_inner_weight_mults"] == 0


def test_weight_compression_2bit_8x_and_5trit_10x() -> None:
    rng = np.random.default_rng(33)
    q_w = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(512, 512))
    fp16_bytes = q_w.size * 2
    b2 = pack_2bit_bytes(q_w)
    b5 = pack_5trit_bytes(q_w)
    assert fp16_bytes / b2.nbytes == pytest.approx(8.0)
    assert fp16_bytes / b5.nbytes > 9.99


def test_bitnet_quantizer_strictly_ternary() -> None:
    rng = np.random.default_rng(55)
    w = rng.standard_normal((128, 64))
    q_w, alpha = bitnet_ternary_quantize(w)
    assert set(np.unique(q_w)).issubset({-1, 0, 1})
    assert np.all(alpha > 0.0)


def test_full_target_workload_256_512_512_compounded() -> None:
    m = run_full_ablation(batch=256, d_in=512, d_out=512, outlier_scale=50.0, seed=2026)
    assert m["prequant_max_err"] < 1e-12
    assert m["tl1_vs_explicit_err"] < 1e-12
    assert m["outlier_mse_reduction"] > 3.0
    assert m["tl1_inner_weight_mults"] == 0
    assert m["compression_2bit_x"] >= 8.0
    assert m["t_fused_total_ms"] > 0.0


def test_pack_tl1_pairs_bijective_range() -> None:
    q_w = np.array([[-1, 0, 1], [-1, 1, 0], [1, -1, 1], [0, 0, -1]], dtype=np.int8)
    packed = pack_tl1_pairs(q_w)
    assert packed.shape == (2, 3)
    assert int(packed.min()) >= 0 and int(packed.max()) <= 8
    # Column 0: (-1, -1) -> 0, (1, 0) -> 7
    assert packed[0, 0] == 0
    assert packed[1, 0] == 7
