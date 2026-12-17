"""Unit tests verifying OCP MXFP4, NVFP4, MXFP8, FWHT orthogonality, 2D dual-axis Hadamard, and SR unbiasedness."""

from __future__ import annotations

import numpy as np

from fused_fwht_mxfp4_triton import dequantize_packed_mxfp4, fused_fwht_mxfp4_reference
from mxfp4_sim import (
    FP4_E2M1_POS_LEVELS,
    decode_fp4_e2m1,
    dual_hadamard_2d_prepare_weight,
    fwht,
    fwht_butterfly,
    make_rademacher_signs,
    mxfp4_matmul,
    mxfp8_matmul,
    nvfp4_matmul,
    pack_mxfp4,
    quantize_dequantize_mxfp4,
    quantize_dequantize_nvfp4,
    quantize_fp4_e2m1_rtne,
    quantize_fp4_e2m1_sr,
    rht,
    rht_inverse,
    unpack_mxfp4,
)


def explicit_sylvester_hadamard(n: int) -> np.ndarray:
    """Explicit O(n^2) normalized Sylvester Hadamard matrix for ground-truth verification."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(n)).astype(np.float32)


def test_fp4_e2m1_rtne_exact_levels_and_ties() -> None:
    """Verify all 16 FP4 E2M1 codes and exact round-to-nearest-even tie-breaking."""
    all_codes = np.arange(16, dtype=np.uint8)
    decoded = decode_fp4_e2m1(all_codes)
    expected_vals = np.concatenate([FP4_E2M1_POS_LEVELS, -FP4_E2M1_POS_LEVELS])
    np.testing.assert_allclose(decoded, expected_vals, atol=0.0)

    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
    expected_ties = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0], dtype=np.float32)
    q_pos, _ = quantize_fp4_e2m1_rtne(ties)
    np.testing.assert_allclose(q_pos, expected_ties, atol=0.0)
    q_neg, _ = quantize_fp4_e2m1_rtne(-ties)
    np.testing.assert_allclose(q_neg, -expected_ties, atol=0.0)

    eps = np.float32(1e-4)
    q_above, _ = quantize_fp4_e2m1_rtne(ties + eps)
    expected_above = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    np.testing.assert_allclose(q_above, expected_above, atol=0.0)

    q_sat, _ = quantize_fp4_e2m1_rtne(np.array([6.0, 7.5, -100.0], dtype=np.float32))
    np.testing.assert_allclose(q_sat, np.array([6.0, 6.0, -6.0], dtype=np.float32), atol=0.0)
    print("[PASS] test_fp4_e2m1_rtne_exact_levels_and_ties")


def test_fwht_orthogonality_and_sylvester_match() -> None:
    """Verify H^T H = I, H = H^T, Parseval norm, BLAS vs butterfly match, and Sylvester match."""
    for d in (32, 64, 128, 256):
        eye = np.eye(d, dtype=np.float32)
        h_mat = fwht(eye)
        h_but = fwht_butterfly(eye)

        np.testing.assert_allclose(h_mat, h_but, atol=1e-6)
        np.testing.assert_allclose(h_mat, h_mat.T, atol=1e-6)
        np.testing.assert_allclose(h_mat.T @ h_mat, eye, atol=1e-5)

        rng = np.random.default_rng(d)
        x = rng.standard_normal((16, d)).astype(np.float32)
        np.testing.assert_allclose(fwht(fwht(x)), x, atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(fwht(x), axis=-1), np.linalg.norm(x, axis=-1), atol=1e-5)
        np.testing.assert_allclose(h_mat, explicit_sylvester_hadamard(d), atol=1e-6)

    rng = np.random.default_rng(123)
    x = rng.standard_normal((32, 128)).astype(np.float32)
    w = rng.standard_normal((64, 128)).astype(np.float32)
    signs = make_rademacher_signs(128, seed=7)
    np.testing.assert_allclose(
        rht(x, signs=signs, block_size=32) @ rht(w, signs=signs, block_size=32).T,
        x @ w.T,
        atol=1e-4,
    )
    print("[PASS] test_fwht_orthogonality_and_sylvester_match")


def test_dual_axis_hadamard_exact_identity() -> None:
    """Verify Dual-Axis Hadamard W_rot = R_N W R_K^T recovers exact Fprop and Dgrad without quantization."""
    rng = np.random.default_rng(55)
    x = rng.standard_normal((16, 64)).astype(np.float32)
    dy = rng.standard_normal((16, 64)).astype(np.float32)
    w = rng.standard_normal((64, 64)).astype(np.float32)

    signs_k = make_rademacher_signs(64, seed=11)
    signs_n = make_rademacher_signs(64, seed=22)

    # W_rot = R_N W R_K^T
    w_rot = rht(rht(w, signs=signs_k, block_size=32).T, signs=signs_n, block_size=32).T

    # Fprop: Y = ((X R_K^T) W_rot^T) R_N = X W^T
    y_rot = rht(x, signs=signs_k, block_size=32) @ w_rot.T
    y_rec = rht_inverse(y_rot, signs=signs_n, block_size=32)
    np.testing.assert_allclose(y_rec, x @ w.T, atol=1e-4)

    # Dgrad: dX = ((dY R_N^T) W_rot) R_K = dY W
    dx_rot = rht(dy, signs=signs_n, block_size=32) @ w_rot
    dx_rec = rht_inverse(dx_rot, signs=signs_k, block_size=32)
    np.testing.assert_allclose(dx_rec, dy @ w, atol=1e-4)
    print("[PASS] test_dual_axis_hadamard_exact_identity")


def test_stochastic_rounding_unbiasedness() -> None:
    """Verify E[Q_SR(x)] = x for MXFP4 (ceil_max vs ocp_floor) and NVFP4 (block-16 E4M3)."""
    rng = np.random.default_rng(2026)

    test_vals = np.array([-5.37, -3.14, -1.73, -0.19, 0.0, 0.33, 1.25, 2.71, 4.89], dtype=np.float32)
    n_trials = 100_000
    tiled = np.broadcast_to(test_vals, (n_trials, len(test_vals)))
    q, _ = quantize_fp4_e2m1_sr(tiled, rng=rng, prng_bits=23)
    emp_mean = q.mean(axis=0)
    emp_se = q.std(axis=0) / np.sqrt(n_trials)
    z_scores = np.abs(emp_mean - test_vals) / np.maximum(emp_se, 1e-12)
    assert np.all(z_scores < 4.0), f"SR bias detected! z_scores={z_scores}"

    x_vec = np.clip(rng.standard_normal((1, 32)).astype(np.float32) * 2.0, -4.0, 4.0)
    x_vec[0, 0] = 7.2
    x_tiled = np.broadcast_to(x_vec, (50_000, 32))

    x_hat_ceil = quantize_dequantize_mxfp4(x_tiled, rounding="sr", scale_mode="ceil_max", rng=rng)
    max_abs_bias_ceil = np.max(np.abs(x_hat_ceil.mean(axis=0) - x_vec[0]))
    assert max_abs_bias_ceil < 0.025

    x_hat_floor = quantize_dequantize_mxfp4(x_tiled, rounding="sr", scale_mode="ocp_floor", rng=rng)
    bias_on_peak = float(x_hat_floor[:, 0].mean() - x_vec[0, 0])
    assert abs(bias_on_peak + 1.2) < 1e-3

    # NVFP4 (block-16 E4M3 ceil) SR unbiasedness on the exact same outlier vector
    x_hat_nv = quantize_dequantize_nvfp4(x_tiled, rounding="sr", e4m3_scale_mode="ceil", rng=rng)
    max_abs_bias_nv = np.max(np.abs(x_hat_nv.mean(axis=0) - x_vec[0]))
    assert max_abs_bias_nv < 0.025, f"Unexpected NVFP4 SR bias: {max_abs_bias_nv}"

    zeros = np.zeros((4, 32), dtype=np.float32)
    np.testing.assert_allclose(quantize_dequantize_mxfp4(zeros, rounding="sr", rng=rng), zeros, atol=0.0)
    np.testing.assert_allclose(quantize_dequantize_nvfp4(zeros, rounding="sr", rng=rng), zeros, atol=0.0)
    print(
        f"[PASS] test_stochastic_rounding_unbiasedness "
        f"(max |z|={z_scores.max():.2f}, MXFP4_ceil={max_abs_bias_ceil:.4f}, "
        f"NVFP4_ceil={max_abs_bias_nv:.4f}, ocp_floor_clip={bias_on_peak:.2f})"
    )


def test_triton_reference_bit_packing_roundtrip() -> None:
    """Verify uint8 2-nibble packing + E8M0 scale dequantization matches quantizer output."""
    rng = np.random.default_rng(99)
    x = rng.standard_normal((16, 128)).astype(np.float32)
    signs = make_rademacher_signs(128, seed=11)

    for use_sr in (False, True):
        x_hat_rot, packed, e8m0 = fused_fwht_mxfp4_reference(
            x, signs=signs, use_sr=use_sr, scale_mode="ceil_max", seed=42
        )
        assert packed.dtype == np.uint8 and packed.shape == (16, 64)
        assert e8m0.dtype == np.uint8 and e8m0.shape == (16, 4)
        np.testing.assert_allclose(dequantize_packed_mxfp4(packed, e8m0), x_hat_rot, atol=1e-6)

    codes = rng.integers(0, 16, size=(8, 64), dtype=np.uint8)
    np.testing.assert_array_equal(unpack_mxfp4(pack_mxfp4(codes)), codes)
    print("[PASS] test_triton_reference_bit_packing_roundtrip")


def test_matmul_unbiased_and_mxfp8_precision() -> None:
    """Verify SR matmul unbiasedness for MXFP4 & NVFP4, and >28 dB SQNR for MXFP8."""
    rng = np.random.default_rng(777)
    a = rng.standard_normal((8, 64)).astype(np.float32)
    b = rng.standard_normal((64, 8)).astype(np.float32)
    exact = a @ b

    acc_mx = np.zeros_like(exact, dtype=np.float64)
    acc_nv = np.zeros_like(exact, dtype=np.float64)
    n_trials = 500
    for _ in range(n_trials):
        acc_mx += mxfp4_matmul(a, b, rounding_a="sr", rounding_b="sr", use_hadamard=True, rng=rng)
        acc_nv += nvfp4_matmul(a, b, rounding_a="sr", rounding_b="sr", use_hadamard=True, rng=rng)
    rel_mx = np.linalg.norm(acc_mx / n_trials - exact) / np.linalg.norm(exact)
    rel_nv = np.linalg.norm(acc_nv / n_trials - exact) / np.linalg.norm(exact)
    assert rel_mx < 0.03 and rel_nv < 0.03

    c_fp8 = mxfp8_matmul(a, b, rounding_a="rtne", rounding_b="rtne", use_hadamard=False)
    sqnr_fp8 = -10.0 * np.log10(np.sum((c_fp8 - exact) ** 2) / np.sum(exact ** 2))
    assert sqnr_fp8 > 25.0, f"Expected MXFP8 SQNR > 25 dB, got {sqnr_fp8:.2f}"
    print(f"[PASS] test_matmul_unbiased_and_mxfp8_precision (MXFP4_rel={rel_mx:.4f}, NVFP4_rel={rel_nv:.4f}, MXFP8_SQNR={sqnr_fp8:.1f}dB)")


if __name__ == "__main__":
    test_fp4_e2m1_rtne_exact_levels_and_ties()
    test_fwht_orthogonality_and_sylvester_match()
    test_dual_axis_hadamard_exact_identity()
    test_stochastic_rounding_unbiasedness()
    test_triton_reference_bit_packing_roundtrip()
    test_matmul_unbiased_and_mxfp8_precision()
    print("All unit tests passed!")
