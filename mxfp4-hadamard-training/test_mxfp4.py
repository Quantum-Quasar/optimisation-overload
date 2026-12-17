"""Unit tests verifying OCP MXFP4 spec, FWHT orthogonality, SR unbiasedness, and bit-packing."""

from __future__ import annotations

import numpy as np

from fused_fwht_mxfp4_triton import dequantize_packed_mxfp4, fused_fwht_mxfp4_reference
from mxfp4_sim import (
    FP4_E2M1_POS_LEVELS,
    decode_fp4_e2m1,
    fwht,
    make_rademacher_signs,
    mxfp4_matmul,
    pack_mxfp4,
    quantize_dequantize_mxfp4,
    quantize_fp4_e2m1_rtne,
    quantize_fp4_e2m1_sr,
    rht,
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
    # All 16 codes round-trip
    all_codes = np.arange(16, dtype=np.uint8)
    decoded = decode_fp4_e2m1(all_codes)
    expected_vals = np.concatenate([FP4_E2M1_POS_LEVELS, -FP4_E2M1_POS_LEVELS])
    np.testing.assert_allclose(decoded, expected_vals, atol=0.0)

    # Exact midpoint ties MUST round to even-indexed levels: 0.0, 1.0, 2.0, 4.0
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
    expected_ties = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0], dtype=np.float32)
    q_pos, _ = quantize_fp4_e2m1_rtne(ties)
    np.testing.assert_allclose(q_pos, expected_ties, atol=0.0)

    q_neg, _ = quantize_fp4_e2m1_rtne(-ties)
    np.testing.assert_allclose(q_neg, -expected_ties, atol=0.0)

    # Just above/below midpoints
    eps = np.float32(1e-4)
    q_above, _ = quantize_fp4_e2m1_rtne(ties + eps)
    expected_above = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    np.testing.assert_allclose(q_above, expected_above, atol=0.0)

    # Saturation above 6.0
    q_sat, _ = quantize_fp4_e2m1_rtne(np.array([6.0, 7.5, -100.0], dtype=np.float32))
    np.testing.assert_allclose(q_sat, np.array([6.0, 6.0, -6.0], dtype=np.float32), atol=0.0)
    print("[PASS] test_fp4_e2m1_rtne_exact_levels_and_ties")


def test_fwht_orthogonality_and_sylvester_match() -> None:
    """Verify H^T H = I, H = H^T, Parseval energy preservation, and Sylvester equivalence."""
    for d in (32, 64, 128, 256):
        eye = np.eye(d, dtype=np.float32)
        h_mat = fwht(eye)  # rows are H @ e_i = H_i

        # Symmetry: H = H^T
        np.testing.assert_allclose(h_mat, h_mat.T, atol=1e-6)
        # Orthogonality: H^T H = I
        gram = h_mat.T @ h_mat
        np.testing.assert_allclose(gram, eye, atol=1e-5)
        # Involutory: H(H(x)) = x
        rng = np.random.default_rng(d)
        x = rng.standard_normal((16, d)).astype(np.float32)
        np.testing.assert_allclose(fwht(fwht(x)), x, atol=1e-5)
        # Parseval's theorem: ||Hx||_2 = ||x||_2
        np.testing.assert_allclose(np.linalg.norm(fwht(x), axis=-1), np.linalg.norm(x, axis=-1), atol=1e-5)
        # Exact match against Sylvester construction
        h_ref = explicit_sylvester_hadamard(d)
        np.testing.assert_allclose(h_mat, h_ref, atol=1e-6)

    # Rademacher-Hadamard GEMM invariance: (X R^T)(W R^T)^T == X W^T
    rng = np.random.default_rng(123)
    x = rng.standard_normal((32, 128)).astype(np.float32)
    w = rng.standard_normal((64, 128)).astype(np.float32)
    signs = make_rademacher_signs(128, seed=7)
    y_exact = x @ w.T
    y_rot = rht(x, signs=signs, block_size=32) @ rht(w, signs=signs, block_size=32).T
    np.testing.assert_allclose(y_rot, y_exact, atol=1e-4)
    print("[PASS] test_fwht_orthogonality_and_sylvester_match")


def test_stochastic_rounding_unbiasedness() -> None:
    """Verify E[Q_SR(x)] = x statistically and confirm ceil_max vs ocp_floor clipping behavior."""
    rng = np.random.default_rng(2026)

    # 1. Scalar grid test across all E2M1 intervals (including non-uniform [2,3] and [4,6])
    test_vals = np.array([-5.37, -3.14, -1.73, -0.19, 0.0, 0.33, 1.25, 2.71, 4.89], dtype=np.float32)
    n_trials = 100_000
    tiled = np.broadcast_to(test_vals, (n_trials, len(test_vals)))
    q, _ = quantize_fp4_e2m1_sr(tiled, rng=rng, prng_bits=23)
    emp_mean = q.mean(axis=0)
    emp_se = q.std(axis=0) / np.sqrt(n_trials)
    z_scores = np.abs(emp_mean - test_vals) / np.maximum(emp_se, 1e-12)
    assert np.all(z_scores < 4.0), f"SR bias detected! z_scores={z_scores}, diff={emp_mean - test_vals}"

    # 2. Block-32 MXFP4 SR unbiasedness under `ceil_max` (zero clipping)
    x_vec = np.clip(rng.standard_normal((1, 32)).astype(np.float32) * 2.0, -4.0, 4.0)
    x_vec[0, 0] = 7.2  # Deliberately in (6, 8) to stress E8M0 scale boundary!
    x_tiled = np.broadcast_to(x_vec, (50_000, 32))

    x_hat_ceil = quantize_dequantize_mxfp4(x_tiled, rounding="sr", scale_mode="ceil_max", rng=rng)
    max_abs_bias_ceil = np.max(np.abs(x_hat_ceil.mean(axis=0) - x_vec[0]))
    assert max_abs_bias_ceil < 0.025, f"Unexpected bias under ceil_max: {max_abs_bias_ceil}"

    # 3. Demonstrate that `ocp_floor` clips values in (6*2^X, 8*2^X), causing non-zero bias on x=7.2
    #    For amax = 7.2: floor(log2(7.2)) - 2 = 0 -> scale = 1.0 -> 7.2 clips to 6.0 (bias = -1.2).
    x_hat_floor = quantize_dequantize_mxfp4(x_tiled, rounding="sr", scale_mode="ocp_floor", rng=rng)
    bias_on_peak = float(x_hat_floor[:, 0].mean() - x_vec[0, 0])
    assert abs(bias_on_peak + 1.2) < 1e-3, f"Expected -1.2 clipping bias on 7.2 under ocp_floor, got {bias_on_peak}"

    # 4. Zero-block safety
    zeros = np.zeros((4, 32), dtype=np.float32)
    z_hat = quantize_dequantize_mxfp4(zeros, rounding="sr", scale_mode="ceil_max", rng=rng)
    np.testing.assert_allclose(z_hat, zeros, atol=0.0)
    print(
        f"[PASS] test_stochastic_rounding_unbiasedness "
        f"(max |z|={z_scores.max():.2f}, ceil_max bias={max_abs_bias_ceil:.4f}, "
        f"ocp_floor peak clip bias={bias_on_peak:.2f})"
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

        reconstructed = dequantize_packed_mxfp4(packed, e8m0)
        np.testing.assert_allclose(reconstructed, x_hat_rot, atol=1e-6)

    # Also verify standalone pack/unpack
    codes = rng.integers(0, 16, size=(8, 64), dtype=np.uint8)
    np.testing.assert_array_equal(unpack_mxfp4(pack_mxfp4(codes)), codes)
    print("[PASS] test_triton_reference_bit_packing_roundtrip")


def test_mxfp4_matmul_unbiased_with_sr() -> None:
    """Verify E[Q_SR(A R^T) Q_SR(B^T R^T)^T] == A @ B (independent SR on A and B)."""
    rng = np.random.default_rng(777)
    a = rng.standard_normal((8, 64)).astype(np.float32)
    b = rng.standard_normal((64, 8)).astype(np.float32)
    exact = a @ b

    acc = np.zeros_like(exact, dtype=np.float64)
    n_trials = 1000
    for _ in range(n_trials):
        acc += mxfp4_matmul(
            a, b, rounding_a="sr", rounding_b="sr", use_hadamard=True,
            hadamard_block_size=32, scale_mode="ceil_max", rng=rng
        )
    emp_mean = acc / n_trials
    rel_err = np.linalg.norm(emp_mean - exact) / np.linalg.norm(exact)
    assert rel_err < 0.02, f"Expected unbiased SR matmul, got rel_err={rel_err:.4f}"
    print(f"[PASS] test_mxfp4_matmul_unbiased_with_sr (1000-trial rel_err={rel_err:.4f})")


if __name__ == "__main__":
    test_fp4_e2m1_rtne_exact_levels_and_ties()
    test_fwht_orthogonality_and_sylvester_match()
    test_stochastic_rounding_unbiasedness()
    test_triton_reference_bit_packing_roundtrip()
    test_mxfp4_matmul_unbiased_with_sr()
    print("All unit tests passed!")
