"""Unit and numerical-stability tests for Gauss 3M and Higham-stabilized complex GEMM."""

import numpy as np
import pytest

from sim import (
    benchmark_fp32_skew_catastrophe,
    complex_matmul_4m,
    complex_matmul_gauss3m_formA,
    complex_matmul_gauss3m_formB,
    complex_matmul_higham_3m,
    higham_amplification_factors,
)


@pytest.mark.parametrize("shape", [(32, 64, 48), (128, 128, 128), (64, 256, 32)])
def test_gauss3m_formA_and_formB_exact_fp64_parity(shape):
    M, K, N = shape
    rng = np.random.default_rng(M + K + N)
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((M, K))
    C = rng.standard_normal((K, N))
    D = rng.standard_normal((K, N))

    Z_ref = (A + 1j * B) @ (C + 1j * D)
    re_A, im_A = complex_matmul_gauss3m_formA(A, B, C, D)
    re_B, im_B = complex_matmul_gauss3m_formB(A, B, C, D)

    err_A = np.linalg.norm((re_A + 1j * im_A) - Z_ref) / np.linalg.norm(Z_ref)
    err_B = np.linalg.norm((re_B + 1j * im_B) - Z_ref) / np.linalg.norm(Z_ref)
    assert err_A < 1e-12
    assert err_B < 1e-12


def test_non_commutative_exact_integer_equivalence():
    rng = np.random.default_rng(19)
    A = rng.integers(-50, 50, size=(24, 24), dtype=np.int64)
    B = rng.integers(-50, 50, size=(24, 24), dtype=np.int64)
    C = rng.integers(-50, 50, size=(24, 24), dtype=np.int64)
    D = rng.integers(-50, 50, size=(24, 24), dtype=np.int64)

    re4, im4 = complex_matmul_4m(A, B, C, D)
    reA, imA = complex_matmul_gauss3m_formA(A, B, C, D)
    reB, imB = complex_matmul_gauss3m_formB(A, B, C, D)

    assert np.array_equal(reA, re4) and np.array_equal(imA, im4)
    assert np.array_equal(reB, re4) and np.array_equal(imB, im4)


def test_exact_25pct_gemm_flop_reduction_formula():
    for N in (128, 256, 512, 1024):
        gemm_4m = 4 * (2 * N ** 3)
        gemm_3m = 3 * (2 * N ** 3)
        assert (gemm_4m - gemm_3m) / gemm_4m == pytest.approx(0.25)
        # Total FLOPs including additions still strictly lower for all N >= 2
        assert (gemm_3m + 5 * N ** 2) < (gemm_4m + 2 * N ** 2)


def test_opposite_side_skew_higham_picks_formA_and_preserves_3m():
    rng = np.random.default_rng(55)
    A = rng.standard_normal((64, 64)) * 1e10
    B = rng.standard_normal((64, 64))
    C = rng.standard_normal((64, 64))
    D = rng.standard_normal((64, 64)) * 1e10

    amp_A, amp_B = higham_amplification_factors(A, B, C, D)
    assert amp_A < 10.0 and amp_B > 1e8

    re_ref, im_ref = complex_matmul_4m(A, B, C, D)
    re_B, _ = complex_matmul_gauss3m_formB(A, B, C, D)
    re_H, im_H, path = complex_matmul_higham_3m(A, B, C, D)

    # Form B suffers catastrophic cancellation on Re, while Higham selects 3M-FormA cleanly
    assert np.linalg.norm(re_B - re_ref) / np.linalg.norm(re_ref) > 1e-6
    assert path == "3M-FormA"
    assert np.linalg.norm(re_H - re_ref) / np.linalg.norm(re_ref) < 1e-12
    assert np.linalg.norm(im_H - im_ref) / np.linalg.norm(im_ref) < 1e-12


def test_same_side_extreme_skew_triggers_higham_4m_fallback():
    rng = np.random.default_rng(66)
    A = rng.standard_normal((64, 64)) * 1e10
    B = rng.standard_normal((64, 64))
    C = rng.standard_normal((64, 64)) * 1e10
    D = rng.standard_normal((64, 64))

    re_ref, im_ref = complex_matmul_4m(A, B, C, D)
    _, im_A = complex_matmul_gauss3m_formA(A, B, C, D)
    re_H, im_H, path = complex_matmul_higham_3m(A, B, C, D)

    # Unguarded Form A loses >10 digits on Im; Higham falls back to 4M
    assert np.linalg.norm(im_A - im_ref) / np.linalg.norm(im_ref) > 1e-6
    assert path == "4M-Fallback"
    assert np.linalg.norm(im_H - im_ref) / np.linalg.norm(im_ref) < 1e-12


def test_fp32_moderate_skew_catastrophe():
    err_3m, err_4m = benchmark_fp32_skew_catastrophe(N=128, seed=7)
    assert err_3m > 1e-3
    assert err_4m < 1e-5
