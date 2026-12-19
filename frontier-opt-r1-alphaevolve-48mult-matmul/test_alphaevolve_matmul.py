"""Unit and numerical parity tests for AlphaEvolve-48 and Strassen-Winograd-CSE."""

import math
import numpy as np
import pytest

from alphaevolve_444_data import get_alphaevolve_444_factors, verify_exact_integer_tensor
from sim import (
    ALPHAEVOLVE_CSE_ADDS_4X4,
    ALPHAEVOLVE_RAW_ADDS_4X4,
    OpCounter,
    exact_op_counts_4k,
    matmul_alphaevolve_48,
    matmul_naive_recursive,
    matmul_strassen,
    matmul_winograd_cse,
    probe_ill_conditioned_stability,
    probe_mod2_lifted_failure,
)


def test_exact_integer_gaussian_tensor_identity():
    """Verify (2U) (x) (2V) (x) (2W) == 8 * T_<4,4,4> with zero rounding error."""
    assert verify_exact_integer_tensor() is True
    U, V, W = get_alphaevolve_444_factors()
    assert U.shape == (16, 48)
    assert V.shape == (16, 48)
    assert W.shape == (16, 48)


@pytest.mark.parametrize("seed", [1, 42, 2026])
def test_alphaevolve_48_4x4_complex_parity_and_mult_count(seed):
    """Verify exact <1e-12 parity and exactly 48 complex multiplications on 4x4 matrices."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    B = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    C_ref = A @ B

    c_raw, c_cse = OpCounter(), OpCounter()
    C_raw = matmul_alphaevolve_48(A, B, c_raw, use_cse=False)
    C_cse = matmul_alphaevolve_48(A, B, c_cse, use_cse=True)

    assert np.max(np.abs(C_raw - C_ref)) < 1e-12
    assert np.max(np.abs(C_cse - C_ref)) < 1e-12
    assert c_raw.mults == 48
    assert c_cse.mults == 48
    assert c_cse.adds == ALPHAEVOLVE_CSE_ADDS_4X4 < ALPHAEVOLVE_RAW_ADDS_4X4 == c_raw.adds


def test_alphaevolve_48_real_matrices_exact_zero_imag():
    """Real inputs produce exact real outputs (imaginary residual < 1e-14)."""
    rng = np.random.default_rng(7)
    A = rng.standard_normal((4, 4)).astype(np.complex128)
    B = rng.standard_normal((4, 4)).astype(np.complex128)
    C = matmul_alphaevolve_48(A, B, use_cse=True)
    assert np.max(np.abs(C.real - (A.real @ B.real))) < 1e-13
    assert np.max(np.abs(C.imag)) < 1e-14


def test_winograd_cse_15_adds_vs_strassen_18_adds():
    """Verify Winograd-CSE matches Strassen & naive to <1e-12 with 15 vs 18 adds per 2x2."""
    rng = np.random.default_rng(99)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    B = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    C_ref = A @ B

    c_str, c_win = OpCounter(), OpCounter()
    C_str = matmul_strassen(A, B, c_str)
    C_win = matmul_winograd_cse(A, B, c_win)

    assert np.max(np.abs(C_str - C_ref)) < 1e-12
    assert np.max(np.abs(C_win - C_ref)) < 1e-12
    assert c_str.mults == c_win.mults == 49
    assert c_str.adds == 198
    assert c_win.adds == 165  # 33 fewer additions per 4x4 block (-16.67%)


def test_recursive_16x16_all_algorithms_parity_and_counts():
    """Verify depth-2 (16x16) exact parity (<1e-12) and live op-counts for all 4 algorithms."""
    rng = np.random.default_rng(123)
    A = rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16))
    B = rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16))
    C_ref = A @ B

    c_n, c_s, c_w, c_ae = OpCounter(), OpCounter(), OpCounter(), OpCounter()
    assert np.max(np.abs(matmul_naive_recursive(A, B, c_n) - C_ref)) < 1e-12
    assert np.max(np.abs(matmul_strassen(A, B, c_s) - C_ref)) < 1e-12
    assert np.max(np.abs(matmul_winograd_cse(A, B, c_w) - C_ref)) < 1e-12
    assert np.max(np.abs(matmul_alphaevolve_48(A, B, c_ae, use_cse=True) - C_ref)) < 1e-12

    assert c_ae.mults == 48**2 == 2304
    assert c_s.mults == c_w.mults == 49**2 == 2401
    assert c_n.mults == 64**2 == 4096
    assert c_w.adds == 10725 < 12870 == c_s.adds


def test_asymptotic_exponents_and_recurrence_monotonicity():
    """Verify log_4(48) < log_2(7) < 3 and strict multiplication dominance for k=1..8."""
    assert math.log(48, 4) < math.log(7, 2) < 3.0
    for k in range(1, 9):
        ops = exact_op_counts_4k(k)
        assert ops["alphaevolve_48_cse"]["mults"] < ops["strassen_49"]["mults"] < ops["naive_64"]["mults"]
        assert ops["winograd_cse_49"]["adds"] < ops["strassen_49"]["adds"]
        assert ops["alphaevolve_48_cse"]["adds"] < ops["alphaevolve_48_raw"]["adds"]


def test_ill_conditioned_stability_and_mod2_graveyard():
    """Verify stability at kappa=1e6 and O(1) failure of naive mod-2 lifted decomposition."""
    stab = probe_ill_conditioned_stability(cond=1e6, seed=2026)
    assert stab["alphaevolve_48_rel_err"] < 1e-13
    assert stab["winograd_cse_rel_err"] < 1e-13
    assert probe_mod2_lifted_failure(seed=2026) > 1.0
