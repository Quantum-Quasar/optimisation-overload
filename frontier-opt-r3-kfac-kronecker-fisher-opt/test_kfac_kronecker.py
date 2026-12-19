"""Pytest suite for K-FAC & Shampoo Kronecker-Factored Preconditioning."""

from __future__ import annotations

import numpy as np
import pytest

from sim import (
    analytical_kfac_flops_factored,
    analytical_kfac_flops_materialized,
    analytical_shampoo_flops_coupled_ns,
    analytical_shampoo_flops_materialized,
    coupled_newton_schulz_inv_sqrt,
    kfac_factored,
    kfac_materialized,
    make_spd_fisher_factors,
    memory_bytes_factored_fp64,
    memory_bytes_materialized_fp64,
    probe_ns_iteration_truncation,
    probe_unscaled_ns_divergence,
    shampoo_coupled_ns,
    shampoo_materialized_eigh,
    vec,
)


def test_kfac_exact_kronecker_equivalence() -> None:
    """(A ⊗ B)^{-1} vec(G) == vec(B^{-1} G A^{-1}) to < 1e-12 across d=8,16,24,32."""
    for d in (8, 16, 24, 32):
        A, B, G = make_spd_fisher_factors(d)
        mat = kfac_materialized(A, B, G)
        fac = kfac_factored(A, B, G)
        err = float(np.max(np.abs(mat - fac)))
        assert err < 1e-12, f"d={d}: K-FAC max error {err:.2e} >= 1e-12"


def test_kfac_residual_satisfies_kronecker_system() -> None:
    """Factored solution X satisfies (A ⊗ B) vec(X) == vec(G) to machine precision."""
    A, B, G = make_spd_fisher_factors(16)
    X = kfac_factored(A, B, G)
    lhs = np.kron(A, B) @ vec(X)
    rhs = vec(G)
    assert float(np.max(np.abs(lhs - rhs))) < 1e-12


def test_shampoo_coupled_ns_exact_equivalence() -> None:
    """Coupled Newton-Schulz B^{-1/2} G A^{-1/2} matches materialized eigh(A ⊗ B)^{-1/2} < 1e-12."""
    for d in (8, 16, 24, 32):
        A, B, G = make_spd_fisher_factors(d)
        mat = shampoo_materialized_eigh(A, B, G)
        ns_out, iters = shampoo_coupled_ns(A, B, G)
        err = float(np.max(np.abs(mat - ns_out)))
        assert err < 1e-12, f"d={d}: Shampoo NS max error {err:.2e} >= 1e-12"
        assert iters <= 20, f"d={d}: expected rapid quadratic convergence, got {iters} iters"


def test_coupled_ns_matrix_square_property() -> None:
    """Z = M^{-1/2} from Coupled Newton-Schulz satisfies Z @ M @ Z == I to < 1e-12."""
    A, _, _ = make_spd_fisher_factors(64)
    A_inv_sqrt, iters, resid = coupled_newton_schulz_inv_sqrt(A)
    ident_err = float(np.max(np.abs(A_inv_sqrt @ A @ A_inv_sqrt - np.eye(64))))
    assert ident_err < 1e-12
    assert resid < 1e-13
    assert iters <= 15


def test_complexity_and_memory_collapse_monotonic() -> None:
    """FLOP and memory ratios grow as O(d^3) and O(d^2), hitting >1M FLOPx and 32768x mem at d=256."""
    prev_flop = 0.0
    prev_mem = 0.0
    for d in (8, 16, 32, 64, 100, 128, 256):
        kf_ratio = analytical_kfac_flops_materialized(d) / analytical_kfac_flops_factored(d)
        sh_ratio = analytical_shampoo_flops_materialized(d) / analytical_shampoo_flops_coupled_ns(d, 13)
        mem_ratio = memory_bytes_materialized_fp64(d) / memory_bytes_factored_fp64(d)
        assert kf_ratio > prev_flop
        assert mem_ratio > prev_mem
        assert sh_ratio > 10.0
        prev_flop = kf_ratio
        prev_mem = mem_ratio

    assert memory_bytes_materialized_fp64(256) // memory_bytes_factored_fp64(256) == 32768
    assert analytical_kfac_flops_materialized(256) / analytical_kfac_flops_factored(256) > 1_000_000.0


def test_graveyard_unscaled_ns_and_truncation_boundaries() -> None:
    """Verifies the exact spectral basin failure modes and quadratic truncation cliff."""
    basin = probe_unscaled_ns_divergence()
    assert basin[0.5] == "converged_exact"
    assert basin[2.5] == "converged_exact"
    assert basin[3.0] == "collapsed_zero"
    assert basin[4.0] == "sign_flip_ascent"
    assert basin[5.5] == "diverged_nan"

    trunc = probe_ns_iteration_truncation(32)
    assert trunc[4] > 1.0, "K=4 must still have large error"
    assert trunc[12] < 1e-12, "K=12 must reach machine precision via quadratic convergence"


def test_undamped_rank1_fisher_singular() -> None:
    """Undamped rank-1 outer product A = x x^T is singular and fails Cholesky."""
    x = np.ones((8, 1), dtype=np.float64)
    A_singular = x @ x.T
    with pytest.raises(np.linalg.LinAlgError):
        kfac_factored(A_singular, np.eye(8), np.eye(8))
