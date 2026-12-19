"""Pytest suite for frontier-opt-r12-chebyshev-clenshaw-recurrence."""

from __future__ import annotations

import numpy as np
import pytest

from sim import (
    build_sparse_graph_laplacian,
    cheb_clenshaw_eval,
    cheb_forward_eval,
    cheb_monomial_eval,
    cheb_naive_recompute_eval,
    cheb_trig_oracle,
    chebnet_clenshaw_filter,
    chebnet_eigendecomp_filter,
)


@pytest.mark.parametrize("deg", [0, 1, 2, 10, 50])
def test_clenshaw_exact_equivalence_across_degrees(deg: int) -> None:
    """Clenshaw matches forward Chebyshev summation and cos(k arccos x) across n=0,1,2,10,50."""
    rng = np.random.default_rng(100 + deg)
    coeffs = rng.uniform(-1.0, 1.0, size=deg + 1) / (1.0 + 0.1 * np.arange(deg + 1))
    x = np.linspace(-1.0, 1.0, 401)
    y_clen, mults, ws = cheb_clenshaw_eval(coeffs, x)
    y_fwd, _, _ = cheb_forward_eval(coeffs, x)
    y_trig = cheb_trig_oracle(coeffs, x)

    assert np.max(np.abs(y_clen - y_fwd)) < 1e-13
    assert np.max(np.abs(y_clen - y_trig)) < 2e-13
    assert mults == deg
    assert ws == 2


def test_boundary_identities_plus_minus_one() -> None:
    """Verify T_k(1) = 1 and T_k(-1) = (-1)^k via Clenshaw for k = 0..40."""
    x = np.array([-1.0, 1.0])
    for k in range(41):
        c = np.zeros(k + 1, dtype=np.float64)
        c[k] = 1.0
        vals, _, _ = cheb_clenshaw_eval(c, x)
        assert abs(vals[1] - 1.0) < 1e-14
        expected_neg = 1.0 if (k % 2 == 0) else -1.0
        assert abs(vals[0] - expected_neg) < 1e-14


def test_parity_symmetry_reflection() -> None:
    """Verify T_k(-x) = (-1)^k T_k(x) on interior points."""
    x = np.linspace(0.05, 0.95, 50)
    for k in [0, 1, 2, 7, 16, 25]:
        c = np.zeros(k + 1, dtype=np.float64)
        c[k] = 1.0
        pos, _, _ = cheb_clenshaw_eval(c, x)
        neg, _, _ = cheb_clenshaw_eval(c, -x)
        sign = 1.0 if (k % 2 == 0) else -1.0
        assert np.max(np.abs(neg - sign * pos)) < 1e-13


def test_monomial_catastrophe_vs_clenshaw_stability_n50() -> None:
    """At n=50, monomial conversion loses all float64 precision while Clenshaw stays near machine eps."""
    ks = np.arange(51, dtype=np.float64)
    coeffs = ((-1.0) ** ks) / (1.0 + 0.15 * ks)
    x = np.linspace(-1.0, 1.0, 501)
    oracle = cheb_trig_oracle(coeffs, x)
    y_clen, _, _ = cheb_clenshaw_eval(coeffs, x)
    y_mono, max_coeff = cheb_monomial_eval(coeffs, x)

    err_clen = float(np.max(np.abs(y_clen - oracle)))
    err_mono = float(np.max(np.abs(y_mono - oracle)))
    assert max_coeff > 1e14
    assert err_clen < 2e-13
    assert err_mono > 1.0
    assert err_mono / max(err_clen, 1e-16) > 1e8


def test_linear_op_count_vs_naive_quadratic() -> None:
    """Clenshaw uses exact n mults vs O(n^2) naive per-term recomputation."""
    n = 40
    coeffs = np.ones(n + 1, dtype=np.float64) / (n + 1)
    x = np.linspace(-1.0, 1.0, 31)
    y_clen, clen_mults, clen_ws = cheb_clenshaw_eval(coeffs, x)
    y_naive, naive_mults = cheb_naive_recompute_eval(coeffs, x)

    assert np.max(np.abs(y_clen - y_naive)) < 1e-13
    assert clen_mults == n
    assert naive_mults > 10 * clen_mults
    assert clen_ws == 2


def test_o1_workspace_independent_of_degree() -> None:
    """Clenshaw workspace remains constant (2 registers) while forward basis grows as n+1."""
    x = np.array([-0.5, 0.25, 0.75])
    for n in [5, 20, 60]:
        coeffs = np.ones(n + 1, dtype=np.float64)
        _, _, clen_ws = cheb_clenshaw_eval(coeffs, x)
        _, _, fwd_ws = cheb_forward_eval(coeffs, x)
        assert clen_ws == 2
        assert fwd_ws == n + 1


def test_chebnet_clenshaw_matches_eigendecomp_exact() -> None:
    """Matrix-vector ChebNet Clenshaw filter matches O(N^3) eigendecomposition to < 1e-13."""
    N, F, K = 160, 8, 12
    L_csr, L_dense = build_sparse_graph_laplacian(n_nodes=N, avg_deg=6, seed=7)
    rng = np.random.default_rng(7)
    X = rng.standard_normal((N, F))
    theta = np.exp(-0.2 * np.arange(K + 1)) * np.cos(0.5 * np.arange(K + 1))

    Y_eig = chebnet_eigendecomp_filter(L_dense, X, theta)
    Y_clen, spmm_count, extra_bufs = chebnet_clenshaw_filter(L_csr, X, theta)

    assert np.max(np.abs(Y_clen - Y_eig)) < 1e-13
    assert spmm_count == K
    assert extra_bufs == 2


def test_chebnet_degree_zero_and_one_closed_forms() -> None:
    """Verify K=0 gives theta_0 X and K=1 gives theta_0 X + theta_1 L_tilde X."""
    L_csr, L_dense = build_sparse_graph_laplacian(n_nodes=64, avg_deg=4, seed=11)
    rng = np.random.default_rng(11)
    X = rng.standard_normal((64, 4))

    y0, spmm0, _ = chebnet_clenshaw_filter(L_csr, X, np.array([2.5]))
    assert spmm0 == 0
    assert np.max(np.abs(y0 - 2.5 * X)) < 1e-14

    y1, spmm1, _ = chebnet_clenshaw_filter(L_csr, X, np.array([1.25, -0.75]))
    assert spmm1 == 1
    assert np.max(np.abs(y1 - (1.25 * X - 0.75 * (L_dense @ X)))) < 1e-14
