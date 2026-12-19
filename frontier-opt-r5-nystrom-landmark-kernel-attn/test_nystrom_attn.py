"""Pytest suite for Pivoted-Cholesky Nyström Kernel Attention."""

from __future__ import annotations

import numpy as np

from sim import (
    analytical_exact_flops,
    analytical_nystrom_flops,
    exact_kernel_attention,
    iterative_moore_penrose_pinv,
    make_clustered_tokens,
    nystrom_pivoted_attention,
    nystrom_uniform_attention,
    pivoted_cholesky_landmarks,
    probe_pinv_truncation,
    probe_unscaled_pinv_divergence,
    rbf_kernel_matrix,
    verify_exact_low_rank_recovery,
)


def test_exact_low_rank_psd_recovery() -> None:
    """When rank(K) <= m, Pivoted-Cholesky Nyström + iterative pinv recovers K to < 1e-12."""
    rel_err = verify_exact_low_rank_recovery(N=256, r=16, seed=42)
    assert rel_err < 1e-12, f"Expected exact recovery < 1e-12, got {rel_err:.2e}"


def test_schur_complement_trace_strictly_monotone() -> None:
    """Every Pivoted-Cholesky step strictly decreases the Schur-complement trace."""
    X, _, sigma = make_clustered_tokens(512, d=64)
    pivots, traces = pivoted_cholesky_landmarks(X, sigma, m=32)
    assert len(pivots) == 32
    assert len(traces) == 33
    for t in range(len(traces) - 1):
        assert traces[t + 1] < traces[t], f"Trace did not strictly decrease at step {t}"
    assert traces[-1] < 0.25 * traces[0]


def test_iterative_moore_penrose_matches_svd_pinv() -> None:
    """GEMM-only Newton-Schulz pseudoinverse matches np.linalg.pinv to < 1e-12."""
    X, _, sigma = make_clustered_tokens(256, d=32)
    pivots, _ = pivoted_cholesky_landmarks(X, sigma, m=32)
    W = rbf_kernel_matrix(X[pivots], X[pivots], sigma)
    Z, iters, resid = iterative_moore_penrose_pinv(W, tol=1e-12, max_iters=60, ridge=1e-8)
    exact = np.linalg.pinv(W + 1e-8 * np.eye(32))
    rel_err = float(np.linalg.norm(Z - exact, ord="fro") / np.linalg.norm(exact, ord="fro"))
    assert rel_err < 1e-12
    assert resid < 1e-12
    assert iters <= 30


def test_pivoted_cholesky_crushes_uniform_on_outliers() -> None:
    """Pivoted-Cholesky Nyström achieves >25x lower attention output error than uniform at m=64."""
    X, V, sigma = make_clustered_tokens(1024, d=64)
    O_exact, _ = exact_kernel_attention(X, V, sigma)
    O_unif, _, _, _ = nystrom_uniform_attention(X, V, sigma, m=64)
    O_piv, _, _, _, _ = nystrom_pivoted_attention(X, V, sigma, m=64)

    o_norm = float(np.linalg.norm(O_exact, ord="fro"))
    err_unif = float(np.linalg.norm(O_exact - O_unif, ord="fro")) / o_norm
    err_piv = float(np.linalg.norm(O_exact - O_piv, ord="fro")) / o_norm
    assert err_piv < 0.02
    assert err_unif / err_piv > 25.0


def test_flop_and_memory_collapse_scaling() -> None:
    """FLOP and memory collapse grow monotonically with N/m, exceeding 100x at N=8192, m=64."""
    m, d = 64, 64
    prev_flop = 0.0
    for N in (512, 1024, 2048, 4096, 8192):
        ratio = analytical_exact_flops(N, d) / analytical_nystrom_flops(N, m, d, ns_iters=22)
        assert ratio > prev_flop
        prev_flop = ratio
    assert prev_flop > 100.0
    assert (8 * 8192 * 8192) / (8 * (8192 * 64 + 64 * 64)) > 125.0


def test_graveyard_unscaled_pinv_and_truncation() -> None:
    """Verifies exact sigma_max >= 2.0 divergence threshold and K=4 truncation failure."""
    div = probe_unscaled_pinv_divergence()
    assert div[0.5] is False
    assert div[1.9] is False
    assert div[2.05] is True
    assert div[4.0] is True

    trunc = probe_pinv_truncation(32)
    assert trunc[4] > 0.5
    assert trunc[20] < 1e-12
