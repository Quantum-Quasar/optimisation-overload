"""Pytest suite (>=6 thorough tests) for `frontier-opt-r5-cholesky-downdate-hyperbolic`."""

from pathlib import Path
import sys
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    NonPositiveDefiniteError,
    cholesky_rank1_downdate,
    cholesky_rank1_update,
    make_spd_matrix,
    run_benchmark_sweep,
)


def test_givens_update_exact_parity_across_sizes():
    for n in (32, 64, 128, 256):
        A = make_spd_matrix(n, seed=10 + n, diag_boost=2.0)
        L = np.linalg.cholesky(A)
        x = np.random.default_rng(n).standard_normal(n) * 0.4
        A_up = A + np.outer(x, x)
        L_ref = np.linalg.cholesky(A_up)
        L_up = cholesky_rank1_update(L, x)
        assert np.linalg.norm(L_up - L_ref, ord="fro") < 1e-12
        assert np.linalg.norm(L_up @ L_up.T - A_up, ord="fro") < 1e-12
        assert np.all(np.diag(L_up) > 0.0)


def test_hyperbolic_downdate_inverts_update_exactly():
    for n in (32, 64, 128, 256):
        A = make_spd_matrix(n, seed=20 + n, diag_boost=2.0)
        L = np.linalg.cholesky(A)
        x = np.random.default_rng(100 + n).standard_normal(n) * 0.4
        L_up = cholesky_rank1_update(L, x)
        L_back = cholesky_rank1_downdate(L_up, x)
        assert np.linalg.norm(L_back - L, ord="fro") < 1e-12
        assert np.linalg.norm(L_back @ L_back.T - A, ord="fro") < 1e-12


def test_sliding_window_multi_step_update_and_downdate_parity():
    n = 96
    rng = np.random.default_rng(99)
    window_vectors = [rng.standard_normal(n) * 0.25 for _ in range(12)]
    A = 3.0 * np.eye(n)
    for v in window_vectors[:6]:
        A = A + np.outer(v, v)
    L = np.linalg.cholesky(A)

    # Slide window 6 times: add new vector, remove oldest vector
    for step in range(6):
        v_add = window_vectors[6 + step]
        v_rem = window_vectors[step]
        L = cholesky_rank1_update(L, v_add)
        L = cholesky_rank1_downdate(L, v_rem)
        A = A + np.outer(v_add, v_add) - np.outer(v_rem, v_rem)

    L_ref = np.linalg.cholesky(A)
    assert np.linalg.norm(L - L_ref, ord="fro") < 1e-12
    assert np.linalg.norm(L @ L.T - A, ord="fro") < 1e-12


def test_downdate_cleanly_detects_non_spd_breakdown():
    A = make_spd_matrix(64, seed=7, diag_boost=1.0)
    L = np.linalg.cholesky(A)
    x_bad = np.ones(64) * 3.0
    with pytest.raises(NonPositiveDefiniteError):
        cholesky_rank1_downdate(L, x_bad)


def test_lower_triangular_structure_preserved():
    A = make_spd_matrix(64, seed=3, diag_boost=2.0)
    L = np.linalg.cholesky(A)
    x = np.random.default_rng(3).standard_normal(64) * 0.3
    L_up = cholesky_rank1_update(L, x)
    L_dn = cholesky_rank1_downdate(L_up, x)
    assert np.allclose(np.triu(L_up, k=1), 0.0, atol=0.0)
    assert np.allclose(np.triu(L_dn, k=1), 0.0, atol=0.0)


def test_flop_reduction_matches_exact_n_over_6_scaling():
    res = run_benchmark_sweep(sizes=(64, 128, 256, 512))
    for r in res["rows"]:
        expected = round(r["n"] / 6.0, 2)
        assert abs(r["flop_reduction_x"] - expected) < 0.05
        assert r["update_recon_err"] < 1e-12
        assert r["downdate_recon_err"] < 1e-12


def test_near_singular_hyperbolic_amplification_observed():
    res = run_benchmark_sweep(sizes=(64,))
    assert res["spd_breakdown_detected"] is True
    # Near-singular ||L^-1 x|| = sqrt(1 - 1e-12) amplifies error > 1e-12
    assert res["near_singular_hyperbolic_err"] > 1e-12


def test_zero_vector_update_and_downdate_are_exact_identity():
    A = make_spd_matrix(48, seed=11, diag_boost=2.0)
    L = np.linalg.cholesky(A)
    z = np.zeros(48)
    assert np.array_equal(cholesky_rank1_update(L, z), L)
    assert np.array_equal(cholesky_rank1_downdate(L, z), L)
