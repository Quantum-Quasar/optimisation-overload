"""Pytest suite for frontier-opt-r4-rsvd-srht-randomized-lowrank."""

from __future__ import annotations

import numpy as np

from sim import (
    fwht_rows,
    make_synthetic_matrix,
    relative_frob_error,
    rsvd_gaussian,
    rsvd_srht,
    srht_sketch,
)
from verify import verify_lean_proofs


def test_lean4_proofs_compile_cleanly():
    n_thms = verify_lean_proofs()
    assert n_thms >= 10


def test_fwht_is_exact_orthogonal_isometry():
    for n in (8, 32, 128):
        H = fwht_rows(np.eye(n, dtype=np.float64))
        assert np.linalg.norm(H.T @ H - np.eye(n), ord="fro") < 1e-12
        # Norm preservation on random vectors
        rng = np.random.default_rng(7)
        X = rng.standard_normal((16, n))
        Y = fwht_rows(X)
        assert np.allclose(np.linalg.norm(X, axis=1), np.linalg.norm(Y, axis=1), atol=1e-12)


def test_srht_handles_non_power_of_two_width():
    rng = np.random.default_rng(11)
    A = rng.standard_normal((64, 100))
    Y = srht_sketch(A, l=24, rng=rng)
    assert Y.shape == (64, 24)
    assert np.all(np.isfinite(Y))


def test_exact_rank_k_recovery_machine_precision():
    A, _ = make_synthetic_matrix(256, 256, "lora_exact_rank", exact_rank=16, seed=99)
    for fn in (rsvd_gaussian, rsvd_srht):
        U, S, Vt = fn(A, k=16, p=6, q=0, seed=42)
        err = relative_frob_error(A, U, S, Vt)
        assert err < 1e-12
        # Check U and V orthonormality
        assert np.linalg.norm(U.T @ U - np.eye(16), ord="fro") < 1e-12
        assert np.linalg.norm(Vt @ Vt.T - np.eye(16), ord="fro") < 1e-12


def test_power_iteration_monotonically_reduces_error_to_near_eckart_young_opt():
    A, true_s = make_synthetic_matrix(256, 256, "kv_powerlaw_1p2", seed=55)
    k = 16
    opt_err = float(np.linalg.norm(true_s[k:]) / np.linalg.norm(true_s))
    for fn in (rsvd_gaussian, rsvd_srht):
        errs = []
        for q in (0, 1, 2):
            U, S, Vt = fn(A, k=k, p=8, q=q, seed=42)
            errs.append(relative_frob_error(A, U, S, Vt))
        assert errs[2] < errs[1] < errs[0]
        assert errs[2] / opt_err < 1.008


def test_srht_rsvd_beats_zero_power_on_heavy_tail_moe_spectrum():
    A, true_s = make_synthetic_matrix(256, 256, "moe_slow_decay_0p6", seed=77)
    k = 16
    opt_err = float(np.linalg.norm(true_s[k:]) / np.linalg.norm(true_s))
    u0, s0, vt0 = rsvd_srht(A, k=k, p=8, q=0, seed=42)
    u2, s2, vt2 = rsvd_srht(A, k=k, p=8, q=2, seed=42)
    e0 = relative_frob_error(A, u0, s0, vt0)
    e2 = relative_frob_error(A, u2, s2, vt2)
    assert e0 / opt_err > 1.10
    assert e2 / opt_err < 1.01


def test_deterministic_seeded_reproducibility():
    A, _ = make_synthetic_matrix(128, 128, "kv_powerlaw_1p2", seed=13)
    u1, s1, vt1 = rsvd_srht(A, k=12, p=6, q=1, seed=42)
    u2, s2, vt2 = rsvd_srht(A, k=12, p=6, q=1, seed=42)
    assert np.array_equal(u1, u2) and np.array_equal(s1, s2) and np.array_equal(vt1, vt2)
