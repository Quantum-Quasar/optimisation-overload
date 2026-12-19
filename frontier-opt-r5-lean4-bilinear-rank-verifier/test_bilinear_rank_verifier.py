"""Pytest suite for the Lean 4 Formal Bilinear Tensor Rank Certificate Checker."""

import numpy as np

import sim
import verify


def test_lean4_proofs_compile_pure_init() -> None:
    count = verify.verify_lean_proofs()
    assert count >= 12


def test_gauss_3m_brent_and_exact_eval() -> None:
    rep = sim.audit_scheme(sim.scheme_gauss_3m(), sim.tensor_complex_mul(), naive_muls=4)
    assert rep.rank == 3
    assert rep.brent_exact is True
    assert rep.random_int64_max_err == 0
    assert rep.random_fp64_max_err < 1e-14


def test_karatsuba_brent_and_exact_eval() -> None:
    rep = sim.audit_scheme(sim.scheme_karatsuba(), sim.tensor_poly_mul2(), naive_muls=4)
    assert rep.rank == 3
    assert rep.brent_exact is True
    assert rep.random_int64_max_err == 0
    assert rep.random_fp64_max_err < 1e-14


def test_strassen_2x2_brent_and_exact_eval() -> None:
    rep = sim.audit_scheme(sim.scheme_strassen_2x2(), sim.tensor_matmul(2), naive_muls=8)
    assert rep.rank == 7
    assert rep.dag_adds == 18
    assert rep.brent_exact is True
    assert rep.random_int64_max_err == 0


def test_winograd_2x2_fewer_adds_and_exact_eval() -> None:
    rep = sim.audit_scheme(sim.scheme_winograd_2x2(), sim.tensor_matmul(2), naive_muls=8)
    assert rep.rank == 7
    assert rep.dag_adds == 15
    assert rep.dag_adds < sim.scheme_strassen_2x2().dag_adds
    assert rep.brent_exact is True
    assert rep.random_int64_max_err == 0


def test_kronecker_4x4_rank_49_strassen_and_winograd() -> None:
    T2 = sim.tensor_matmul(2)
    T4_kron = sim.kronecker_tensor(T2, T2)

    s4 = sim.kronecker_compose(sim.scheme_strassen_2x2(), sim.scheme_strassen_2x2(), "s4")
    w4 = sim.kronecker_compose(sim.scheme_winograd_2x2(), sim.scheme_winograd_2x2(), "w4")

    assert s4.rank == 49
    assert w4.rank == 49
    assert w4.dag_adds == 165 < s4.dag_adds == 198

    ok_s, mis_s = sim.verify_brent_equations(s4, T4_kron)
    ok_w, mis_w = sim.verify_brent_equations(w4, T4_kron)
    assert ok_s and mis_s == 0
    assert ok_w and mis_w == 0


def test_corrupted_rank6_rejected_by_brent_checker() -> None:
    T2 = sim.tensor_matmul(2)
    s = sim.scheme_strassen_2x2()
    bad = sim.BilinearScheme("bad6", s.U[:6], s.V[:6], s.W[:6], dag_adds=15)
    ok, mismatches = sim.verify_brent_equations(bad, T2)
    assert ok is False
    assert mismatches == 4


def test_redundant_rank1_term_detector() -> None:
    s = sim.scheme_strassen_2x2()
    zero_u = np.zeros((1, 4), dtype=np.int64)
    zero_v = np.array([[1, 0, 0, 1]], dtype=np.int64)
    zero_w = np.array([[1, 0, 0, 0]], dtype=np.int64)
    bloated = sim.BilinearScheme(
        "bloated8",
        np.vstack([s.U, zero_u]),
        np.vstack([s.V, zero_v]),
        np.vstack([s.W, zero_w]),
        dag_adds=19,
    )
    red = sim.detect_redundant_terms(bloated)
    assert red == [7]
    ok, mis = sim.verify_brent_equations(bloated, sim.tensor_matmul(2))
    assert ok and mis == 0


def test_graveyard_diagnostics_and_determinism() -> None:
    r1 = sim.run_all_certificates()
    r2 = sim.run_all_certificates()
    assert r1 == r2
    diag = r1["diagnostics"]
    assert diag["rank6_truncation_brent_exact"] is False
    assert diag["rank9_redundant_terms_detected"] == 2
    assert diag["winograd_fp32_illcond_abs_err"] > diag["naive_fp32_illcond_abs_err"]
