"""Pytest suite for Tropical Semiring Viterbi, FSM Beam Search, and APSP."""

from __future__ import annotations

import pathlib
import subprocess
import numpy as np

from sim import (
    INF,
    apsp_floyd_warshall,
    apsp_tropical_squaring,
    make_constrained_fsm_instance,
    run_apsp_benchmark,
    run_beam_pruning_benchmark,
    run_viterbi_depth_sweep,
    tropical_identity,
    tropical_matmul,
    tropical_matrix_power_squaring,
    viterbi_exp_space_graveyard,
    viterbi_parallel_tree,
    viterbi_sequential,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def test_tropical_matrix_associativity_and_identity() -> None:
    rng = np.random.default_rng(7)
    A = rng.integers(0, 15, size=(6, 6)).astype(np.float64)
    B = rng.integers(0, 15, size=(6, 6)).astype(np.float64)
    C = rng.integers(0, 15, size=(6, 6)).astype(np.float64)
    A[0, 3] = INF
    B[3, 5] = INF

    I = tropical_identity(6)
    assert np.array_equal(tropical_matmul(I, A), A)
    assert np.array_equal(tropical_matmul(A, I), A)
    assert np.array_equal(
        tropical_matmul(tropical_matmul(A, B), C),
        tropical_matmul(A, tropical_matmul(B, C)),
    )


def test_repeated_tropical_matrix_squaring_exact_parity() -> None:
    rng = np.random.default_rng(11)
    A = rng.integers(1, 10, size=(8, 8)).astype(np.float64)
    A[rng.random((8, 8)) < 0.4] = INF
    np.fill_diagonal(A, 0.0)

    sq, stages = tropical_matrix_power_squaring(A, 32)
    seq = A.copy()
    for _ in range(31):
        seq = tropical_matmul(seq, A)
    assert np.array_equal(sq, seq)
    assert stages == 5


def test_viterbi_parallel_tree_matches_sequential_exact_parity() -> None:
    rows = run_viterbi_depth_sweep(S=16)
    assert len(rows) == 4
    for r in rows:
        assert r.max_abs_err < 1e-9
        assert r.par_depth < r.seq_depth
    # T=1024 achieves 93.1x depth reduction and exposes exp-space float64 underflow
    assert rows[-1].depth_speedup > 90.0
    assert rows[-1].exp_underflowed is True


def test_exp_space_viterbi_underflow_witness() -> None:
    init_c, trans_c, emit_c = make_constrained_fsm_instance(T=512, S=8, out_degree=3, seed=5)
    seq_cost, _, _ = viterbi_sequential(init_c, trans_c, emit_c)
    par_cost, _ = viterbi_parallel_tree(init_c, trans_c, emit_c)
    exp_cost, underflowed = viterbi_exp_space_graveyard(init_c, trans_c, emit_c)
    assert abs(seq_cost - par_cost) < 1e-9
    assert underflowed is True and exp_cost == INF


def test_apsp_tropical_squaring_matches_floyd_warshall() -> None:
    ap = run_apsp_benchmark(N=32)
    assert ap["max_abs_err"] < 1e-12
    assert ap["sq_depth"] == 5
    assert ap["fw_depth"] == 32
    assert ap["depth_speedup"] == 6.4


def test_prefix_memoized_tropical_beam_beats_unmemoized_and_unconstrained() -> None:
    bm = run_beam_pruning_benchmark(T=32, S=16, beam_width=16)
    memo = bm["tropical_prefix_memo_beam"]
    unmemo = bm["unmemoized_beam"]
    uncon = bm["unconstrained_beam"]

    assert memo.exact_optimal_match is True
    assert memo.grammar_valid is True
    assert unmemo.exact_optimal_match is False
    assert unmemo.best_cost > memo.best_cost
    assert uncon.grammar_valid is False


def test_lean4_proofs_compile_cleanly() -> None:
    res = subprocess.run(
        [LEAN_BIN, str(LAB_DIR / "proofs.lean")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean 4 failed:\n{res.stdout}\n{res.stderr}"
