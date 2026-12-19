"""Full verification suite for frontier-opt-r4-tropical-semiring-viterbi-beam.

Verifies:
1. Pure Lean 4 Init proofs (`proofs.lean` compiles with >=12 theorems, 0 Mathlib, 0 sorry, 0 axioms).
2. Parallel Tropical Tree Reduction vs Sequential Viterbi: 100% exact optimal-cost parity
   across T in {16, 64, 256, 1024}, 93.1x depth reduction at T=1024, and exp-space underflow witness.
3. Repeated Tropical Matrix Squaring vs Floyd-Warshall APSP: 100% exact distance parity
   with 6.4x depth reduction at N=32.
4. Prefix-Memoized Tropical Beam Pruning on Constrained-Grammar FSM: exact optimal match,
   100% grammar validity, vs unmemoized beam (suboptimal) and unconstrained beam (invalid grammar).
5. Exact integer tropical matrix-product associativity & repeated squaring parity.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import numpy as np

from sim import (
    INF,
    run_apsp_benchmark,
    run_beam_pruning_benchmark,
    run_viterbi_depth_sweep,
    tropical_matmul,
    tropical_matrix_power_squaring,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    code_only = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))

    if re.search(r"^\s*import\s+Mathlib", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not import Mathlib")
    if re.search(r"\bsorry\b", code_only):
        raise AssertionError("proofs.lean must not contain sorry")
    if re.search(r"^\s*axiom\b", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not declare custom axioms")

    theorems = re.findall(r"^\s*theorem\s+(\w+)", code_only, re.MULTILINE)
    if len(theorems) < 12:
        raise AssertionError(f"Expected >=12 theorems in proofs.lean, found {len(theorems)}")

    res = subprocess.run(
        [LEAN_BIN, str(lean_file)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"Lean 4 verification failed:\n{res.stdout}\n{res.stderr}")
    return len(theorems)


def verify_algebraic_identities() -> None:
    rng = np.random.default_rng(123)
    A = rng.integers(1, 20, size=(8, 8)).astype(np.float64)
    B = rng.integers(1, 20, size=(8, 8)).astype(np.float64)
    C = rng.integers(1, 20, size=(8, 8)).astype(np.float64)
    A[rng.random((8, 8)) < 0.3] = INF
    B[rng.random((8, 8)) < 0.3] = INF
    C[rng.random((8, 8)) < 0.3] = INF

    lhs = tropical_matmul(tropical_matmul(A, B), C)
    rhs = tropical_matmul(A, tropical_matmul(B, C))
    assert np.array_equal(lhs, rhs), "Exact tropical matrix associativity violated"

    # Repeated squaring A^16 == sequential 16-fold tropical product
    sq16, stages = tropical_matrix_power_squaring(A, 16)
    seq16 = A.copy()
    for _ in range(15):
        seq16 = tropical_matmul(seq16, A)
    assert np.array_equal(sq16, seq16), "Repeated squaring A^16 mismatch"
    assert stages == 4, f"Expected 4 squaring stages for 16, got {stages}"


def main() -> int:
    n_theorems = verify_lean_proofs()
    verify_algebraic_identities()

    rows = run_viterbi_depth_sweep(S=16)
    for r in rows:
        assert r.max_abs_err < 1e-9, f"Viterbi parity error at T={r.T}: {r.max_abs_err}"
    r1024 = rows[-1]
    assert r1024.T == 1024 and r1024.par_depth == 11 and r1024.depth_speedup > 90.0
    assert r1024.exp_underflowed, "Exp-space Viterbi must underflow at T=1024"

    ap = run_apsp_benchmark(N=32)
    assert ap["max_abs_err"] < 1e-12
    assert ap["sq_depth"] == 5 and ap["fw_depth"] == 32

    bm = run_beam_pruning_benchmark()
    memo = bm["tropical_prefix_memo_beam"]
    unmemo = bm["unmemoized_beam"]
    uncon = bm["unconstrained_beam"]
    assert memo.exact_optimal_match and memo.grammar_valid
    assert not unmemo.exact_optimal_match and unmemo.best_cost > memo.best_cost
    assert not uncon.grammar_valid

    print(
        f"PASS: Lean 4 ({n_theorems} theorems, 0 sorry, 0 Mathlib) | "
        f"Viterbi T=1024: depth {r1024.seq_depth}->{r1024.par_depth} "
        f"({r1024.depth_speedup:.1f}x, err={r1024.max_abs_err:.2e}, exp_underflow=True) | "
        f"APSP N=32: depth {ap['fw_depth']}->{ap['sq_depth']} ({ap['depth_speedup']:.1f}x, err={ap['max_abs_err']:.2e}) | "
        f"Beam FSM: memo_cost={memo.best_cost:.3f} (exact=True) vs unmemo={unmemo.best_cost:.3f} (suboptimal)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
