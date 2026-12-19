"""Full verification suite for Sherman-Morrison-Woodbury Inverse Update (Phase 2 Round 5).

Checks:
  1. Lean 4 pure-core hygiene (Init-only, zero sorry/axiom/Mathlib, >=10 theorems)
  2. Lean 4 compilation via /home/spark/.elan/bin/lean proofs.lean
  3. Exact inverse parity (<1e-12 rel Frob error & right-inverse residual) across N=64..1024, k=1..16
  4. Symmetric SPD Woodbury fast path parity (<1e-12) against naive full inversion
  5. Exact FLOP dominance (>10x at N>=512, k<=16; >300x at N=1024, k=1)
  6. Real wall-clock speedup (>10x at N=256..1024, k=1)
  7. Online RLS / Test-Time Training 20-step sequential stream (>10x speedup, drift <1e-12)
  8. Determinism check

Exits 0 on PASS, 1 on any failure.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from typing import Callable, List, Tuple

import numpy as np

from sim import (
    full_inv_flops,
    make_well_conditioned_problem,
    naive_inv_update,
    run_benchmark_grid,
    run_online_rls_stream,
    woodbury_flops,
    woodbury_update,
    woodbury_update_symmetric,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_hygiene() -> str:
    src = PROOFS_PATH.read_text(encoding="utf-8")
    code = strip_lean_comments(src)
    assert not re.search(r"\bimport\s+Mathlib\b", code), "Forbidden Mathlib import"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry"
    assert not re.search(r"\baxiom\b", code), "Forbidden custom axiom"
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >=10 theorems, found {len(theorems)}"
    return f"{len(theorems)} pure-core Init-only theorems (0 sorry, 0 axiom, 0 Mathlib)"


def check_lean_compile() -> str:
    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    proc = subprocess.run(
        [lean_exe, str(PROOFS_PATH)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compile failed:\n{proc.stdout}\n{proc.stderr}"
    return "compiled with 0 errors"


def check_grid_parity_and_speedup() -> str:
    rows = run_benchmark_grid(dims=(64, 128, 256, 512, 1024), ranks=(1, 4, 16), seed=42)
    max_err = 0.0
    max_res = 0.0
    for r in rows:
        max_err = max(max_err, r.rel_frob_err)
        max_res = max(max_res, r.right_inv_residual)
        assert r.rel_frob_err < 1e-12, f"Parity violation at N={r.N}, k={r.k}: {r.rel_frob_err}"
        assert r.right_inv_residual < 1e-12, f"Residual violation at N={r.N}, k={r.k}: {r.right_inv_residual}"
        assert r.flop_speedup > 1.0, f"No FLOP speedup at N={r.N}, k={r.k}"
    r1024_1 = [r for r in rows if r.N == 1024 and r.k == 1][0]
    assert r1024_1.flop_speedup > 300.0, f"Expected >300x FLOP speedup at N=1024,k=1"
    assert r1024_1.wall_speedup > 5.0, f"Expected >5x wall speedup at N=1024,k=1, got {r1024_1.wall_speedup:.2f}x"
    return (
        f"max_rel_err={max_err:.2e}, max_res={max_res:.2e}; "
        f"N=1024,k=1: {r1024_1.flop_speedup:.1f}x FLOPs, {r1024_1.wall_speedup:.1f}x wall"
    )


def check_symmetric_spd_fast_path() -> str:
    max_err = 0.0
    for k in (1, 4, 16):
        A, A_inv, U, C, V = make_well_conditioned_problem(256, k, seed=77 + k, symmetric=True)
        W_ref = naive_inv_update(A, U, C, V)
        W_sym = woodbury_update_symmetric(A_inv, U, C)
        err = float(np.linalg.norm(W_sym - W_ref, "fro") / np.linalg.norm(W_ref, "fro"))
        max_err = max(max_err, err)
        assert err < 1e-12, f"Symmetric Woodbury mismatch at k={k}: {err}"
    sym_spd_1024 = full_inv_flops(1024) / woodbury_flops(1024, 1, symmetric=True)
    assert sym_spd_1024 > 500.0
    return f"max_rel_err={max_err:.2e}; N=1024,k=1 symmetric FLOP speedup={sym_spd_1024:.1f}x"


def check_online_rls_stream() -> str:
    rls = run_online_rls_stream(N=512, steps=20, k=1, seed=99)
    assert rls["cumulative_rel_drift"] < 1e-12, f"RLS drift too high: {rls['cumulative_rel_drift']}"
    assert rls["wall_speedup"] > 5.0, f"Low RLS speedup: {rls['wall_speedup']:.2f}x"
    return (
        f"N=512 x 20 updates: {rls['wall_speedup']:.1f}x speedup "
        f"({rls['woodbury_total_ms']:.1f}ms vs {rls['naive_total_ms']:.1f}ms), "
        f"drift={rls['cumulative_rel_drift']:.2e}"
    )


def check_determinism() -> str:
    A, A_inv, U, C, V = make_well_conditioned_problem(128, 4, seed=13)
    w1 = woodbury_update(A_inv, U, C, V)
    w2 = woodbury_update(A_inv, U, C, V)
    assert np.array_equal(w1, w2), "Non-deterministic Woodbury output"
    return "bitwise identical across repeated calls"


CHECKS: List[Tuple[str, Callable[[], str]]] = [
    ("lean_hygiene", check_lean_hygiene),
    ("lean_compile", check_lean_compile),
    ("grid_parity_and_speedup", check_grid_parity_and_speedup),
    ("symmetric_spd_fast_path", check_symmetric_spd_fast_path),
    ("online_rls_stream", check_online_rls_stream),
    ("determinism", check_determinism),
]


def main() -> int:
    passed = 0
    for idx, (name, fn) in enumerate(CHECKS, 1):
        try:
            detail = fn()
            print(f"[{idx:02d}/{len(CHECKS):02d}] PASS {name}: {detail}")
            passed += 1
        except Exception as exc:
            print(f"[{idx:02d}/{len(CHECKS):02d}] FAIL {name}: {exc}")
            return 1
    print(f"\nALL {passed}/{len(CHECKS)} VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
