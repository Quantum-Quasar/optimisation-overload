"""Standalone verification script for Levinson-Durbin `O(N^2)` Exact Toeplitz &
Yule-Walker Solver (`frontier-opt-r12-levinson-durbin-toeplitz-o-n2`).

Checks:
1. Pure Lean 4 (`Init` only) compilation & static audit (>=12 theorems, 0 Mathlib/sorry/axiom).
2. `<1e-10` exact agreement with dense `np.linalg.solve` for both Durbin Yule-Walker and
   general Levinson `T x = b` across `N in {128, 512, 1024, 2048}`.
3. Schur-Cohn reflection coefficient stability `|k_m| < 1` and exact `E_m = E_{m-1}(1 - k_m^2)`
   monotone variance contraction on SPD autocorrelation Toeplitz systems.
4. Massive FLOP (`682.7x` at `N=2048`), memory (`682.7x`), and real CPU wall-clock speedup
   over dense `O(N^3)` solve.
5. Graveyard checks: missing reversal `J` breaks residual (`> 0.1`), and non-SPD zero-pivot
   triggers `ZeroDivisionError`.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

import numpy as np

from sim import (
    build_dense_toeplitz,
    levinson_solve,
    levinson_solve_broken_no_reversal,
    make_spd_toeplitz_first_row,
    run_scaling_benchmark,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


def verify_lean_proofs() -> int:
    text = PROOFS_PATH.read_text(encoding="utf-8")
    assert "import Mathlib" not in text, "Forbidden Mathlib import found in proofs.lean"
    assert not re.search(r"\bsorry\b", text), "Forbidden `sorry` found in proofs.lean"
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE), (
        "Forbidden custom `axiom` found in proofs.lean"
    )
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", text, re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()

    # 1. Lean 4 proofs
    n_theorems = verify_lean_proofs()
    print(f"[PASS] Lean 4 proofs compiled cleanly ({n_theorems} pure Init theorems, 0 sorry/axiom/Mathlib)")

    # 2. Scaling benchmark N = 128, 512, 1024, 2048
    results = run_scaling_benchmark(sizes=(128, 512, 1024, 2048), seed=42)
    max_durb = 0.0
    max_lev = 0.0
    for n, r in results.items():
        assert r.durbin_err < 1e-10, f"N={n}: Durbin error {r.durbin_err} >= 1e-10"
        assert r.levinson_err < 1e-10, f"N={n}: Levinson error {r.levinson_err} >= 1e-10"
        assert r.max_abs_parcor < 1.0, f"N={n}: |k_m| >= 1 ({r.max_abs_parcor})"
        assert r.err_var_monotone, f"N={n}: E_m not strictly positive & monotone"
        max_durb = max(max_durb, r.durbin_err)
        max_lev = max(max_lev, r.levinson_err)
        print(
            f"  N={n:4d} | durb_res={r.durbin_err:.2e} | lev_err={r.levinson_err:.2e} | "
            f"max|k|={r.max_abs_parcor:.4f} | dense={r.dense_ms:6.2f}ms lev={r.levinson_ms:5.2f}ms "
            f"({r.speedup_levinson_vs_dense:5.2f}x) | FLOP_red={r.flop_reduction_dense_vs_levinson:5.1f}x"
        )

    r2048 = results[2048]
    assert r2048.speedup_levinson_vs_dense > 5.0, (
        f"Expected >5x wall-clock speedup at N=2048, got {r2048.speedup_levinson_vs_dense:.2f}x"
    )
    assert r2048.flop_reduction_dense_vs_levinson > 600.0
    assert r2048.mem_reduction_dense_vs_levinson > 600.0
    print(f"[PASS] Exact <1e-10 agreement across all N (max_durb={max_durb:.2e}, max_lev={max_lev:.2e})")

    # 3. Graveyard checks: missing reversal J & non-SPD zero pivot
    rng = np.random.default_rng(7)
    r64 = make_spd_toeplitz_first_row(64)
    b64 = rng.standard_normal(64)
    x_bad = levinson_solve_broken_no_reversal(r64, b64)
    bad_res = float(np.max(np.abs(build_dense_toeplitz(r64) @ x_bad - b64)))
    assert bad_res > 0.1, f"Expected broken no-reversal Levinson to fail, got res={bad_res}"

    zero_pivot_raised = False
    try:
        levinson_solve(np.array([1.0, 1.0, 0.5, 0.2]), np.array([1.0, 2.0, 3.0, 4.0]))
    except ZeroDivisionError:
        zero_pivot_raised = True
    assert zero_pivot_raised, "Expected ZeroDivisionError on singular principal submatrix"
    print(f"[PASS] Graveyard verified: missing-J residual={bad_res:.3f} (>0.1), non-SPD zero-pivot caught")

    elapsed = time.perf_counter() - t0
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
