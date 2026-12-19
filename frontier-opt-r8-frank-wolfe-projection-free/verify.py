"""Verification suite for Frank-Wolfe & Away-Step Frank-Wolfe (`frontier-opt-r8-frank-wolfe-projection-free`).

Verifies:
  1. Pure Lean 4 `Init` proofs (`proofs.lean`): compiles cleanly, >= 12 theorems,
     ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.
  2. Nuclear-norm matrix completion (`n = 128, 256`):
     - Exact feasibility (`||X||_* <= tau + 1e-6`)
     - Certified duality gap `gap >= f(X) - f(X*)` (`f(X*) = 0`)
     - Exact rank bound `rank(X_k) <= k + 1`
     - Wall-clock speedup of rank-1 LMO FW over full `O(n^3)` SVD PGD (`>= 5x`).
  3. Simplex-constrained quadratic minimization (`d = 200`, sparse face `s* = 8`):
     - Exact simplex feasibility (`err <= 1e-12`)
     - Certified duality gap `gap >= suboptimality` for all 3 methods
     - Away-Step FW linear convergence eliminates zigzagging (`gap < 1e-10`, >10^6x tighter than Standard FW, exact support `= 8`).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import run_matrix_completion_benchmark, run_simplex_quadratic_benchmark

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def _strip_lean_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def verify_lean_proofs() -> int:
    lean_file = ROOT / "proofs.lean"
    assert lean_file.exists(), "proofs.lean missing"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))

    assert "import Mathlib" not in code, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code), "Forbidden `sorry` found in proofs.lean"
    assert not re.search(r"\baxiom\b", code), "Forbidden custom `axiom` found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(lean_file)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def verify_benchmarks() -> dict[str, float]:
    speedups: dict[int, float] = {}
    for n in (128, 256):
        pgd, fw = run_matrix_completion_benchmark(n=n, n_iters=25, seed=42)
        assert fw.nuclear_norm <= fw.tau + 1e-6, f"FW infeasible: {fw.nuclear_norm} > {fw.tau}"
        assert pgd.nuclear_norm <= pgd.tau + 1e-6
        assert fw.iterate_rank <= fw.iterations + 1, f"Rank bound violated: {fw.iterate_rank} > {fw.iterations + 1}"
        # True minimum f(X*) = 0 since M_true is feasible with ||M_true||_* = tau
        assert fw.duality_gap >= fw.final_obj - 1e-9, "Duality gap must upper-bound suboptimality"
        spd = pgd.total_time_ms / max(1e-9, fw.total_time_ms)
        assert spd >= 5.0, f"Expected >= 5x wall-clock speedup at n={n}, got {spd:.2f}x"
        speedups[n] = spd

    r_pgd, r_fw, r_afw = run_simplex_quadratic_benchmark(d=200, n_iters=250, seed=42)
    for r in (r_pgd, r_fw, r_afw):
        assert r.max_feasibility_err <= 1e-12
        assert r.duality_gap + 1e-12 >= r.suboptimality

    assert r_afw.duality_gap < 1e-10
    assert r_afw.support_size == 8
    assert r_afw.away_steps > 0 and r_afw.drop_steps > 0
    assert r_fw.duality_gap / max(1e-30, r_afw.duality_gap) >= 1e6

    return {
        "spd_128": speedups[128],
        "spd_256": speedups[256],
        "fw_gap": r_fw.duality_gap,
        "afw_gap": r_afw.duality_gap,
    }


def main() -> int:
    n_theorems = verify_lean_proofs()
    m = verify_benchmarks()
    print(
        f"PASS: {n_theorems} Lean 4 theorems verified | "
        f"Matrix completion wall-clock speedup: n=128 ({m['spd_128']:.1f}x), n=256 ({m['spd_256']:.1f}x) | "
        f"Simplex QP gap: Standard-FW={m['fw_gap']:.2e} vs AwayStep-FW={m['afw_gap']:.2e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
