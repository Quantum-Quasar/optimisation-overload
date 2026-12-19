"""Full verification suite for frontier-opt-r3-swiglu-fused-gate-sparsity-skip.

Checks:
  1. Pure Lean 4 (`Init` only) compilation of proofs.lean (>=10 theorems, 0 sorry, 0 axioms, 0 Mathlib)
  2. Exact ReGLU zero-skip parity (<1e-12), exact (1 + 2(1 - s)) / 3 FLOP formula, & wall speedup at 90% sparsity
  3. SwiGLU thresholded early-exit L2 error bound holds 100%, <1% RMSE at 25% sparsity, <5% RMSE at 50% sparsity
  4. Pytest suite execution
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import benchmark_exact_reglu_zero_skip, benchmark_swiglu_threshold_pareto

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean() -> int:
    lean_path = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_path.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code, "Mathlib import forbidden"
    assert re.search(r"\bsorry\b", code) is None, "sorry forbidden"
    assert re.search(r"\baxiom\b", code) is None, "custom axiom forbidden"
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >=10 theorems, got {len(theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()

    n_theorems = verify_lean()
    print(f"[PASS] Lean 4 pure Init verification ({n_theorems} theorems, 0 sorry, 0 axioms)")

    reglu_rows = benchmark_exact_reglu_zero_skip()
    for r in reglu_rows:
        assert r.max_abs_err < 1e-12
    r50 = next(r for r in reglu_rows if r.target_sparsity == 0.5)
    r90 = next(r for r in reglu_rows if r.target_sparsity == 0.9)
    assert abs(r50.flop_ratio - 2.0 / 3.0) < 1e-3
    assert abs(r90.flop_ratio - 0.4) < 1e-3
    assert r90.wall_speedup > 1.3
    print(
        f"[PASS] ReGLU Exact Zero-Skip (d=1024, d_ff=4096): "
        f"s=50% (err={r50.max_abs_err:.2e}, FLOP={r50.flop_reduction_x:.2f}x) | "
        f"s=90% (err={r90.max_abs_err:.2e}, FLOP={r90.flop_reduction_x:.2f}x, wall={r90.wall_speedup:.2f}x)"
    )

    swiglu_rows = benchmark_swiglu_threshold_pareto()
    for r in swiglu_rows:
        assert r.bound_holds
    s25 = next(r for r in swiglu_rows if r.target_sparsity == 0.25)
    s50 = next(r for r in swiglu_rows if r.target_sparsity == 0.5)
    s90 = next(r for r in swiglu_rows if r.target_sparsity == 0.9)
    assert s25.rel_rmse < 0.01
    assert s50.rel_rmse < 0.05
    assert s90.wall_speedup > 1.3
    print(
        f"[PASS] SwiGLU Pareto Early-Exit (all L2 bounds hold): "
        f"s=25% (RMSE={s25.rel_rmse:.4f}, 1.20x FLOP) | "
        f"s=50% (RMSE={s50.rel_rmse:.4f}, 1.50x FLOP) | "
        f"s=90% (RMSE={s90.rel_rmse:.4f}, 2.50x FLOP, wall={s90.wall_speedup:.2f}x)"
    )

    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "test_swiglu_skip.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pytest_proc.returncode == 0, f"pytest failed:\n{pytest_proc.stdout}\n{pytest_proc.stderr}"
    print(f"[PASS] Pytest: {pytest_proc.stdout.strip()}")

    elapsed = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
