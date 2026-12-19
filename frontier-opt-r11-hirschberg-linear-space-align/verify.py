"""
frontier-opt-r11-hirschberg-linear-space-align/verify.py
Standalone verification script confirming:
  1. Pure Lean 4 Init proofs compile with 0 errors, 0 sorry, 0 custom axioms (>= 12 theorems)
  2. Exact optimal alignment score & valid edit-script replay across N = 512, 1024, 2048
  3. > 100x peak DP memory collapse (and > 500x at N = 2048)
  4. Geometric-series cell-count bound <= 2.0x
  5. Full pytest suite passes
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import run_benchmark


def _strip_lean_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def verify_lean() -> int:
    lean_bin = "/home/spark/.elan/bin/lean"
    proof_path = pathlib.Path(__file__).parent / "proofs.lean"
    text = proof_path.read_text(encoding="utf-8")
    code = _strip_lean_comments(text)

    assert "import Mathlib" not in code, "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", code), "Found sorry in proofs.lean"
    assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), "Found custom axiom in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    proc = subprocess.run([lean_bin, str(proof_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
    print(f"[PASS] Lean 4 pure Init verification ({len(theorems)} theorems, 0 sorry, 0 axioms)")
    return len(theorems)


def verify_benchmarks() -> None:
    rows = run_benchmark((512, 1024, 2048), seed=42)
    for r in rows:
        assert r.std_cost == r.hirsch_cost, f"Cost mismatch at N={r.n}: {r.std_cost} vs {r.hirsch_cost}"
        assert r.replay_valid, f"Replay verification failed at N={r.n}"
        assert r.cell_ratio <= 2.0, f"Cell ratio > 2.0 at N={r.n}: {r.cell_ratio:.4f}"
        assert r.mem_reduction_x > 100.0, f"Memory collapse <= 100x at N={r.n}: {r.mem_reduction_x:.1f}x"
        print(
            f"[PASS] N=M={r.n}: cost={r.hirsch_cost} (diff=0), replay=OK, "
            f"RAM collapse={r.mem_reduction_x:.1f}x ({r.std_dp_bytes/1024:.1f} KB -> {r.hirsch_dp_bytes/1024:.1f} KB), "
            f"cell_ratio={r.cell_ratio:.4f}x, time_ratio={r.time_ratio:.2f}x"
        )

    assert rows[-1].mem_reduction_x > 500.0, f"Expected >500x RAM collapse at N=2048, got {rows[-1].mem_reduction_x:.1f}x"


def verify_pytest() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(pathlib.Path(__file__).parent),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Pytest failed:\n{proc.stdout}\n{proc.stderr}"
    print(f"[PASS] Pytest: {proc.stdout.strip().splitlines()[-1]}")


def main() -> None:
    t0 = time.perf_counter()
    verify_lean()
    verify_benchmarks()
    verify_pytest()
    print(f"\nALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
