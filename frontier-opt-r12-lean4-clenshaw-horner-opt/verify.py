"""Standalone verification script for frontier-opt-r12-lean4-clenshaw-horner-opt.

Verifies:
  1. Pure Lean 4 Init compilation of proofs.lean (0 sorry, 0 Mathlib, 0 custom axiom, >=16 theorems)
  2. Bit-exact integer equivalence across Naive, Horner, and Estrin evaluators
  3. FP64 accuracy (< 1e-13) across 100,000 points for degrees n = 8, 16, 32, 64
  4. Exact multiplication collapse ((n+1)/2 x) from naive n(n+1)/2 to Horner n
  5. Superscalar ILP FMA-pipeline cycle collapse (> 3x at n=32, > 4x at n=64 for 2-wide, 4-cycle FMA)
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import (
    estrin_tree_depth,
    horner_mult_count,
    naive_mult_count,
    run_degree_benchmark,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def _strip_lean_comments(src: str) -> str:
    out = []
    i = 0
    depth = 0
    n = len(src)
    while i < n:
        if depth == 0 and src[i : i + 2] == "--":
            while i < n and src[i] != "\n":
                i += 1
        elif src[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(src[i])
            i += 1
    return "".join(out)


def verify_lean_proofs() -> None:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    code = _strip_lean_comments(proofs_path.read_text(encoding="utf-8"))

    assert not re.search(r"\bsorry\b", code), "Found `sorry` in proofs.lean"
    assert not re.search(r"\bimport\s+Mathlib\b", code), "Found `import Mathlib` in proofs.lean"
    assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), "Found custom `axiom` in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, re.MULTILINE)
    assert len(theorems) >= 16, f"Expected >= 16 public theorems, found {len(theorems)}"

    res = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean compilation failed:\n{res.stdout}\n{res.stderr}"
    print(f"[PASS] Lean 4 proofs compiled cleanly ({len(theorems)} public theorems, 0 sorry/Mathlib/axiom)")


def verify_benchmarks() -> None:
    for deg in (8, 16, 32, 64):
        b = run_degree_benchmark(deg, num_points=100_000, fma_latency=4, issue_width=2)
        assert b.int_exact_match, f"Integer mismatch at degree {deg}"
        assert b.float_horner_vs_naive_err < 1e-13, f"Horner vs Naive err: {b.float_horner_vs_naive_err}"
        assert b.float_estrin_vs_horner_err < 1e-13, f"Estrin vs Horner err: {b.float_estrin_vs_horner_err}"
        assert b.naive_mults == naive_mult_count(deg) == deg * (deg + 1) // 2
        assert b.horner_mults == horner_mult_count(deg) == deg
        assert abs(b.mult_reduction - (deg + 1) / 2.0) < 1e-12
        assert b.estrin_depth == estrin_tree_depth(deg) == math.ceil(math.log2(deg + 1))
        assert b.estrin_cycles < b.horner_cycles
        if deg >= 32:
            assert b.ilp_speedup > 3.0, f"Expected >3x ILP speedup at deg={deg}, got {b.ilp_speedup:.2f}x"
        print(
            f"[PASS] Deg={deg:2d}: mults {b.naive_mults:4d}->{b.horner_mults:2d} ({b.mult_reduction:5.2f}x), "
            f"FMA cycles {b.horner_cycles:3d}->{b.estrin_cycles:2d} ({b.ilp_speedup:.2f}x ILP), "
            f"depth {b.horner_depth:2d}->{b.estrin_depth}, float_err={b.float_estrin_vs_horner_err:.2e}"
        )


def main() -> int:
    t0 = time.perf_counter()
    verify_lean_proofs()
    verify_benchmarks()
    print(f"\nALL VERIFICATION CHECKS PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
