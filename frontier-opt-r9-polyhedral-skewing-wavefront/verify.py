"""Standalone verification script for Polyhedral Loop Skewing & Wavefront Parallelization."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from sim import (
    check_dependence_legality,
    gauss_seidel_naive_inner_parallel_broken,
    gauss_seidel_seq,
    run_benchmarks,
    skew_2d,
    stencil_3d_seq,
    stencil_3d_wavefront,
    unskew_2d,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 block comments /- ... -/ and line comments -- ..."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def check(name: str, cond: bool, detail: str) -> bool:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return cond


def main() -> int:
    passed = True

    # 1. Lean 4 pure-core hygiene & compilation
    proofs_path = LAB_DIR / "proofs.lean"
    raw_lean = proofs_path.read_text(encoding="utf-8")
    clean_lean = strip_lean_comments(raw_lean)
    theorem_count = len(re.findall(r"\btheorem\s+[A-Za-z0-9_']+", clean_lean))
    has_sorry = bool(re.search(r"\bsorry\b", clean_lean))
    has_axiom = bool(re.search(r"\baxiom\b", clean_lean))
    has_mathlib = bool(re.search(r"\bMathlib\b", clean_lean))
    passed &= check(
        "Lean 4 pure-core hygiene",
        theorem_count >= 12 and not has_sorry and not has_axiom and not has_mathlib,
        f"theorems={theorem_count}, sorry={has_sorry}, axiom={has_axiom}, Mathlib={has_mathlib}",
    )

    lean_proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
    )
    passed &= check(
        "Lean 4 compilation",
        lean_proc.returncode == 0 and not lean_proc.stderr.strip(),
        f"rc={lean_proc.returncode}",
    )

    # 2. Unimodular skewing bijectivity
    bij_ok = True
    for i in range(-16, 17):
        for j in range(-16, 17):
            t, p = skew_2d(i, j)
            if unskew_2d(t, p) != (i, j):
                bij_ok = False
                break
    passed &= check("Unimodular skew bijectivity", bij_ok, "verified on [-16, 16]^2")

    # 3. Exhaustive dependence legality check
    legal, edges, hazards = check_dependence_legality(64, 64, ((1, 0), (0, 1), (1, 1)))
    passed &= check(
        "Dependence legality (64x64)",
        legal and hazards == 0 and edges == 12033,
        f"legal={legal}, edges={edges}, hazards={hazards}",
    )

    # 4. 512x512 benchmarks: Smith-Waterman DP & 2D Gauss-Seidel
    dp_res, gs_res = run_benchmarks(n_dp=512, n_gs=512, seed=42)

    passed &= check(
        "Smith-Waterman DP (512x512) bit-exactness",
        dp_res.max_diff == 0.0 and dp_res.packed_max_diff == 0.0,
        f"strided_diff={dp_res.max_diff:.1e}, packed_diff={dp_res.packed_max_diff:.1e}",
    )
    passed &= check(
        "Smith-Waterman DP (512x512) parallelism & speedup",
        dp_res.theoretical_parallelism > 256.0
        and dp_res.packed_wall_speedup is not None
        and dp_res.packed_wall_speedup > 1.5,
        f"parallelism={dp_res.theoretical_parallelism:.2f}x, "
        f"strided_speedup={dp_res.wall_speedup:.2f}x, packed_speedup={dp_res.packed_wall_speedup:.2f}x",
    )

    passed &= check(
        "2D Gauss-Seidel (512x512) bit-exactness",
        gs_res.max_diff == 0.0,
        f"max_diff={gs_res.max_diff:.1e}",
    )
    passed &= check(
        "2D Gauss-Seidel (512x512) parallelism & speedup",
        gs_res.theoretical_parallelism > 255.0 and gs_res.wall_speedup > 3.0,
        f"parallelism={gs_res.theoretical_parallelism:.2f}x, wall_speedup={gs_res.wall_speedup:.2f}x",
    )

    # 5. 3D hyperplane skewing bit-exactness
    rng = np.random.default_rng(7)
    A0 = rng.standard_normal((12, 10, 9))
    diff_3d = float(np.max(np.abs(stencil_3d_wavefront(A0) - stencil_3d_seq(A0))))
    passed &= check("3D hyperplane skewing bit-exactness", diff_3d == 0.0, f"max_diff={diff_3d:.1e}")

    # 6. Broken naive inner-j parallel Gauss-Seidel failure detection
    rng2 = np.random.default_rng(42)
    U0 = rng2.standard_normal((128, 128))
    F = rng2.standard_normal((128, 128))
    gs_ok = gauss_seidel_seq(U0, F, 1.0 / (128 * 128))
    gs_bad = gauss_seidel_naive_inner_parallel_broken(U0, F, 1.0 / (128 * 128))
    broken_err = float(np.max(np.abs(gs_bad - gs_ok)))
    passed &= check(
        "Naive inner-j parallel race-condition failure",
        broken_err > 0.1,
        f"max_err={broken_err:.4e} (confirms unskewed inner-j parallelization is invalid)",
    )

    print("\nALL VERIFICATION CHECKS PASSED." if passed else "\nVERIFICATION FAILED.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
