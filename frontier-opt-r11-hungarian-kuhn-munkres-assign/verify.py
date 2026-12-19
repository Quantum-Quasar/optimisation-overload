"""Standalone verification script for Kuhn-Munkres (Hungarian) O(N^3) Bipartite Assignment."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from sim import (
    assign_greedy,
    generate_moe_placement_cost,
    hungarian_assign,
    hungarian_naive_n4,
    run_benchmarks,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check(name: str, cond: bool, detail: str) -> bool:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return cond


def main() -> int:
    passed = True

    # 1. Lean 4 pure-core hygiene & compilation
    proofs_path = LAB_DIR / "proofs.lean"
    clean_lean = strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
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

    # 2. MoE Expert-to-GPU placement benchmarks (N = 8, 32, 128, 256)
    rows = run_benchmarks(sizes=(8, 32, 128, 256), seed=42)
    r8, r32, r128, r256 = rows

    passed &= check(
        "Brute-force exact agreement (N=8)",
        r8.bruteforce_cost is not None
        and abs(r8.hungarian_cost - r8.bruteforce_cost) < 1e-9
        and r8.bruteforce_ms is not None
        and r8.hungarian_ms < r8.bruteforce_ms,
        f"cost_diff={abs(r8.hungarian_cost - (r8.bruteforce_cost or 0.0)):.1e}, "
        f"BF={r8.bruteforce_ms:.2f}ms vs Hungarian={r8.hungarian_ms:.2f}ms",
    )

    max_scipy_diff = max(abs(r.hungarian_cost - r.scipy_cost) for r in rows)
    passed &= check(
        "SciPy exact agreement (N=8..256)",
        max_scipy_diff < 1e-9,
        f"max_cost_diff={max_scipy_diff:.1e}",
    )

    max_dual_gap = max(r.duality_gap for r in rows)
    max_feas_viol = max(r.max_feas_violation for r in rows)
    passed &= check(
        "100% Primal-Dual LP optimality certificate (N=8..256)",
        max_dual_gap < 1e-7 and max_feas_viol < 1e-9,
        f"max_duality_gap={max_dual_gap:.1e}, max_feas_viol={max_feas_viol:.1e}",
    )

    all_beat_greedy = all(r.hungarian_cost < r.greedy_cost for r in rows)
    gaps_str = ", ".join(f"N={r.n}:+{r.greedy_gap_pct:.2f}%" for r in rows)
    passed &= check(
        "Strict cost improvement over Greedy",
        all_beat_greedy,
        f"greedy_suboptimality=({gaps_str})",
    )

    # 3. Empirical O(N^3) scaling check (2x N => <= 10x runtime; cubic ideal <= 8x)
    scale_ratio = r256.hungarian_ms / max(r128.hungarian_ms, 1e-6)
    passed &= check(
        "O(N^3) empirical scaling (N=128 -> 256)",
        scale_ratio <= 10.0,
        f"t(128)={r128.hungarian_ms:.2f}ms, t(256)={r256.hungarian_ms:.2f}ms, ratio={scale_ratio:.2f}x (<= 8x cubic)",
    )

    # 4. Rectangular, negative costs & maximize dual certificate check
    rng = np.random.default_rng(99)
    C_rect = rng.integers(-50, 50, size=(15, 23)).astype(np.float64)
    res_min = hungarian_assign(C_rect, maximize=False)
    sr, sc = linear_sum_assignment(C_rect, maximize=False)
    res_max = hungarian_assign(C_rect.T, maximize=True)
    sr2, sc2 = linear_sum_assignment(C_rect.T, maximize=True)
    rect_ok = (
        abs(res_min.cost - float(np.sum(C_rect[sr, sc]))) < 1e-9
        and res_min.duality_gap < 1e-9
        and res_min.max_feas_violation < 1e-9
        and abs(res_max.cost - float(np.sum(C_rect.T[sr2, sc2]))) < 1e-9
        and res_max.duality_gap < 1e-9
        and res_max.max_feas_violation < 1e-9
    )
    passed &= check(
        "Rectangular, negative-cost & maximize dual certificates",
        rect_ok,
        f"min_gap={res_min.duality_gap:.1e}, max_gap={res_max.duality_gap:.1e}",
    )

    # 5. Naive O(N^4) vs O(N^3) minv-cached check at N=64
    C64 = generate_moe_placement_cost(64, seed=42)
    h64 = hungarian_assign(C64)
    _, _, c_n4 = hungarian_naive_n4(C64)
    passed &= check(
        "O(N^3) vs Naive O(N^4) parity (N=64)",
        abs(c_n4 - h64.cost) < 1e-9,
        f"cost_diff={abs(c_n4 - h64.cost):.1e}",
    )

    # 6. Adversarial greedy trap check
    C_trap = np.array([[1.0, 2.0], [2.0, 1000.0]], dtype=np.float64)
    _, _, g_trap = assign_greedy(C_trap)
    h_trap = hungarian_assign(C_trap)
    passed &= check(
        "Adversarial greedy trap separation",
        g_trap > 100.0 * h_trap.cost and h_trap.cost == 4.0,
        f"greedy={g_trap:.1f} vs optimal={h_trap.cost:.1f}",
    )

    print("\nALL VERIFICATION CHECKS PASSED." if passed else "\nVERIFICATION FAILED.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
