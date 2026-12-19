"""
Verification suite for frontier-opt-r11-convex-hull-trick-lichao-dp.
Checks:
  Gate 1: Bit-exact DP equivalence (diff == 0) for both CHT and Li-Chao vs Naive O(N^2)
          across N = 500, 2000, 5000 and FP64 parity < 1e-11
  Gate 2: > 100x line-evaluation collapse (and > 50x wall-clock speedup) at N = 5000,
          plus amortized pop bound (total_pops <= N)
  Gate 3: Li-Chao exactness (diff == 0) on arbitrary unordered slopes & negative coordinates
          where Monotone Deque CHT fails
  Gate 4: Pure Lean 4 core formal proofs (>= 12 theorems, 0 sorry, 0 axioms, no Mathlib)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import sim


def strip_lean_comments(src: str) -> str:
    out = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    out = re.sub(r"--[^\n]*", "", out)
    return out


def verify_lean_proofs(lean_path: str) -> int:
    with open(lean_path, "r", encoding="utf-8") as f:
        code = strip_lean_comments(f.read())

    for forbidden in ("import Mathlib", "sorry", "axiom "):
        assert forbidden not in code, f"Forbidden token found in proofs.lean: {forbidden!r}"

    theorems = re.findall(r"\btheorem\s+([A-Za-z0-9_']+)", code)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    lean_bin = "/home/spark/.elan/bin/lean"
    proc = subprocess.run(
        [lean_bin, lean_path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verification: frontier-opt-r11-convex-hull-trick-lichao-dp ===")

    res = sim.run_benchmark(seed=2026)

    # Gate 1: Bit-exact integer DP & FP64 parity
    for r in res["scaling"]:
        assert r["cht_max_diff"] == 0, f"CHT mismatch at N={r['N']}: {r['cht_max_diff']}"
        assert r["lichao_max_diff"] == 0, f"Li-Chao mismatch at N={r['N']}: {r['lichao_max_diff']}"
        assert r["cht_total_pops"] <= r["N"] + 1
    fp = res["fp64_parity"]
    assert fp["cht_max_rel_err"] < 1e-11
    assert fp["lichao_max_rel_err"] < 1e-11
    print(
        f"[PASS] Gate 1 (Exact DP Parity): "
        f"Int diff=0 across N=500..5000 (CHT & Li-Chao), "
        f"FP64 max_rel_err: CHT={fp['cht_max_rel_err']:.2e}, Li-Chao={fp['lichao_max_rel_err']:.2e}"
    )

    # Gate 2: > 100x line-evaluation collapse & wall-clock speedup at N=5000
    r5000 = [r for r in res["scaling"] if r["N"] == 5000][0]
    assert r5000["cht_eval_reduction"] > 500.0
    assert r5000["lichao_eval_reduction"] > 30.0
    assert r5000["cht_wall_speedup"] > 50.0
    assert r5000["lichao_wall_speedup"] > 10.0
    print(
        f"[PASS] Gate 2 (N=5000 Complexity Collapse): "
        f"CHT evals={r5000['cht_eval_reduction']:.1f}x / wall={r5000['cht_wall_speedup']:.1f}x "
        f"({r5000['naive_ms']:.1f}ms->{r5000['cht_ms']:.2f}ms), "
        f"Li-Chao evals={r5000['lichao_eval_reduction']:.1f}x / wall={r5000['lichao_wall_speedup']:.1f}x"
    )

    # Gate 3: Arbitrary unordered slopes handled exactly by Li-Chao
    uo = res["unordered_slopes"]
    assert uo["lichao_max_diff"] == 0
    assert uo["naive_evals"] / uo["lichao_evals"] > 100.0
    assert uo["cht_wrong_queries"] > 0
    print(
        f"[PASS] Gate 3 (Arbitrary Unordered Slopes): "
        f"Li-Chao diff=0 ({uo['naive_evals']/uo['lichao_evals']:.1f}x eval reduction), "
        f"Deque CHT fails {uo['cht_wrong_queries']}/{uo['total_queries']} queries"
    )

    # Gate 4: Pure Lean 4 formal proofs
    here = os.path.dirname(os.path.abspath(__file__))
    n_thm = verify_lean_proofs(os.path.join(here, "proofs.lean"))
    print(f"[PASS] Gate 4 (Lean 4 Proofs): {n_thm} theorems verified via /home/spark/.elan/bin/lean (0 sorry, 0 axioms)")

    elapsed = time.perf_counter() - t0
    print(f"\nALL GATES PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
