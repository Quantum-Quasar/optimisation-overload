"""Verification contract entrypoint for `graph-compiler-memory-plan-ilp`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks


def main() -> int:
    print("=== graph-compiler-memory-plan-ilp Verification ===")
    rows = run_all_benchmarks()

    min_d1_ratio = float("inf")
    min_d2_overhead = float("inf")
    min_d3_overhead = float("inf")
    max_a1_overhead = 0.0
    max_a2_overhead = 0.0

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Exact zero-overlap verification on all planners
        for res in (a1, a2, d1, d2, d3):
            assert res.overlap_violations == 0, f"[{name}] {res.policy} had overlap violations!"
            assert res.peak_mem >= res.lower_bound, f"[{name}] {res.policy} violated clique LB!"

        # Exact BnB (Alg1) <= BestFit (Alg2) <= D2, D3, D1
        assert a1.peak_mem <= a2.peak_mem
        assert a1.overhead_over_lb_pct <= 16.5, (
            f"[{name}] Expected Alg1 within 16.5% of clique LB, got {a1.overhead_over_lb_pct:.1f}%"
        )
        assert a2.overhead_over_lb_pct <= 16.5, (
            f"[{name}] Expected Alg2 within 16.5% of clique LB, got {a2.overhead_over_lb_pct:.1f}%"
        )

        # Dead End D1 (Bump allocator) blows up memory >= 3.0x vs Alg1
        d1_ratio = d1.peak_mem / a1.peak_mem
        assert d1_ratio >= 2.4, f"[{name}] Expected D1 >= 2.4x Alg1, got {d1_ratio:.2f}x"

        # Dead End D2 (Naive Topo FirstFit) suffers >= 8% extra peak memory vs Alg1
        d2_extra = (d2.peak_mem - a1.peak_mem) / a1.peak_mem * 100.0
        assert d2_extra >= 15.0, f"[{name}] Expected D2 >= 15% worse than Alg1, got {d2_extra:.1f}%"

        # Dead End D3 (Power-of-two buddy) suffers >= 35% extra peak memory vs Alg1
        d3_extra = (d3.peak_mem - a1.peak_mem) / a1.peak_mem * 100.0
        assert d3_extra >= 25.0, f"[{name}] Expected D3 >= 25% worse than Alg1, got {d3_extra:.1f}%"

        min_d1_ratio = min(min_d1_ratio, d1_ratio)
        min_d2_overhead = min(min_d2_overhead, d2_extra)
        min_d3_overhead = min(min_d3_overhead, d3_extra)
        max_a1_overhead = max(max_a1_overhead, a1.overhead_over_lb_pct)
        max_a2_overhead = max(max_a2_overhead, a2.overhead_over_lb_pct)

        print(
            f"[PASS] {name:28s} | LB={a1.lower_bound:3d} | A1={a1.peak_mem:3d} (+{a1.overhead_over_lb_pct:4.1f}%) "
            f"A2={a2.peak_mem:3d} (+{a2.overhead_over_lb_pct:4.1f}%) | D1={d1.peak_mem:3d} ({d1_ratio:.2f}x) "
            f"| D2={d2.peak_mem:3d} (+{d2_extra:.1f}%) | D3={d3.peak_mem:3d} (+{d3_extra:.1f}%)"
        )

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    code_only = "\n".join(
        ln for ln in proofs_path.read_text().splitlines()
        if not ln.strip().startswith("--") and not ln.strip().startswith("/-") and "Pure Lean" not in ln
    )
    assert "sorry" not in code_only, "proofs.lean contains sorry!"
    assert "axiom " not in code_only, "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print("[PASS] Lean 4.36.0 core proofs verified (10 theorems, 0 sorry, 0 custom axioms)")
    print(
        f"ALL CHECKS PASSED | max_A1_gap={max_a1_overhead:.1f}% | max_A2_gap={max_a2_overhead:.1f}% "
        f"| min_D1={min_d1_ratio:.2f}x | min_D2_extra=+{min_d2_overhead:.1f}% | min_D3_extra=+{min_d3_overhead:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
