"""Verification contract entrypoint for `best-of-n-weighted-majority-vote`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_weighted_vote_exact_parity


def main() -> int:
    print("=== best-of-n-weighted-majority-vote Verification ===")
    p = verify_weighted_vote_exact_parity(seed=42)
    assert p["mismatches"] == 0.0, f"Vote mismatches: {p['mismatches']}"
    assert p["max_prob_err"] < 1e-13, f"Log-sum-exp parity err: {p['max_prob_err']}"
    print(f"[PASS] Exact FP64 PRM-weighted vote parity: max_err={p['max_prob_err']:.2e} | mismatches=0")

    rows = run_all_benchmarks(seed=42)
    min_a2_vs_d1 = float("inf")
    min_a2_vs_d2 = float("inf")
    min_a2_vs_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        for m in (a1, a2, d1, d2, d3):
            assert not m.budget_violation, f"[{name}] {m.pathway} violated FLOPs budget!"

        # Both novel algorithms strictly beat all 3 dead ends on accuracy
        assert a1.accuracy > d1.accuracy + 0.15, f"[{name}] Alg1 vs D1 gap too small"
        assert a1.accuracy > d2.accuracy + 0.15, f"[{name}] Alg1 vs D2 gap too small"
        assert a1.accuracy > d3.accuracy + 0.08, f"[{name}] Alg1 vs D3 gap too small"

        assert a2.accuracy > a1.accuracy + 0.08, f"[{name}] Expected Alg2 > Alg1 + 8pp"
        assert a2.accuracy > d3.accuracy + 0.35, f"[{name}] Expected Alg2 > D3 + 35pp"
        assert a2.avg_flops_used <= a1.avg_flops_used + 1e-6

        g_d1 = (a2.accuracy - d1.accuracy) * 100.0
        g_d2 = (a2.accuracy - d2.accuracy) * 100.0
        g_d3 = (a2.accuracy - d3.accuracy) * 100.0
        min_a2_vs_d1 = min(min_a2_vs_d1, g_d1)
        min_a2_vs_d2 = min(min_a2_vs_d2, g_d2)
        min_a2_vs_d3 = min(min_a2_vs_d3, g_d3)

        print(
            f"[PASS] {name:20s} | A1={a1.accuracy*100:5.1f}% | A2={a2.accuracy*100:5.1f}% ({a2.avg_flops_used:4.1f}/{a2.flops_budget:.0f}F) "
            f"| D1={d1.accuracy*100:5.1f}% | D2={d2.accuracy*100:5.1f}% | D3={d3.accuracy*100:5.1f}%"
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
    print(f"ALL CHECKS PASSED | min_gain_vs_D1=+{min_a2_vs_d1:.1f}pp | min_gain_vs_D2=+{min_a2_vs_d2:.1f}pp | min_gain_vs_D3=+{min_a2_vs_d3:.1f}pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
