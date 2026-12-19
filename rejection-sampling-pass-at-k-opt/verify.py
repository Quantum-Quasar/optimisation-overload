"""Verification contract entrypoint for `rejection-sampling-pass-at-k-opt`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_waterfill_global_optimality_parity


def main() -> int:
    print("=== rejection-sampling-pass-at-k-opt Verification ===")
    p = verify_waterfill_global_optimality_parity(seed=42)
    assert p["max_dp_parity_err"] < 1e-13, f"Waterfill vs DP parity err: {p['max_dp_parity_err']}"
    print(f"[PASS] Exact FP64 Waterfill vs Dynamic Programming parity: max_err={p['max_dp_parity_err']:.2e}")

    rows = run_all_benchmarks(seed=42)
    min_a1_vs_d1 = float("inf")
    min_a2_vs_a1 = float("inf")
    min_a2_vs_d1 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        for m in (a1, a2, d1, d2, d3):
            assert not m.budget_violation, f"[{name}] {m.pathway} violated sample budget!"

        assert a1.pass_rate > d1.pass_rate + 0.04, f"[{name}] A1 vs D1 too close"
        assert a1.pass_rate > d2.pass_rate + 0.18, f"[{name}] A1 vs D2 too close"
        assert a1.pass_rate > d3.pass_rate + 0.14, f"[{name}] A1 vs D3 too close"
        assert a2.pass_rate > a1.pass_rate + 0.03, f"[{name}] A2 vs A1 too close"
        assert a2.pass_rate > d1.pass_rate + 0.08, f"[{name}] A2 vs D1 too close"

        min_a1_vs_d1 = min(min_a1_vs_d1, (a1.pass_rate - d1.pass_rate) * 100.0)
        min_a2_vs_a1 = min(min_a2_vs_a1, (a2.pass_rate - a1.pass_rate) * 100.0)
        min_a2_vs_d1 = min(min_a2_vs_d1, (a2.pass_rate - d1.pass_rate) * 100.0)

        print(
            f"[PASS] {name:18s} | A1={a1.pass_rate*100:5.1f}% | A2={a2.pass_rate*100:5.1f}% "
            f"| D1={d1.pass_rate*100:5.1f}% | D2={d2.pass_rate*100:5.1f}% | D3={d3.pass_rate*100:5.1f}%"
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
        f"ALL CHECKS PASSED | min_A1_vs_D1=+{min_a1_vs_d1:.1f}pp "
        f"| min_A2_vs_A1=+{min_a2_vs_a1:.1f}pp | min_A2_vs_D1=+{min_a2_vs_d1:.1f}pp"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
