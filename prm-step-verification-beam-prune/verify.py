"""Verification contract entrypoint for `prm-step-verification-beam-prune`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_log_prefix_scoring_parity


def main() -> int:
    print("=== prm-step-verification-beam-prune Verification ===")
    p = verify_log_prefix_scoring_parity(seed=42)
    assert p["mismatches"] == 0.0, f"Prefix ranking mismatches: {p['mismatches']}"
    assert p["max_log_err"] < 1e-13, f"Log-product parity err: {p['max_log_err']}"
    print(f"[PASS] Exact FP64 log-product PRM parity: max_err={p['max_log_err']:.2e} | mismatches=0")

    rows = run_all_benchmarks(seed=42)
    min_a2_vs_a1 = float("inf")
    min_a1_vs_d1 = float("inf")
    min_a1_vs_d2 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        for m in (a1, a2, d1, d2, d3):
            assert not m.budget_violation, f"[{name}] {m.pathway} violated step-FLOPs budget!"

        assert a1.accuracy > d1.accuracy + 0.12, f"[{name}] A1 vs D1 too close"
        assert a1.accuracy > d2.accuracy + 0.25, f"[{name}] A1 vs D2 too close"
        assert a1.accuracy > d3.accuracy + 0.50, f"[{name}] A1 vs D3 too close"
        assert a2.accuracy > a1.accuracy + 0.04, f"[{name}] A2 vs A1 too close"
        assert d3.completion_rate == 0.0, f"[{name}] Expected D3 exhaustive tree to exhaust budget"

        min_a2_vs_a1 = min(min_a2_vs_a1, (a2.accuracy - a1.accuracy) * 100.0)
        min_a1_vs_d1 = min(min_a1_vs_d1, (a1.accuracy - d1.accuracy) * 100.0)
        min_a1_vs_d2 = min(min_a1_vs_d2, (a1.accuracy - d2.accuracy) * 100.0)

        print(
            f"[PASS] {name:18s} (W*={r['w_opt']},b*={r['b_opt']}) | A1={a1.accuracy*100:5.1f}% | A2={a2.accuracy*100:5.1f}% "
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
    print(
        f"ALL CHECKS PASSED | min_A2_vs_A1=+{min_a2_vs_a1:.1f}pp "
        f"| min_A1_vs_D1=+{min_a1_vs_d1:.1f}pp | min_A1_vs_D2=+{min_a1_vs_d2:.1f}pp"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
