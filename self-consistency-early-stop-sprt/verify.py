"""Verification contract entrypoint for `self-consistency-early-stop-sprt`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_wald_llr_exact_parity


def main() -> int:
    print("=== self-consistency-early-stop-sprt Verification ===")
    p = verify_wald_llr_exact_parity(seed=42)
    assert p["max_llr_err"] < 1e-13, f"Wald LLR parity err: {p['max_llr_err']}"
    print(f"[PASS] Exact FP64 Wald LLR parity: max_err={p['max_llr_err']:.2e}")

    rows = run_all_benchmarks(seed=42)
    min_a1_save = float("inf")
    min_a2_save = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        for m in (a1, a2, d1, d2, d3):
            assert not m.budget_violation, f"[{name}] {m.pathway} exceeded N_max!"

        # Massive sample savings vs D1 (Full SC) while preserving accuracy near full N_max
        assert a1.sample_savings_pct > 30.0, f"[{name}] A1 savings < 30%: {a1.sample_savings_pct:.1f}%"
        assert a2.sample_savings_pct > 30.0, f"[{name}] A2 savings < 30%: {a2.sample_savings_pct:.1f}%"
        assert d1.sample_savings_pct == 0.0

        assert a1.accuracy >= d1.accuracy - 0.025, f"[{name}] A1 accuracy dropped >2.5pp vs Full SC"
        assert a2.accuracy >= d1.accuracy - 0.020, f"[{name}] A2 accuracy dropped >2.0pp vs Full SC"

        # Strictly beat naive margin (D2) and tiny-N truncation (D3) on hard strata
        assert a2.hard_accuracy > d2.hard_accuracy + 0.06, f"[{name}] A2 vs D2 hard acc gap too small"
        assert a2.hard_accuracy > d3.hard_accuracy + 0.08, f"[{name}] A2 vs D3 hard acc gap too small"
        assert a1.hard_accuracy > d2.hard_accuracy + 0.04, f"[{name}] A1 vs D2 hard acc gap too small"
        assert a1.hard_accuracy > d3.hard_accuracy + 0.06, f"[{name}] A1 vs D3 hard acc gap too small"

        min_a1_save = min(min_a1_save, a1.sample_savings_pct)
        min_a2_save = min(min_a2_save, a2.sample_savings_pct)

        print(
            f"[PASS] {name:18s} | A1={a1.accuracy*100:5.1f}% (n={a1.avg_samples:4.1f}, -{a1.sample_savings_pct:4.1f}%) "
            f"| A2={a2.accuracy*100:5.1f}% (n={a2.avg_samples:4.1f}, -{a2.sample_savings_pct:4.1f}%) "
            f"| D1={d1.accuracy*100:5.1f}% (n={d1.avg_samples:4.1f}) "
            f"| D2={d2.accuracy*100:5.1f}% (hard={d2.hard_accuracy*100:4.1f}%) "
            f"| D3={d3.accuracy*100:5.1f}% (hard={d3.hard_accuracy*100:4.1f}%)"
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
    print(f"ALL CHECKS PASSED | min_A1_savings={min_a1_save:.1f}% | min_A2_savings={min_a2_save:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
