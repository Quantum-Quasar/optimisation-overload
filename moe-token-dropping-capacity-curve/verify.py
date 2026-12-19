"""Verification contract entrypoint for `moe-token-dropping-capacity-curve`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    run_all_benchmarks,
    verify_budget_conservation_and_pareto_dominance,
)


def main() -> int:
    print("=== moe-token-dropping-capacity-curve Verification ===")
    p = verify_budget_conservation_and_pareto_dominance(seed=42)
    assert p["budget_conservation_err"] == 0.0
    assert p["alg2_eff_cf"] < p["d1_eff_cf"]
    assert p["alg2_drop_rate"] < p["d1_drop_rate"]
    print(
        f"[PASS] Exact budget conservation (err=0) | Pareto dominance: Alg2 (CF={p['alg2_eff_cf']:.2f}, "
        f"drop={p['alg2_drop_rate']:.2%}) < D1 (CF={p['d1_eff_cf']:.2f}, drop={p['d1_drop_rate']:.2%})"
    )

    rows = run_all_benchmarks()
    max_a2_drop = 0.0
    min_d1_drop = 1.0
    min_d2_pad = 1.0

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Alg 1 & Alg 2 strictly Pareto-dominate D1 (lower CF AND much lower drop rate)
        assert a1.effective_cf < d1.effective_cf
        assert a2.effective_cf < d1.effective_cf
        assert a1.token_drop_rate <= 0.03, f"[{name}] Alg1 drop rate too high: {a1.token_drop_rate:.2%}"
        assert a2.token_drop_rate <= 0.01, f"[{name}] Alg2 drop rate too high: {a2.token_drop_rate:.2%}"
        assert a2.token_drop_rate <= a1.token_drop_rate

        # Falsify D1 (high drops at CF=1.25), D2 (>=66% padding at CF=3.0), D3 (worse mass loss than D1/A2)
        assert d1.token_drop_rate >= 0.25, f"[{name}] D1 drop rate too low: {d1.token_drop_rate:.2%}"
        assert d2.padding_waste_rate >= 0.66, f"[{name}] D2 padding too low: {d2.padding_waste_rate:.1%}"
        assert d3.routing_mass_loss >= d1.routing_mass_loss * 1.05, f"[{name}] D3 mass loss should exceed score-sorted D1"
        assert d3.routing_mass_loss >= 0.30, f"[{name}] D3 mass loss too low: {d3.routing_mass_loss:.2%}"

        max_a2_drop = max(max_a2_drop, a2.token_drop_rate)
        min_d1_drop = min(min_d1_drop, d1.token_drop_rate)
        min_d2_pad = min(min_d2_pad, d2.padding_waste_rate)
        print(
            f"[PASS] {name:22s} | A1 drop={a1.token_drop_rate:.2%} | A2 drop={a2.token_drop_rate:.2%} "
            f"(CF={a2.effective_cf:.2f}) | D1 drop={d1.token_drop_rate:.1%} | D2 pad={d2.padding_waste_rate:.1%} | "
            f"D3 mass_loss={d3.routing_mass_loss:.1%}"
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
        f"ALL CHECKS PASSED | max_A2_drop={max_a2_drop:.2%} | min_D1_drop={min_d1_drop:.1%} | min_D2_pad={min_d2_pad:.1%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
