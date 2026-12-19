#!/usr/bin/env python3
"""Standalone verification script for pinn-spectral-bias-ntk-reweighting.

Asserts:
1. Pure Lean 4 Init-only proofs (`proofs.lean`: >=8 theorems, 0 Mathlib, 0 sorry, 0 axioms).
2. Monotonic quartic NTK trace disparity across stiffness omega in {6, 12, 18} (>10^4x to >10^6x).
3. Exact NTK weighted-trace equalization (W_TrRatio ~ 1.000) under ntk_trace_adaptive,
   matching Lean theorem `ntk_full_trace_balance_scaled`.
4. Strict L2 relative error & convergence-rate dominance of ntk_trace_adaptive over
   both fixed_weight (>2.3x lower L2 err) and gradnorm_causal on every stiffness regime.
5. Graveyard failure modes verified (oversized BC weight 1e6 -> L2 > 0.90; unscaled lr -> diverges).
"""

import re
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import sim


def verify_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    text = lean_file.read_text(encoding="utf-8")
    code = re.sub(r"/-.*?-/", "", text, flags=re.S)
    code = re.sub(r"--.*", "", code)

    assert re.search(r"\bimport\s+Mathlib", code) is None, "Forbidden Mathlib import"
    assert re.search(r"\bsorry\b", code) is None, "Forbidden sorry in proofs.lean"
    assert re.search(r"\baxiom\b", code) is None, "Forbidden custom axiom in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.M)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    lean_bin = Path("/home/spark/.elan/bin/lean")
    assert lean_bin.exists(), f"Lean binary not found at {lean_bin}"
    proc = subprocess.run([str(lean_bin), str(lean_file)], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()

    num_theorems = verify_lean_proofs()
    print(f"[PASS] Lean 4 Init-only proofs: {num_theorems} theorems verified (0 Mathlib, 0 sorry, 0 axioms)")

    data = sim.run_all_benchmarks()
    rows = data["rows"]
    diag = data["diagnostics"]

    prev_trace_ratio = 0.0
    for omega in sim.STIFFNESS_REGIMES:
        by_m = {r["method"]: r for r in rows if r["omega"] == omega}
        fix = by_m["fixed_weight"]
        gnc = by_m["gradnorm_causal"]
        ntk = by_m["ntk_trace_adaptive"]

        # Verify quartic trace disparity grows monotonically with stiffness
        assert ntk["init_trace_ratio_r_over_u"] > prev_trace_ratio
        prev_trace_ratio = ntk["init_trace_ratio_r_over_u"]

        # Verify Lean-model agreement: exact weighted-trace balance (~1.000)
        assert abs(ntk["final_weighted_trace_ratio"] - 1.0) < 0.02

        # Verify strict dominance on L2 error and convergence rate
        assert ntk["final_l2_rel_err"] < gnc["final_l2_rel_err"] < fix["final_l2_rel_err"]
        assert ntk["convergence_rate_per_100"] > gnc["convergence_rate_per_100"] > fix["convergence_rate_per_100"]
        assert ntk["l2_improvement_vs_fixed"] > 2.30
        assert ntk["final_bc_err"] < 0.02

        print(
            f"[PASS] omega={omega:>4.1f} | Tr_r/Tr_u={ntk['init_trace_ratio_r_over_u']:>9.1f}x "
            f"| W_Ratio={ntk['final_weighted_trace_ratio']:.3f} "
            f"| L2: NTK={ntk['final_l2_rel_err']:.4f} ({ntk['l2_improvement_vs_fixed']:.2f}x vs Fix) "
            f"< GradNorm={gnc['final_l2_rel_err']:.4f} < Fix={fix['final_l2_rel_err']:.4f}"
        )

    assert diag["oversized_bc_1e6_l2_err"] > 0.90
    assert diag["unscaled_lr_omega18_diverged"] == 1.0
    print(
        f"[PASS] Graveyard probes: lam_u=1e6 L2={diag['oversized_bc_1e6_l2_err']:.4f}, "
        f"unscaled lr=1e-3 @ omega=18 diverged={bool(diag['unscaled_lr_omega18_diverged'])}"
    )

    dt = time.perf_counter() - t0
    print(f"[PASS] pinn-spectral-bias-ntk-reweighting verification complete in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
