"""Deterministic verification contract for fhe-ckks-bootstrapping-poly-opt."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import run_benchmark


def main() -> int:
    res = run_benchmark(num_layers=12, seed=42)

    relu = res["relu"]
    gelu = res["gelu"]
    softmax = res["softmax"]
    f1_gelu = res["f1_gelu"]
    f3_softmax = res["f3_softmax"]
    dp_sched = res["dp_sched"]
    f2_sched = res["f2_sched"]
    f1_sched = res["f1_sched"]

    # Claim C1: CompositeMinimaxBSGSEvaluator accuracy & depth
    assert relu.linf_error < 0.02, f"Composite ReLU L_inf too high: {relu.linf_error}"
    assert relu.rel_l2_error < 0.03, f"Composite ReLU rel L2 too high: {relu.rel_l2_error}"
    assert relu.mult_depth == 7 and relu.effective_degree == 28
    assert gelu.linf_error < 5e-3, f"BSGS GELU L_inf too high: {gelu.linf_error}"
    assert gelu.mult_depth == 4 and gelu.mult_depth < f1_gelu.mult_depth
    assert softmax.linf_error < 5e-3, f"Range-reduced Softmax L_inf too high: {softmax.linf_error}"
    assert softmax.rel_l2_error < 5e-3, f"Range-reduced Softmax rel L2 too high: {softmax.rel_l2_error}"

    # Claim C2: DPBootstrapLevelScheduler beats F2 & F1
    assert dp_sched.num_bootstraps == 5, f"Expected 5 DP bootstraps, got {dp_sched.num_bootstraps}"
    assert f2_sched.num_bootstraps == 12, f"Expected 11 F2 bootstraps, got {f2_sched.num_bootstraps}"
    assert dp_sched.num_bootstraps < f2_sched.num_bootstraps
    assert res["dp_vs_f2_boot_reduction_x"] >= 2.0
    assert res["dp_vs_f2_cost_speedup_x"] >= 2.0
    assert res["dp_vs_f1_cost_speedup_x"] >= 2.0

    # Falsification gates: F1 and F3 fail accuracy
    assert f1_gelu.linf_error > 10.0, f"Expected F1 Taylor GELU divergence on [-4,4], got {f1_gelu.linf_error}"
    assert f3_softmax.linf_error > 0.25, f"Expected F3 unscaled Softmax failure, got {f3_softmax.linf_error}"

    # Verify Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proofs_path = Path(__file__).parent / "proofs.lean"
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stderr}"

    print("PASS: fhe-ckks-bootstrapping-poly-opt")
    print(f"  C1 ReLU:    L_inf={relu.linf_error:.5f}, relL2={relu.rel_l2_error:.5f}, depth={relu.mult_depth}, eff_deg={relu.effective_degree}")
    print(f"  C1 GELU:    L_inf={gelu.linf_error:.5f}, relL2={gelu.rel_l2_error:.5f}, depth={gelu.mult_depth} vs F1={f1_gelu.mult_depth}")
    print(f"  C1 Softmax: L_inf={softmax.linf_error:.5f}, relL2={softmax.rel_l2_error:.5f}, depth={softmax.mult_depth}")
    print(f"  C2 DP Boot: {dp_sched.num_bootstraps} boots (cost={dp_sched.total_fhe_cost:.1f}) vs F2={f2_sched.num_bootstraps} boots ({res['dp_vs_f2_boot_reduction_x']:.2f}x boot reduction, {res['dp_vs_f2_cost_speedup_x']:.2f}x cost speedup)")
    print(f"  F1 Taylor:  L_inf={f1_gelu.linf_error:.2f}, F1 sched cost={f1_sched.total_fhe_cost:.1f} ({res['dp_vs_f1_cost_speedup_x']:.2f}x slower)")
    print(f"  F3 Softmax: L_inf={f3_softmax.linf_error:.4f}, relL2={f3_softmax.rel_l2_error:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
