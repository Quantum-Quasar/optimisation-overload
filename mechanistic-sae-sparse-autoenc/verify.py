"""Deterministic verification contract for mechanistic-sae-sparse-autoenc."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import run_benchmark


def main() -> int:
    res = run_benchmark(seed=42)
    s = res["scale_1m"]
    l1 = res["l1_cmp"]

    # Claim C1: Exact FP64 parity for FusedBlockTopKJumpReLUSAE + 1M-scale reductions
    assert res["fwd_max_err"] < 1e-13, f"Forward parity error: {res['fwd_max_err']}"
    assert res["bwd_max_err"] < 1e-13, f"Backward parity error: {res['bwd_max_err']}"
    assert s.act_memory_reduction_x == 16384.0
    assert s.decoder_flop_reduction_x == 16384.0
    assert s.tiled_peak_reduction_x >= 250.0

    # Claim C2: Exact FP64 parity for ZeroCopySparseFeatureSteeringKernel + 262,144x FLOP reduction
    assert res["steering_parity_err"] < 1e-13, f"Steering parity error: {res['steering_parity_err']}"
    assert s.steering_flop_reduction_x == 262144.0

    # Falsification gates: F2 L1 shrinkage degrades MSE; F3 full re-encode injects off-target drift
    assert l1["f2_mse_degradation_x"] >= 3.0, f"Expected F2 L1 MSE degradation >= 3x, got {l1['f2_mse_degradation_x']}"
    assert res["f3_offtarget_drift_l2"] >= 0.5, f"Expected F3 off-target drift >= 0.5, got {res['f3_offtarget_drift_l2']}"

    # Verify Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proofs_path = Path(__file__).parent / "proofs.lean"
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stderr}"

    print("PASS: mechanistic-sae-sparse-autoenc")
    print(f"  C1 Fused SAE:  fwd_err={res['fwd_max_err']:.2e}, bwd_err={res['bwd_max_err']:.2e}")
    print(f"  C1 1M Scale:   act_mem={s.act_memory_reduction_x:.0f}x (17.18 GB -> 1.05 MB), tiled_peak={s.tiled_peak_reduction_x:.1f}x, dec_flops={s.decoder_flop_reduction_x:.0f}x")
    print(f"  C2 Steering:   parity_err={res['steering_parity_err']:.2e}, steer_flops={s.steering_flop_reduction_x:.0f}x")
    print(f"  F2 L1 Shrink:  TopK_MSE={l1['topk_mse']:.5f} vs L1_MSE={l1['f2_l1_mse']:.5f} ({l1['f2_mse_degradation_x']:.2f}x worse)")
    print(f"  F3 Re-encode:  offtarget_drift_L2={res['f3_offtarget_drift_l2']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
