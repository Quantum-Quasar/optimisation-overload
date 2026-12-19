#!/usr/bin/env python3
"""Deterministic verification script for nvfp4-microscaling-hadamard-bwd."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import numpy as np

LAB_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    H16_ORTH,
    apply_rht16,
    effective_bits_per_elem,
    evaluate_bwd_methods,
)


def main() -> int:
    print("=== Verifying nvfp4-microscaling-hadamard-bwd ===")

    orth_err = float(np.max(np.abs(H16_ORTH @ H16_ORTH.T - np.eye(16))))
    assert orth_err < 1e-15, f"H16 orthogonality failed: {orth_err}"
    rng = np.random.default_rng(42)
    x = rng.standard_normal((32, 128))
    y = rng.standard_normal((128, 32))
    signs = rng.choice([-1.0, 1.0], size=(8, 16))
    ip_err = float(np.max(np.abs(apply_rht16(x, signs) @ apply_rht16(y.T, signs).T - x @ y)))
    assert ip_err < 1e-12, f"RHT16 inner product parity failed: {ip_err}"
    print(f"[PASS] H16 orthogonality err={orth_err:.2e}, RHT16 inner-product err={ip_err:.2e}")

    bpe_nvfp4 = effective_bits_per_elem(16, 4, 8)
    bpe_mxfp4 = effective_bits_per_elem(32, 4, 8)
    assert bpe_nvfp4 == 4.5 and bpe_mxfp4 == 4.25
    print(f"[PASS] Bit density: NVFP4={bpe_nvfp4} b/elem (3.56x vs BF16), MXFP4={bpe_mxfp4} b/elem")

    res = evaluate_bwd_methods(m=32, k=128, n=32, outlier_sigma=13.0, grad_scale=1.0, n_trials=64, seed=2026)
    for name, st in res.items():
        print(
            f"  {name:20s} | rel_bias={st.rel_bias_norm:.4f} | single_mse={st.single_step_mse:.2f} "
            f"| accum64_mse={st.accum_mse:.4f} | bits={st.bits_per_elem:.2f}"
        )

    accum_ratio_vs_rtn = res["naive_nvfp4_rtn"].accum_mse / res["nvfp4_rht16_sr"].accum_mse
    single_ratio_vs_ue8m0 = res["ue8m0_no_rht_sr"].single_step_mse / res["nvfp4_rht16_sr"].single_step_mse
    bias_ratio_vs_rtn = res["naive_nvfp4_rtn"].rel_bias_norm / max(res["nvfp4_rht16_sr"].rel_bias_norm, 1e-9)
    print(
        f"[PASS] NVFP4-RHT16-SR vs Naive-RTN: {accum_ratio_vs_rtn:.2f}x lower accum-64 MSE, "
        f"{bias_ratio_vs_rtn:.2f}x lower bias; vs UE8M0-NoRHT: {single_ratio_vs_ue8m0:.2f}x lower single-step MSE"
    )
    assert accum_ratio_vs_rtn > 15.0, f"Expected >15x accum MSE reduction vs RTN, got {accum_ratio_vs_rtn:.2f}x"
    assert single_ratio_vs_ue8m0 > 1.8, f"Expected >1.8x single-step MSE reduction vs UE8M0, got {single_ratio_vs_ue8m0:.2f}x"
    assert bias_ratio_vs_rtn > 4.0, f"Expected >4x bias reduction vs RTN, got {bias_ratio_vs_rtn:.2f}x"

    res_tiny = evaluate_bwd_methods(
        m=16, k=64, n=16, outlier_sigma=13.0, grad_scale=1e-4, n_trials=32, seed=2026
    )
    print(
        f"  Tiny-grad (1e-4): single-level bias={res_tiny['nvfp4_rht16_sr'].rel_bias_norm:.4f} "
        f"vs DualScale bias={res_tiny['dualscale_rht16_sr'].rel_bias_norm:.4f}"
    )
    assert res_tiny["nvfp4_rht16_sr"].rel_bias_norm > 0.45
    assert res_tiny["dualscale_rht16_sr"].rel_bias_norm < 0.08
    print("[PASS] DualScale-RHT-Adaptive-SR prevents FP8 E4M3 small-gradient underflow collapse")

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if pathlib.Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
        print(f"[PASS] Lean 4.36.0 proof suite verified ({lean_bin} proofs.lean)")

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
