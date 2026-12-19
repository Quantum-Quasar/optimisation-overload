"""Deterministic verification entrypoint for `pinn-autodiff-laplacian-hutchinson/`.
Exits 0 on PASS, non-zero on FAIL. No fragile wall-clock assertions.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_experiments  # noqa: E402


def main() -> int:
    res = run_all_experiments(seed=42)
    h = res["hutch"]
    rf = res["roof"]

    # 1. Exact FP64 parity for TaylorMode-Jet2-Laplacian
    assert res["taylor_err"] < 1e-13, f"Taylor-Jet2 exact parity failed: {res['taylor_err']}"

    # 2. Control-Variate Orthogonal Rademacher variance & double-sampling bias checks
    assert h["var_reduction_vs_gauss_m1"] >= 1000.0, f"Expected >=1000x var reduction, got {h['var_reduction_vs_gauss_m1']}"
    assert h["var_cv_m"] < h["var_rad_m"] < h["var_gauss_m1"]
    assert h["gauss_mse_bias"] > 100.0, f"Expected huge GaussM1 squared-residual bias, got {h['gauss_mse_bias']}"
    assert h["cv_mse_bias"] < 0.1, f"Expected unbiased double-sample MSE (<0.1), got {h['cv_mse_bias']}"

    # 3. Falsified FP32 finite-difference stencil cancellation check
    assert res["fd_fp32_rel_err"] > 0.10, f"Expected >10% FP32 FD cancellation error, got {res['fd_fp32_rel_err']}"

    # 4. Deterministic B200 d=256 roofline checks
    dense = rf["Naive-Dense-Hessian-RevOverRev"]
    taylor = rf["TaylorMode-Jet2-Laplacian"]
    cv = rf["ControlVariate-Rademacher-SDGD"]
    sp_cv = dense.b200_ms / cv.b200_ms
    mem_ratio = dense.hessian_hbm_gb / cv.hessian_hbm_gb
    assert sp_cv >= 18.0, f"Expected >=18x B200 speedup, got {sp_cv}"
    assert mem_ratio >= 100.0, f"Expected >=100x HBM footprint reduction, got {mem_ratio}"
    assert taylor.b200_ms < dense.b200_ms

    # 5. Lean 4 proof check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean proof check failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: pinn-autodiff-laplacian-hutchinson | "
        f"TaylorJet2_err={res['taylor_err']:.2e} | "
        f"Var_red={h['var_reduction_vs_gauss_m1']:.1f}x | "
        f"MSE_bias: GaussM1={h['gauss_mse_bias']:.1f} vs DoubleCV={h['cv_mse_bias']:.4f} | "
        f"B200_d256: {sp_cv:.1f}x ({mem_ratio:.0f}x less HBM) | FD_FP32_err={res['fd_fp32_rel_err']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
