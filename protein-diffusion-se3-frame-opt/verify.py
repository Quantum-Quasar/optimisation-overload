"""
Verification entrypoint for `protein-diffusion-se3-frame-opt/`.
Deterministic, zero fragile wall-clock assertions, exits 0 on PASS.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks  # noqa: E402


def main() -> int:
    res = run_all_benchmarks(seed=42)

    # 1. Exact FP64 parity for Fused-FlashIPA-SRAM (< 1e-12)
    assert res["fused_logits_err"] < 1e-12, f"Fused logits err too high: {res['fused_logits_err']}"
    assert res["fused_scalar_err"] < 1e-12, f"Fused scalar err too high: {res['fused_scalar_err']}"
    assert res["fused_point_err"] < 1e-12, f"Fused point err too high: {res['fused_point_err']}"

    # 2. Exact FP64 parity for LocalFrame-Cayley-BlockSparse-IPA (< 1e-12)
    assert res["sparse_scalar_err"] < 1e-12, f"Sparse scalar err too high: {res['sparse_scalar_err']}"
    assert res["sparse_point_err"] < 1e-12, f"Sparse point err too high: {res['sparse_point_err']}"

    # 3. Exact SE(3) equivariance (< 1e-12)
    eq = res["equivariance"]
    assert eq["scalar_invariance_err"] < 1e-12, f"SE(3) scalar err: {eq}"
    assert eq["point_local_invariance_err"] < 1e-12, f"SE(3) point err: {eq}"

    # 4. Cayley SO(3) exactness vs Naive-Euler falsification
    ret = res["retraction"]
    assert ret["cayley_orth_err"] < 1e-12, f"Cayley orth err: {ret['cayley_orth_err']}"
    assert ret["cayley_det_err"] < 1e-12, f"Cayley det err: {ret['cayley_det_err']}"
    assert ret["euler_orth_err"] > 1.0, f"Expected Naive-Euler drift > 1.0, got {ret['euler_orth_err']}"

    # 5. FP16 unscaled coord overflow falsification
    fp16 = res["fp16_fail"]
    assert fp16["fp16_nonfinite_fraction"] == 1.0, f"Expected 100% FP16 overflow, got {fp16}"

    # 6. Roofline speedups at N=1024 and N=2048
    rf1024 = res["roofline_1024"]
    u1024, f1024, s1024 = rf1024["unfused_dense"], rf1024["fused_flash_ipa"], rf1024["block_sparse_ipa"]
    hbm_red_1024 = u1024.hbm_bytes / f1024.hbm_bytes
    speedup_fused_1024 = u1024.b200_ms / f1024.b200_ms
    speedup_sparse_1024 = u1024.b200_ms / s1024.b200_ms
    assert hbm_red_1024 > 20.0, f"HBM reduction {hbm_red_1024:.2f}x <= 20x"
    assert speedup_fused_1024 > 15.0, f"Fused B200 speedup {speedup_fused_1024:.2f}x <= 15x"
    assert speedup_sparse_1024 > 100.0, f"Sparse B200 speedup {speedup_sparse_1024:.2f}x <= 100x"

    # 7. Machine-checked Lean 4 proofs (if lean binary is available)
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proofs_path = LAB_DIR / "proofs.lean"
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print(
        f"PASS protein-diffusion-se3-frame-opt | "
        f"fused_err={res['fused_point_err']:.2e} | sparse_err={res['sparse_point_err']:.2e} | "
        f"se3_err={eq['point_local_invariance_err']:.2e} | "
        f"cayley_orth={ret['cayley_orth_err']:.2e} vs euler={ret['euler_orth_err']:.2e} | "
        f"N=1024 HBM_red={hbm_red_1024:.1f}x fused_B200={speedup_fused_1024:.1f}x "
        f"sparse_B200={speedup_sparse_1024:.1f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
