#!/usr/bin/env python3
"""Full deterministic verification suite for NVFP4-DualHadamard GEMM lab.

Checks:
  1. Bit-exact FP4-E2M1 and FP8-E4M3FN grids and E8M0 power-of-2 ceil bounds.
  2. Rademacher Hadamard orthogonality (H H^T = I) and GEMM inner-product invariance.
  3. Heavy-tailed LLM GEMM SNR & rel-L2 dominance across Gaussian, Student-t3,
     ±12sigma cross-operand outliers, and ±20sigma cross-operand outliers.
  4. E8M0 power-of-2 sawtooth scale-phase ripple vs flat E4M3 micro-scale.
  5. Single-level E4M3 overflow cliff (> 2,688) vs two-level FP32+E4M3 rescaling.
  6. Pure Lean 4 Init formalization (zero Mathlib, zero sorry, zero custom axioms,
     >= 8 theorems) verified via `/home/spark/.elan/bin/lean proofs.lean`.

Exits 0 on PASS, non-zero on any failure.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from sim import (
    FP4_E2M1_MAX,
    FP8_E4M3_MAX,
    apply_block_hadamard,
    quantize_e8m0_ceil,
    quantize_fp4_e2m1,
    quantize_fp8_e4m3,
    rademacher_hadamard,
    run_gemm_comparison,
)


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 block (`/- ... -/`) and line (`-- ...`) comments."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def verify_lean_proofs(lab_dir: Path) -> int:
    proofs_path = lab_dir / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    raw = proofs_path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw)

    assert "import Mathlib" not in code, "Forbidden Mathlib import found in proofs.lean"
    assert re.search(r"\bsorry\b", code) is None, "Forbidden sorry found in proofs.lean"
    assert re.search(r"\baxiom\b", code) is None, "Forbidden custom axiom found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    lean_bin = Path(os.environ.get("HOME", "/home/spark")) / ".elan" / "bin" / "lean"
    if not lean_bin.exists():
        lean_bin = Path("/home/spark/.elan/bin/lean")
    assert lean_bin.exists(), f"Lean binary not found at {lean_bin}"

    proc = subprocess.run(
        [str(lean_bin), str(proofs_path)],
        cwd=str(lab_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Lean verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    assert proc.stdout.strip() == "" and proc.stderr.strip() == "", (
        f"Unexpected Lean warnings/output:\n{proc.stdout}\n{proc.stderr}"
    )
    return len(theorems)


def verify_numerics() -> dict:
    # 1. Format grid invariants
    exact_fp4 = np.array([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    assert np.allclose(quantize_fp4_e2m1(exact_fp4), exact_fp4), "FP4-E2M1 exact grid mismatch"
    assert float(quantize_fp4_e2m1(np.array([100.0]))[0]) == FP4_E2M1_MAX
    assert float(quantize_fp8_e4m3(np.array([1000.0]))[0]) == FP8_E4M3_MAX

    # E8M0 sawtooth overshoot just above power of 2
    s_e8 = float(quantize_e8m0_ceil(np.array([1.05]))[0])
    s_e4 = float(quantize_fp8_e4m3(np.array([1.05]))[0])
    assert s_e8 == 2.0, f"Expected E8M0 ceil(1.05)=2.0, got {s_e8}"
    assert abs(s_e4 - 1.05) < 0.08, f"Expected E4M3(1.05) close to 1.05, got {s_e4}"

    # 2. Hadamard orthogonality & GEMM invariance
    H64 = rademacher_hadamard(64, seed=202)
    assert np.allclose(H64 @ H64.T, np.eye(64), atol=1e-12), "H64 not orthogonal"
    rng = np.random.default_rng(7)
    X = rng.standard_normal((32, 128))
    W = rng.standard_normal((16, 128))
    Y_ref = X @ W.T
    Y_rot = apply_block_hadamard(X, H64) @ apply_block_hadamard(W, H64).T
    assert np.allclose(Y_ref, Y_rot, atol=1e-11), "Hadamard GEMM invariance violated"

    # 3. GEMM comparison across all 4 workloads
    res = run_gemm_comparison(seed=42)
    assert res["h16_ortho_err"] < 1e-12
    assert res["h64_ortho_err"] < 1e-12
    by_mode = {row["mode"]: row for row in res["gemm_rows"]}

    # Gaussian: NVFP4-DualHadamard beats MXFP4-E8M0 by >= 1.5 dB and Naive-FP4 by >= 2.5 dB
    g = by_mode["gaussian"]
    assert g["nvfp4_dual_snr"] - g["mxfp4_snr"] >= 1.5
    assert g["nvfp4_dual_snr"] - g["naive_fp4_snr"] >= 2.5

    # Student-t3: strong outlier flattening (>= 4x) & beats MXFP4 by >= 2.5 dB, Naive by >= 12 dB
    t3 = by_mode["student_t3"]
    assert t3["inf_flatten_x"] >= 4.0
    assert t3["nvfp4_dual_snr"] - t3["mxfp4_snr"] >= 2.5
    assert t3["nvfp4_dual_snr"] - t3["naive_fp4_snr"] >= 12.0

    # ±12sigma cross-operand outliers: NVFP4-DualHadamard beats Unrotated (>= 3 dB), MXFP4 (>= 5 dB)
    o12 = by_mode["outlier_12sigma_cross"]
    assert o12["inf_flatten_x"] >= 2.0
    assert o12["nvfp4_dual_snr"] - o12["nvfp4_unrot_snr"] >= 3.0
    assert o12["nvfp4_dual_snr"] - o12["mxfp4_snr"] >= 5.0
    assert o12["nvfp4_dual_l2"] < o12["mxfp4_l2"]

    # ±20sigma cross-operand outliers: NVFP4-DualHadamard beats Unrotated (>= 4.5 dB), MXFP4 (>= 7.5 dB)
    o20 = by_mode["outlier_20sigma_cross"]
    assert o20["inf_flatten_x"] >= 3.0
    assert o20["nvfp4_dual_snr"] - o20["nvfp4_unrot_snr"] >= 4.5
    assert o20["nvfp4_dual_snr"] - o20["mxfp4_snr"] >= 7.5

    # 4. Scale-phase ripple test
    r105 = [r for r in res["ripple_rows"] if abs(r["phase_mult"] - 1.05) < 1e-9][0]
    assert r105["nv_advantage_db"] >= 2.0, f"Expected >=2.0 dB advantage at 1.05x, got {r105}"
    nv_snrs = [r["nvfp4_snr"] for r in res["ripple_rows"]]
    assert max(nv_snrs) - min(nv_snrs) < 0.05, "NVFP4-E4M3 should be phase-invariant"

    # 5. Single-level E4M3 overflow cliff (> 2688)
    ov = res["single_scale_overflow"]
    assert ov["dual_snr"] - ov["single_snr"] >= 6.0
    assert ov["dual_l2"] < 0.5 * ov["single_l2"]

    return {
        "by_mode": by_mode,
        "r105": r105,
        "overflow": ov,
    }


def main() -> int:
    t0 = time.perf_counter()
    lab_dir = Path(__file__).resolve().parent

    n_theorems = verify_lean_proofs(lab_dir)
    metrics = verify_numerics()
    dt = time.perf_counter() - t0

    o12 = metrics["by_mode"]["outlier_12sigma_cross"]
    o20 = metrics["by_mode"]["outlier_20sigma_cross"]
    t3 = metrics["by_mode"]["student_t3"]
    r105 = metrics["r105"]
    ov = metrics["overflow"]

    print(f"[PASS] Lean 4 proofs verified: {n_theorems} Init-only theorems (0 warnings, 0 sorry, 0 axioms)")
    print(
        f"[PASS] Student-t3 GEMM: NVFP4-DualHadamard={t3['nvfp4_dual_snr']:.2f} dB "
        f"(vs MXFP4={t3['mxfp4_snr']:.2f} dB, Naive={t3['naive_fp4_snr']:.2f} dB, flatten={t3['inf_flatten_x']:.2f}x)"
    )
    print(
        f"[PASS] ±12σ Cross-Outlier GEMM: NVFP4-DualHadamard={o12['nvfp4_dual_snr']:.2f} dB "
        f"(+{o12['nvfp4_dual_snr']-o12['nvfp4_unrot_snr']:.2f} dB vs Unrot, "
        f"+{o12['nvfp4_dual_snr']-o12['mxfp4_snr']:.2f} dB vs MXFP4)"
    )
    print(
        f"[PASS] ±20σ Cross-Outlier GEMM: NVFP4-DualHadamard={o20['nvfp4_dual_snr']:.2f} dB "
        f"(+{o20['nvfp4_dual_snr']-o20['nvfp4_unrot_snr']:.2f} dB vs Unrot, "
        f"+{o20['nvfp4_dual_snr']-o20['mxfp4_snr']:.2f} dB vs MXFP4)"
    )
    print(
        f"[PASS] Scale-Phase Ripple (1.05x): NVFP4-E4M3={r105['nvfp4_snr']:.2f} dB "
        f"vs MXFP4-E8M0={r105['mxfp4_snr']:.2f} dB (+{r105['nv_advantage_db']:.2f} dB)"
    )
    print(
        f"[PASS] E4M3 Overflow Cliff (X_std=2000): Dual-Scale={ov['dual_snr']:.2f} dB "
        f"vs Single-Scale={ov['single_snr']:.2f} dB (+{ov['dual_snr']-ov['single_snr']:.2f} dB)"
    )
    print(f"[PASS] All NVFP4-DualHadamard checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
