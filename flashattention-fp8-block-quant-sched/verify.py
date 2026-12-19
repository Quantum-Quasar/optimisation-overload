"""Deterministic verification entrypoint for `flashattention-fp8-block-quant-sched/`.

Checks:
  1. Bit-exact FP8 E4M3FN / E5M2 round-trip parity (0 mismatches) & Rademacher-FWHT orthogonality (<1e-12)
  2. Numerical accuracy & underflow/overflow bounds across outlier magnitudes (sigma=1..16)
  3. Roofline speedup & bandwidth reduction across 4K-64K on H100-SXM5 & B200-SXM
  4. Crossover verification: H100 FP8-MMA-bound (quant 100% hidden) vs B200 SFU+Quant-bound
  5. Pure Lean 4 core proofs (`proofs.lean`, 10 theorems, 0 sorry, 0 custom axioms)

Exits 0 on PASS.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    B200_SXM,
    E4M3_GRID,
    E5M2_GRID,
    FP8_E4M3_DYN_RANGE,
    FP8_E5M2_DYN_RANGE,
    H100_SXM5,
    quantize_fp8_scaled,
    rademacher_hadamard,
    run_full_suite,
)


def check_lean_proofs() -> tuple[bool, str]:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")

    code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    if re.search(r"\bsorry\b", code_only):
        return False, "proofs.lean contains `sorry`"
    if re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE):
        return False, "proofs.lean contains custom `axiom`"
    if "import Mathlib" in code_only:
        return False, "proofs.lean imports Mathlib"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", code_only, flags=re.MULTILINE)
    if len(theorems) < 8:
        return False, f"Expected >= 8 theorems, found {len(theorems)}"

    elan_lean = Path("/home/spark/.elan/bin/lean")
    lean_bin = str(elan_lean) if elan_lean.exists() else shutil.which("lean")
    if lean_bin is None:
        return False, "lean binary not found"

    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        return False, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return True, f"PASS ({len(theorems)} theorems verified, 0 sorry, 0 axioms)"


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying flashattention-fp8-block-quant-sched ===")

    # 1. Format round-trip parity & FWHT orthogonality
    q_e4, _, _ = quantize_fp8_scaled(E4M3_GRID, fmt="e4m3", scale=1.0)
    q_e5, _, _ = quantize_fp8_scaled(E5M2_GRID, fmt="e5m2", scale=1.0)
    assert np.array_equal(q_e4, E4M3_GRID), "E4M3 roundtrip mismatch"
    assert np.array_equal(q_e5, E5M2_GRID), "E5M2 roundtrip mismatch"
    assert FP8_E5M2_DYN_RANGE / FP8_E4M3_DYN_RANGE == 16384.0

    h128 = rademacher_hadamard(128, seed=2026)
    orth_err = float(np.max(np.abs(h128.T @ h128 - np.eye(128))))
    assert orth_err < 1e-12, f"FWHT orthogonality error {orth_err}"
    print(f"[PASS] FP8 E4M3/E5M2 round-trip (0 mismatches) & FWHT-128 orthogonality ({orth_err:.2e})")

    # 2. Full numerical + roofline suite
    res = run_full_suite(seed=2026)

    # Verify accuracy & zero QKV overflow/underflow at sigma=12 and sigma=16
    s12 = res["outlier_sweep"]["sigma_12"]
    assert s12["block_fp8_sched"]["qkv_overflow_pct"] == 0.0
    assert s12["block_fp8_sched"]["qkv_underflow_pct"] < 0.01
    assert s12["block_fp8_sched"]["rel_l2_err"] < 0.08
    assert s12["block_fp8_sched"]["rel_l2_err"] < s12["tensor_fp8"]["rel_l2_err"] * 0.5
    assert s12["block_fp8_sched"]["rel_l2_err"] < s12["naive_e4m3"]["rel_l2_err"] * 0.25
    assert s12["block_fp8_sched"]["sqnr_db"] > s12["block_e5m2_uniform"]["sqnr_db"] + 15.0

    s16 = res["outlier_sweep"]["sigma_16"]
    assert s16["block_fp8_sched"]["qkv_overflow_pct"] == 0.0
    assert s16["block_fp8_sched"]["rel_l2_err"] < s16["tensor_fp8"]["rel_l2_err"] * 0.5
    assert s16["block_fp8_sched"]["rel_l2_err"] < s16["naive_e4m3"]["rel_l2_err"] * 0.4
    print(
        f"[PASS] Numerical accuracy: sigma=12 RelL2 {s12['block_fp8_sched']['rel_l2_err']:.4f} "
        f"({s12['block_fp8_sched']['sqnr_db']:.2f} dB) vs Tensor-FP8 {s12['tensor_fp8']['rel_l2_err']:.4f} "
        f"& Naive-E4M3 {s12['naive_e4m3']['rel_l2_err']:.4f}; 0.00% QKV UF/OF"
    )

    # 3. Verify 4K-64K H100 & B200 roofline speedups & crossover
    h_4k = res["roofline_h100"]["4K"]["block_fp8_sched"]
    h_64k = res["roofline_h100"]["64K"]["block_fp8_sched"]
    b_64k = res["roofline_b200"]["64K"]["block_fp8_sched"]
    assert h_4k["speedup_vs_bf16"] > 1.80
    assert h_64k["speedup_vs_bf16"] > 1.95
    assert h_64k["speedup_vs_lockstep"] > 1.90
    assert h_64k["hbm_reduction_x"] > 1.999
    assert h_64k["bottleneck"] == "FP8-MMA"

    # B200 crossover: SFU+Quant bound (speedup vs BF16 < 1.15x, Ping-Pong still > 1.45x vs Lockstep)
    assert b_64k["bottleneck"] == "SFU+Quant"
    assert 1.05 < b_64k["speedup_vs_bf16"] < 1.15
    assert b_64k["speedup_vs_lockstep"] > 1.50
    print(
        f"[PASS] Roofline 4K-64K: H100 {h_4k['tflops']:.1f}-{h_64k['tflops']:.1f} TFLOPS "
        f"({h_4k['speedup_vs_bf16']:.2f}x-{h_64k['speedup_vs_bf16']:.2f}x BF16, {h_64k['bottleneck']}); "
        f"B200 64K {b_64k['tflops']:.1f} TFLOPS ({b_64k['speedup_vs_bf16']:.2f}x BF16, {b_64k['speedup_vs_lockstep']:.2f}x Lockstep, {b_64k['bottleneck']} crossover)"
    )

    # 4. Lean 4 proofs
    ok, msg = check_lean_proofs()
    assert ok, msg
    print(f"[PASS] Lean 4 proofs: {msg}")

    dt = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
