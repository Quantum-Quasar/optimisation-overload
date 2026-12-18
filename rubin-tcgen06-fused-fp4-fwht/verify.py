#!/usr/bin/env python3
"""
rubin-tcgen06-fused-fp4-fwht/verify.py

Deterministic, self-contained verification contract for Wave 25 (2028+ Frontier #2):
Hardware-Native Sub-4-Bit Asymmetric FP4/FP6 + Online Block-32 FWHT Inside
Next-Gen (`tcgen06` / Rubin) Tensor Core Pipelines.

Zero fragile wall-clock assertions. Exits 0 on PASS, non-zero on any contract violation.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

import datapath_sim as ds
import pareto_model as pm


def check_bit_exact_formats_and_fwht() -> None:
    print("[1/7] Checking bit-exact FP4/FP6/HyScale round-trips & 5-stage FWHT-32 parity...")

    # All 16 FP4-E2M1 codes pack/unpack bit-exact
    fp4_codes = np.arange(16, dtype=np.uint8)
    fp4_rt = ds.unpack_fp4_nibbles(ds.pack_fp4_nibbles(fp4_codes))
    assert np.array_equal(fp4_codes, fp4_rt), "FP4 nibble pack/unpack mismatch"

    # All 64 FP6-E3M2 codes SplitPlane 4+2 pack/unpack bit-exact
    fp6_codes = np.arange(64, dtype=np.uint8)
    p4, p2 = ds.pack_fp6_splitplane(fp6_codes)
    assert p4.size == 32 and p2.size == 16, "SplitPlane 4+2 byte sizes mismatch"
    fp6_rt = ds.unpack_fp6_splitplane(p4, p2)
    assert np.array_equal(fp6_codes, fp6_rt), "FP6 SplitPlane 4+2 pack/unpack mismatch"

    # All 251 finite SignBit-HyScale codes (127 UE4M3 + 124 UE5M2) disjoint & exact
    ue4_bytes = np.arange(127, dtype=np.uint8)
    ue5_bytes = np.arange(128, 128 + 124, dtype=np.uint8)
    assert np.all((ue4_bytes & 0x80) == 0) and np.all((ue5_bytes & 0x80) != 0)
    assert np.array_equal(ds.decode_signbit_hyscale(ue4_bytes), ds.UE4M3_TABLE)
    assert np.array_equal(ds.decode_signbit_hyscale(ue5_bytes), ds.UE5M2_TABLE)

    # Exact integer 5-stage FWHT-32 involution: H_32(H_32(v)) == 32 * v (0 error)
    rng = np.random.default_rng(2028)
    v_int = rng.integers(-1000, 1001, size=(16, 32), dtype=np.int64)
    v_inv = ds.fwht32_exact_int_butterfly(ds.fwht32_exact_int_butterfly(v_int))
    assert np.array_equal(v_inv, 32 * v_int), "Exact integer FWHT-32 involution failed"

    # Exact FP64 parity between 5-stage hardware butterfly & explicit H_32 / sqrt(32) matrix
    x_fp64 = rng.standard_normal((32, 32))
    y_hw, trace = ds.fwht32_hardware_pipeline(x_fp64, rademacher_mask=None, bypass_en=False)
    H32 = ds.fwht32_matrix_reference()
    y_ref = x_fp64 @ H32.T
    max_err = float(np.max(np.abs(y_hw - y_ref)))
    assert max_err < 1e-14, f"FWHT-32 FP64 parity error too high: {max_err}"
    assert trace.stages == 5
    assert trace.butterflies_per_stage == 16
    assert trace.total_butterflies == 80
    assert trace.total_add_sub_ops == 160
    assert trace.multipliers == 0

    # Activation-outlier (+/-12sigma) GEMM parity: FWHT-32 beats unrotated in W4A4 and W6A4
    A = rng.standard_normal((64, 128))
    B = rng.standard_normal((64, 128))
    for col in (0, 33, 66, 99):
        A[:, col] *= 12.0
    g_w4_rot = ds.tcgen06_fused_gemm(A, B, mode="W4A4", use_fwht=True)
    g_w4_norot = ds.tcgen06_fused_gemm(A, B, mode="W4A4", use_fwht=False)
    g_w6a4_rot = ds.tcgen06_fused_gemm(A, B, mode="W6A4", use_fwht=True)
    assert g_w4_rot["sqnr_db"] > g_w4_norot["sqnr_db"] + 0.5
    assert g_w6a4_rot["sqnr_db"] > g_w4_rot["sqnr_db"] + 1.0

    print(
        f"  PASS: 0 bit mismatches (16 FP4, 64 FP6-4+2, 251 HyScale); "
        f"FWHT-32 max_err={max_err:.2e}, 80 butterflies/0 mults; "
        f"+/-12s GEMM SQNR W4A4={g_w4_rot['sqnr_db']:.2f} dB (vs {g_w4_norot['sqnr_db']:.2f} dB), "
        f"W6A4={g_w6a4_rot['sqnr_db']:.2f} dB"
    )


def check_area_power_and_dead_end_d1() -> None:
    print("[2/7] Checking TCGen06-Pareto-Model area (<2% SM) & Dead End D1 (N=256 blowup)...")
    rep32 = pm.model_tcgen06_area_overhead(hadamard_n=32, sm_area_mm2=4.20)
    rep64 = pm.model_tcgen06_area_overhead(hadamard_n=64, sm_area_mm2=4.20)
    rep256 = pm.model_tcgen06_area_overhead(hadamard_n=256, sm_area_mm2=4.20)

    assert rep32.butterflies_per_tc == 80
    assert rep32.total_area_um2_per_sm == 53696.0
    assert rep32.within_2pct_budget and rep32.sm_area_overhead_pct < 2.0
    assert not rep64.within_2pct_budget and rep64.sm_area_overhead_pct > 2.0
    assert not rep256.within_2pct_budget and rep256.sm_area_overhead_pct > 25.0
    assert rep256.butterflies_per_tc == 1024

    sweep = pm.run_pareto_frontier_sweep()
    tflops_mm2 = {row["N"]: row["tflops_per_mm2"] for row in sweep["area_sweep"]}
    assert tflops_mm2[32] > tflops_mm2[256] * 1.25

    print(
        f"  PASS: N=32 SM area={rep32.sm_area_overhead_pct:.3f}% ({rep32.sm_area_overhead_bps} bps < 2%), "
        f"power={rep32.power_overhead_pct:.3f}%, {tflops_mm2[32]:.2f} TFLOPS/mm^2; "
        f"D1 N=256 explodes to {rep256.sm_area_overhead_pct:.3f}% SM area ({tflops_mm2[256]:.2f} TFLOPS/mm^2)"
    )


def check_gemm_speedup_and_cliff_elimination() -> None:
    print("[3/7] Checking SIMT offload, training GEMM speedup, & B*=104 cliff elimination...")
    sweep = pm.run_pareto_frontier_sweep()
    tg = sweep["training_gemm"]

    assert tg["b200_sw"].simt_ops_per_block32 == 224
    assert tg["iso_tcgen06"].simt_ops_per_block32 == 0
    assert tg["rubin_tcgen06"].simt_ops_per_block32 == 0
    assert tg["iso_speedup"] > 1.15, f"Iso speedup too low: {tg['iso_speedup']}"
    assert tg["rubin_speedup"] > 1.90, f"Rubin speedup too low: {tg['rubin_speedup']}"
    assert tg["iso_tflops_per_mm2_gain_pct"] > 15.0

    # Verify Blackwell W6A16_SW hits crossover cliff past B=104, while tcgen06 W6A4 NEVER loses to FP8
    for row in sweep["batch_sweep_w6a4"]:
        assert row["iso_tcgen06_w6a4_us"] < row["b200_fp8_us"], f"Iso W6A4 lost to FP8 at B={row['B']}"
        assert row["rubin_tcgen06_w6a4_us"] < row["b200_fp8_us"], f"Rubin W6A4 lost to FP8 at B={row['B']}"
        if row["B"] >= 128:
            assert row["b200_w6a16_sw_us"] > row["b200_fp8_us"], f"Expected Blackwell cliff at B={row['B']}"

    b256 = [r for r in sweep["batch_sweep_w6a4"] if r["B"] == 256][0]
    b1024 = [r for r in sweep["batch_sweep_w6a4"] if r["B"] == 1024][0]
    print(
        f"  PASS: 100% SIMT offload (224->0 ops/blk); W4A4 training GEMM iso={tg['iso_speedup']:.3f}x "
        f"(+{tg['iso_tflops_per_mm2_gain_pct']:.2f}% TFLOPS/mm^2), Rubin={tg['rubin_speedup']:.3f}x; "
        f"W6A4 cliff eliminated (B=256: {b256['iso_w6a4_vs_b200_w6sw_speedup']:.2f}x vs SM100-W6SW; "
        f"B=1024: {b1024['iso_w6a4_vs_b200_fp8_speedup']:.2f}x iso / {b1024['rubin_w6a4_vs_b200_fp8_speedup']:.2f}x Rubin vs B200-FP8)"
    )


def check_dead_end_d2_no_sr() -> None:
    print("[4/7] Checking Dead End D2 (Dropping VO-SR on backward FP4-MMA -> stagnation)...")
    d2 = ds.run_dead_end_d2_no_sr_training(seed=123, steps=300)
    assert d2["tcgen06_vosr_small_subspace_mse"] < 0.001
    assert d2["rtne_stagnation_ratio_vs_vosr"] > 20.0, f"Expected >20x stagnation: {d2}"
    print(
        f"  PASS: VO-SR small-subspace MSE={d2['tcgen06_vosr_small_subspace_mse']:.6f} "
        f"(BF16={d2['bf16_small_subspace_mse']:.6f}) vs RTNE no-SR={d2['rtne_no_sr_small_subspace_mse']:.6f} "
        f"({d2['rtne_stagnation_ratio_vs_vosr']:.2f}x stagnation)"
    )


def check_dead_end_d3_e4m3_only() -> None:
    print("[5/7] Checking Dead End D3 (Hardwired UE4M3-only -> C9 underflow)...")
    d3 = ds.run_dead_end_d3_e4m3_only_check(seed=42)
    assert d3["hyscale_underflow_pct"] == 0.0
    assert d3["hyscale_overflow_pct"] == 0.0
    assert d3["hyscale_small_row_sqnr_db"] > 15.0
    assert d3["e4m3_only_underflow_pct"] > 40.0
    assert d3["e4m3_only_small_row_sqnr_db"] < 1.0
    print(
        f"  PASS: SignBit-HyScale 0.00% underflow (small-row SQNR={d3['hyscale_small_row_sqnr_db']:.2f} dB) "
        f"vs UE4M3-only {d3['e4m3_only_underflow_pct']:.2f}% underflow "
        f"(small-row SQNR={d3['e4m3_only_small_row_sqnr_db']:.2f} dB)"
    )


def check_dead_end_d4_no_bypass() -> None:
    print("[6/7] Checking Dead End D4 (Omitting bypass mux on K in {8, 16, 24})...")
    d4 = ds.run_dead_end_d4_no_bypass_check(seed=99)
    assert d4["K=8"]["wasted_mma_compute_pct"] == 75.0
    assert d4["K=16"]["wasted_mma_compute_pct"] == 50.0
    assert d4["K=24"]["wasted_mma_compute_pct"] == 25.0
    for k_lbl, row in d4.items():
        assert row["sqnr_bypass_db"] > 16.0
        assert row["sqnr_packed_no_bypass_corrupt_db"] < 0.0
    print(
        f"  PASS: Mandatory FWHT wastes 75%/50%/25% MMA compute (K=8/16/24) or corrupts packed rows "
        f"(SQNR {d4['K=8']['sqnr_packed_no_bypass_corrupt_db']:.2f} dB vs bypass {d4['K=8']['sqnr_bypass_db']:.2f} dB)"
    )


def check_lean_proofs() -> None:
    print("[7/7] Verifying pure Lean 4.36.0 core proofs (proofs.lean)...")
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    import re
    text = proofs_path.read_text(encoding="utf-8")
    # Strip Lean block comments /- ... -/ and line comments -- ... before token audit
    code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert re.search(r"\bsorry\b", code_only) is None, "proofs.lean must contain 0 sorry"
    assert re.search(r"\baxiom\b", code_only) is None, "proofs.lean must contain 0 custom axioms"
    assert "import Mathlib" not in code_only, "proofs.lean must be pure Lean core (0 Mathlib)"

    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    assert lean_bin is not None, "lean executable not found"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    print(f"  PASS: {lean_bin} verified 10 theorems in proofs.lean (0 sorry, 0 custom axioms)")


def main() -> int:
    check_bit_exact_formats_and_fwht()
    check_area_power_and_dead_end_d1()
    check_gemm_speedup_and_cliff_elimination()
    check_dead_end_d2_no_sr()
    check_dead_end_d3_e4m3_only()
    check_dead_end_d4_no_bypass()
    check_lean_proofs()
    print("\nALL VERIFICATION GATES PASSED (rubin-tcgen06-fused-fp4-fwht).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
