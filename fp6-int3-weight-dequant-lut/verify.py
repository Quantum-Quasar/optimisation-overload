#!/usr/bin/env python3
"""
Self-contained deterministic verification script for fp6-int3-weight-dequant-lut.
Exits 0 on PASS, non-zero on FAIL. Zero fragile wall-clock assertions.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from roofline_selector import (  # noqa: E402
    B200_SXM,
    H100_SXM5,
    PROFILES,
    compute_exact_batch_crossover,
    evaluate_roofline,
    generate_test_tensors,
    run_transformer_perplexity_benchmark,
    select_optimal_format,
)
from splitplane_dequant import (  # noqa: E402
    FP6_E3M2_TABLE,
    compute_sqnr_db,
    fwht_block,
    naive_contiguous_pack_and_analyze,
    naive_contiguous_unpack,
    quantize_dequantize_group,
    quantize_to_codebook_rtne,
    simulate_smem_lut_bank_conflicts,
    splitplane_pack,
    splitplane_unpack,
    warprecon_fp6_to_bf16_as_fp32,
    warprecon_fp6_to_fp16,
    warprecon_int3_to_fp16,
    warprecon_int5_to_fp16,
)


def main() -> int:
    print("=== Wave 19 Lab Verification: fp6-int3-weight-dequant-lut ===")

    # 1. Exhaustive bit-exact pack/unpack & WarpRecon parity across all 64 FP6, 8 INT3, 32 INT5
    fp6_codes = np.tile(np.arange(64, dtype=np.uint8), 2)
    p6 = splitplane_pack(fp6_codes, 6)
    assert p6.is_128bit_aligned, "FP6 SplitPlane (4+2) must be 128-bit aligned"
    assert np.array_equal(splitplane_unpack(p6), fp6_codes), "FP6 pack/unpack mismatch"
    fp16_err = float(np.max(np.abs(warprecon_fp6_to_fp16(p6, 1.0).astype(np.float64) - FP6_E3M2_TABLE[fp6_codes])))
    bf16_err = float(np.max(np.abs(warprecon_fp6_to_bf16_as_fp32(p6, 1.0).astype(np.float64) - FP6_E3M2_TABLE[fp6_codes])))
    assert fp16_err == 0.0 and bf16_err == 0.0, f"WarpRecon FP6 mismatch: fp16={fp16_err}, bf16={bf16_err}"

    int3_codes = np.tile(np.arange(8, dtype=np.uint8), 16)
    p3 = splitplane_pack(int3_codes, 3)
    assert p3.is_128bit_aligned, "INT3 SplitPlane (2+1) must be 128-bit aligned"
    assert np.array_equal(splitplane_unpack(p3), int3_codes), "INT3 pack/unpack mismatch"
    i3_err = float(np.max(np.abs(warprecon_int3_to_fp16(p3, 1.0).astype(np.float64) - (int3_codes.astype(np.float64) - 4.0))))
    assert i3_err == 0.0, f"WarpRecon INT3 mismatch: {i3_err}"

    int5_codes = np.tile(np.arange(32, dtype=np.uint8), 4)
    p5 = splitplane_pack(int5_codes, 5)
    assert p5.is_128bit_aligned, "INT5 SplitPlane (4+1) must be 128-bit aligned"
    assert np.array_equal(splitplane_unpack(p5), int5_codes), "INT5 pack/unpack mismatch"
    i5_err = float(np.max(np.abs(warprecon_int5_to_fp16(p5, 1.0).astype(np.float64) - (int5_codes.astype(np.float64) - 16.0))))
    assert i5_err == 0.0, f"WarpRecon INT5 mismatch: {i5_err}"
    print("[PASS] 1. Bit-exact parity: 0 mismatches across 64 FP6-E3M2 (FP16 & BF16), 8 INT3, 32 INT5; 100% 128-bit aligned")

    # 2. FWHT orthogonality check
    rng = np.random.default_rng(2026)
    x_test = rng.standard_normal((16, 128))
    fwht_err = float(np.max(np.abs(fwht_block(fwht_block(x_test, 64), 64) - x_test)))
    assert fwht_err < 1e-13, f"FWHT orthogonality error too high: {fwht_err}"
    print(f"[PASS] 2. FWHT-64 self-inverse orthogonality max err = {fwht_err:.2e}")

    # 3. Dead End #1: Naive contiguous bit-stream straddles & ALU stalls
    c6 = np.arange(1024, dtype=np.uint8) % 64
    w6, rep6 = naive_contiguous_pack_and_analyze(c6, 6)
    assert np.array_equal(naive_contiguous_unpack(w6, 1024, 6), c6)
    assert abs(rep6.straddle_32bit_rate - 0.125) < 1e-9
    assert abs(rep6.straddle_128bit_rate - 0.03125) < 1e-9

    c3 = np.arange(1024, dtype=np.uint8) % 8
    w3, rep3 = naive_contiguous_pack_and_analyze(c3, 3)
    assert np.array_equal(naive_contiguous_unpack(w3, 1024, 3), c3)
    assert abs(rep3.straddle_32bit_rate - 0.0625) < 1e-9
    print(
        f"[PASS] 3. Dead End #1 (Naive Contiguous): FP6 32b straddle={rep6.straddle_32bit_rate*100:.2f}%, "
        f"INT3 32b straddle={rep3.straddle_32bit_rate*100:.2f}%"
    )

    # 4. Dead End #2: SMEM scalar LUT bank conflicts
    g = rng.standard_normal(32768)
    g_codes = quantize_to_codebook_rtne(g * (28.0 / np.max(np.abs(g))), FP6_E3M2_TABLE)
    smem_rep = simulate_smem_lut_bank_conflicts(g_codes)
    assert smem_rep.avg_transactions_per_warp >= 3.5, f"Expected >=3.5x bank conflicts, got {smem_rep.avg_transactions_per_warp}"
    print(
        f"[PASS] 4. Dead End #2 (SMEM Scalar LUT): avg={smem_rep.avg_transactions_per_warp:.2f}x, "
        f"p95={smem_rep.p95_transactions_per_warp:.1f}x, max={smem_rep.max_transactions_per_warp}x bank conflicts"
    )

    # 5. Roofline on H100-SXM5 & B200-SXM across B in [1, 64] + Batch Crossover B*
    b_star_h100 = compute_exact_batch_crossover(H100_SXM5, PROFILES["FP6_SplitPlane_WarpRecon"], PROFILES["FP8_Native_TC"])
    b_star_b200 = compute_exact_batch_crossover(B200_SXM, PROFILES["FP6_SplitPlane_WarpRecon"], PROFILES["FP8_Native_TC"])
    assert 90 <= b_star_h100 <= 125 and 90 <= b_star_b200 <= 125

    h100_b1_fp6 = evaluate_roofline(H100_SXM5, PROFILES["FP6_SplitPlane_WarpRecon"], 1)
    h100_b1_fp8 = evaluate_roofline(H100_SXM5, PROFILES["FP8_Native_TC"], 1)
    h100_b1_naive = evaluate_roofline(H100_SXM5, PROFILES["FP6_Naive_Contiguous"], 1)
    h100_b1_lut = evaluate_roofline(H100_SXM5, PROFILES["FP6_SMEM_Scalar_LUT"], 1)

    b200_b1_fp6 = evaluate_roofline(B200_SXM, PROFILES["FP6_SplitPlane_WarpRecon"], 1)
    b200_b1_fp8 = evaluate_roofline(B200_SXM, PROFILES["FP8_Native_TC"], 1)
    b200_b1_naive = evaluate_roofline(B200_SXM, PROFILES["FP6_Naive_Contiguous"], 1)
    b200_b1_lut = evaluate_roofline(B200_SXM, PROFILES["FP6_SMEM_Scalar_LUT"], 1)

    assert h100_b1_fp6.bottleneck == "HBM" and b200_b1_fp6.bottleneck == "HBM"
    assert h100_b1_naive.bottleneck == "ALU" and b200_b1_naive.bottleneck == "ALU"
    assert h100_b1_lut.bottleneck == "ALU" and b200_b1_lut.bottleneck == "ALU"
    assert b200_b1_naive.t_total_us / b200_b1_fp6.t_total_us > 2.0
    assert b200_b1_lut.t_total_us / b200_b1_fp6.t_total_us > 4.0

    # Verify crossover inversion past B* (at B=256)
    h100_b256_fp6 = evaluate_roofline(H100_SXM5, PROFILES["FP6_SplitPlane_WarpRecon"], 256)
    h100_b256_fp8 = evaluate_roofline(H100_SXM5, PROFILES["FP8_Native_TC"], 256)
    assert h100_b256_fp6.t_total_us / h100_b256_fp8.t_total_us > 2.0

    # RooflineRD-Selector switches from FP6 (B=16) to FP8 (B=128) at SQNR >= 25 dB
    sqnr_map = {
        "INT3_SplitPlane_WarpRecon": 12.32,
        "INT4_Marlin_Baseline": 10.13,
        "INT5_SplitPlane_WarpRecon": 15.91,
        "FP6_SplitPlane_WarpRecon": 29.06,
        "FP8_Native_TC": 35.08,
        "FP16_Baseline": 73.69,
    }
    pick_b16, _ = select_optimal_format(B200_SXM, 16, 25.0, sqnr_map)
    pick_b128, _ = select_optimal_format(B200_SXM, 128, 25.0, sqnr_map)
    assert pick_b16 == "FP6_SplitPlane_WarpRecon"
    assert pick_b128 == "FP8_Native_TC"
    print(
        f"[PASS] 5. Roofline & Crossover: H100 B*={b_star_h100} (FP6 {h100_b1_fp8.t_total_us/h100_b1_fp6.t_total_us:.2f}x vs FP8 @B=1), "
        f"B200 B*={b_star_b200} (Naive {b200_b1_naive.t_total_us/b200_b1_fp6.t_total_us:.2f}x slower, LUT {b200_b1_lut.t_total_us/b200_b1_fp6.t_total_us:.2f}x slower)"
    )

    # 6. Quantization SQNR & 4-Layer Transformer PPL benchmark (Dead End #4: Naive INT3)
    tensors = generate_test_tensors(2026)
    w_out = tensors["outlier_12sigma"]
    q_fp6, _ = quantize_dequantize_group(w_out, "fp6_e3m2", 128, False)
    q_int4, _ = quantize_dequantize_group(w_out, "int4", 128, False)
    q_i3_had, _ = quantize_dequantize_group(w_out, "int3", 128, True)
    q_i3_raw, _ = quantize_dequantize_group(w_out, "int3", 128, False)

    sqnr_fp6 = compute_sqnr_db(w_out, q_fp6)
    sqnr_int4 = compute_sqnr_db(w_out, q_int4)
    sqnr_i3_had = compute_sqnr_db(w_out, q_i3_had)
    sqnr_i3_raw = compute_sqnr_db(w_out, q_i3_raw)
    assert sqnr_fp6 - sqnr_int4 > 15.0, f"FP6 should beat INT4 by >15 dB on outliers, got {sqnr_fp6 - sqnr_int4}"
    assert sqnr_i3_had - sqnr_i3_raw > 5.0, f"Had-INT3 should beat naive INT3 by >5 dB, got {sqnr_i3_had - sqnr_i3_raw}"

    ppl_res = run_transformer_perplexity_benchmark(2026)
    assert ppl_res["FP6_E3M2_SplitPlane"]["ppl_ratio_vs_ref"] < 1.02
    assert ppl_res["INT3_Naive_NoHad"]["ppl_ratio_vs_ref"] > 2.0
    assert ppl_res["INT3_Had64_SplitPlane"]["ppl"] < ppl_res["INT4_G128"]["ppl"]
    print(
        f"[PASS] 6. Quantization & 4-Layer Transformer PPL: FP6={ppl_res['FP6_E3M2_SplitPlane']['ppl']:.2f} "
        f"({ppl_res['FP6_E3M2_SplitPlane']['ppl_ratio_vs_ref']:.3f}x ref), "
        f"Had-INT3={ppl_res['INT3_Had64_SplitPlane']['ppl']:.2f} < INT4={ppl_res['INT4_G128']['ppl']:.2f} "
        f"< Naive-INT3={ppl_res['INT3_Naive_NoHad']['ppl']:.2f}"
    )

    # 7. Lean 4.36.0 core proof verification (if /usr/bin/lean or lean on PATH)
    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    if lean_bin:
        proofs_path = os.path.join(THIS_DIR, "proofs.lean")
        proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
        # Verify zero sorry and zero custom axioms
        import re
        with open(proofs_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        code_only = re.sub(r"/-.*?-/", "", src, flags=re.S)
        code_only = re.sub(r"--.*", "", code_only)
        assert not re.search(r"\bsorry\b", code_only), "proofs.lean must contain 0 sorry"
        assert not re.search(r"^\s*axiom\b", code_only, flags=re.M), "proofs.lean must contain 0 custom axioms"
        print(f"[PASS] 7. Lean 4 proofs verified cleanly via {lean_bin} (0 sorry, 0 custom axioms)")
    else:
        print("[SKIP] 7. Lean binary not found on PATH")

    print("=== ALL CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
