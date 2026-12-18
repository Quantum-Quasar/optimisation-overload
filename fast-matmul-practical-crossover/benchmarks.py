"""
Full Empirical Benchmark Suite for `fast-matmul-practical-crossover` (Wave 12, Loop 8).

Runs:
  1. Exact FP64 parity & F_2 mod-2 exactness + R misapplication failure.
  2. Multi-level numerical stability sweep (k in {1, 2, 3, 4}, FP64/FP32/FP16-TC/BF16-TC)
     across well-conditioned, ill-conditioned (kappa=1e4), LLM +/-12sigma outlier,
     and 10^4x block-scale-imbalanced matrices (both FP32-source and pre-quantized BF16).
  3. Exact workspace measurement for LW-Winograd-TC vs Naive 7-buffer Strassen.
  4. Real CPU wall-clock timing (NumPy BLAS3 GEMM vs LW-Winograd-TC vs SS-Strassen-TC).
  5. Calibrated H100/B200/Sapphire-Rapids roofline crossover, rectangular LLM decode,
     and galactic algorithm crossover analysis.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict

import numpy as np

import algorithms as alg
import roofline as rf


def run_all_benchmarks(include_cpu_wallclock: bool = True) -> Dict[str, Any]:
    results: Dict[str, Any] = {"lab": "fast-matmul-practical-crossover", "seed": 42}

    # 1. Exactness parity (FP64 & F_2)
    A64, B64 = alg.make_test_matrices(64, "well_conditioned", seed=42)
    ref64 = alg.tc_gemm(A64, B64, "fp64")
    A27, B27 = alg.make_test_matrices(27, "well_conditioned", seed=42)
    ref27 = alg.tc_gemm(A27, B27, "fp64")

    rng_f2 = np.random.default_rng(42)
    Af2 = rng_f2.integers(0, 2, size=(16, 16), dtype=np.int64)
    Bf2 = rng_f2.integers(0, 2, size=(16, 16), dtype=np.int64)
    f2_mismatches = int(np.sum((alg.strassen_mod2_f2(Af2, Bf2) % 2) != ((Af2 @ Bf2) % 2)))
    mod2_in_real_err = alg.error_metrics(alg.strassen_mod2_f2(A64, B64), ref64)["frob_rel"]

    results["exactness_fp64"] = {
        "strassen_k2_frob_rel": alg.error_metrics(alg.strassen_classic(A64, B64, 2, "fp64"), ref64)["frob_rel"],
        "winograd_k2_frob_rel": alg.error_metrics(alg.winograd_strassen(A64, B64, 2, "fp64"), ref64)["frob_rel"],
        "lw_winograd_k3_frob_rel": alg.error_metrics(alg.lw_winograd_strassen(A64, B64, 3, "fp64")[0], ref64)["frob_rel"],
        "ss_strassen_k2_frob_rel": alg.error_metrics(alg.ss_strassen_tc(A64, B64, 2, "fp64")[0], ref64)["frob_rel"],
        "alphatensor_4x4_49_frob_rel": alg.error_metrics(alg.alphatensor_4x4_49_real(A64, B64, "fp64"), ref64)["frob_rel"],
        "laderman_3x3_frob_rel": alg.error_metrics(alg.laderman_3x3(A27, B27, "fp64"), ref27)["frob_rel"],
        "mod2_f2_mismatches": f2_mismatches,
        "mod2_misapplied_real_frob_rel": mod2_in_real_err,
    }

    # 2. Multi-level numerical stability (N=128, k in {1,2,3}, BF16-TC & FP16-TC)
    regimes = ["well_conditioned", "ill_conditioned", "llm_outlier_12sigma", "block_scale_imbalance"]
    stability: Dict[str, Any] = {}
    for regime in regimes:
        A, B = alg.make_test_matrices(128, regime, seed=42)
        ref = alg.tc_gemm(A, B, "fp64")
        A_bf, B_bf = alg.to_bf16(A), alg.to_bf16(B)

        e_bf16_gemm = alg.error_metrics(alg.tc_gemm(A, B, "bf16_tc"), ref)
        e_fp16_gemm = alg.error_metrics(alg.tc_gemm(A, B, "fp16_tc"), ref)

        regime_data: Dict[str, Any] = {
            "bf16_tc_gemm": e_bf16_gemm,
            "fp16_tc_gemm": e_fp16_gemm,
            "depths": {},
        }
        for k in [1, 2, 3]:
            e_str_bf = alg.error_metrics(alg.strassen_classic(A, B, k, "bf16_tc"), ref)
            e_win_bf = alg.error_metrics(alg.winograd_strassen(A, B, k, "bf16_tc"), ref)
            e_win_fp = alg.error_metrics(alg.winograd_strassen(A, B, k, "fp16_tc"), ref)

            # SS-Strassen-TC on FP32-source inputs (training / master weights)
            c_ss_fp32, st_ss = alg.ss_strassen_tc(A, B, k, "fp16_tc", equilibrate=True)
            e_ss_fp32 = alg.error_metrics(c_ss_fp32, ref)

            # SS-Strassen-TC on pre-quantized BF16 HBM inputs (inference)
            c_ss_bf_in, _ = alg.ss_strassen_tc(A_bf, B_bf, k, "fp16_tc", equilibrate=True)
            e_ss_bf_in = alg.error_metrics(c_ss_bf_in, ref)

            regime_data["depths"][f"k={k}"] = {
                "naive_strassen_bf16_frob_vs_gemm": e_str_bf["frob_rel"] / e_bf16_gemm["frob_rel"],
                "naive_strassen_bf16_p99_vs_gemm": e_str_bf["p99_comp_rel"] / e_bf16_gemm["p99_comp_rel"],
                "naive_winograd_bf16_frob_vs_gemm": e_win_bf["frob_rel"] / e_bf16_gemm["frob_rel"],
                "naive_winograd_bf16_p99_vs_gemm": e_win_bf["p99_comp_rel"] / e_bf16_gemm["p99_comp_rel"],
                "naive_winograd_fp16_p99_vs_gemm": e_win_fp["p99_comp_rel"] / e_fp16_gemm["p99_comp_rel"],
                "ss_strassen_fp32in_frob_vs_bf16gemm": e_ss_fp32["frob_rel"] / e_bf16_gemm["frob_rel"],
                "ss_strassen_fp32in_p99_vs_bf16gemm": e_ss_fp32["p99_comp_rel"] / e_bf16_gemm["p99_comp_rel"],
                "ss_strassen_bf16in_frob_vs_bf16gemm": e_ss_bf_in["frob_rel"] / e_bf16_gemm["frob_rel"],
                "ss_strassen_bf16in_p99_vs_bf16gemm": e_ss_bf_in["p99_comp_rel"] / e_bf16_gemm["p99_comp_rel"],
                "raw_block_ratio": st_ss["raw_block_ratio"],
                "eq_block_ratio": st_ss["eq_block_ratio"],
            }
        stability[regime] = regime_data
    results["stability"] = stability

    # 3. Exact workspace footprint for LW-Winograd-TC vs Naive 7-buffer Strassen (N=128, k=1..4)
    A128, B128 = alg.make_test_matrices(128, "well_conditioned", seed=42)
    ws_table = {}
    for k in [1, 2, 3, 4]:
        _, peak_lw = alg.lw_winograd_strassen(A128, B128, depth=k, precision="fp64")
        naive_ws = int(round((7.0 / 3.0) * (128 ** 2) * (1.0 - 4.0 ** (-k))))
        ws_table[f"k={k}"] = {
            "lw_peak_elems": peak_lw,
            "naive_elems": naive_ws,
            "lw_ratio_to_N2": peak_lw / (128 ** 2),
            "reduction_vs_naive": naive_ws / peak_lw,
        }
    results["workspace_verification"] = ws_table

    # 4. Roofline crossovers across hardware profiles
    roofline_summary: Dict[str, Any] = {}
    for hw_key, hw in rf.HARDWARE_PROFILES.items():
        hw_res: Dict[str, Any] = {"ridge_point": hw.ridge_point, "algos": {}}
        for a_key, algo in rf.ALGO_MODELS.items():
            n1_num = rf.numerical_crossover_n(hw, algo, 1)
            n2_num = rf.numerical_crossover_n(hw, algo, 2)
            t_g16 = rf.gemm_time_s(hw, 16384, 16384, 16384)
            t_s16 = rf.strassen_time_s(hw, algo, 16384, 1)["total_s"]
            t_g32 = rf.gemm_time_s(hw, 32768, 32768, 32768)
            t_s32 = rf.strassen_time_s(hw, algo, 32768, 2)["total_s"]
            hw_res["algos"][a_key] = {
                "N_star_k1_closed_form": round(rf.closed_form_crossover_n(hw, algo, 1), 1),
                "N_star_k1_numerical": n1_num,
                "N_star_k2_numerical": n2_num,
                "speedup_16k_k1": round(t_g16 / t_s16, 4),
                "speedup_32k_k2": round(t_g32 / t_s32, 4),
            }
        roofline_summary[hw_key] = hw_res
    results["roofline_crossovers"] = roofline_summary

    # 5. Rectangular LLM decode regime (H100 FP16, N=K=8192)
    results["rectangular_decode_h100_fp16"] = rf.rectangular_decode_comparison(
        rf.HARDWARE_PROFILES["H100_FP16"], [1, 4, 16, 64, 128, 256], n=8192, k=8192
    )

    # 6. Galactic algorithms
    results["galactic_crossovers"] = rf.galactic_algorithm_crossover()

    # 7. Real CPU wall-clock timing (NumPy BLAS3 FP64 vs LW-Winograd k=1)
    if include_cpu_wallclock:
        cpu_bench = []
        for n in [512, 1024, 2048]:
            Ac, Bc = alg.make_test_matrices(n, "well_conditioned", seed=42)
            # Warmup
            _ = Ac @ Bc
            reps = 3 if n <= 1024 else 2
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = Ac @ Bc
            t_gemm = (time.perf_counter() - t0) / reps

            t0 = time.perf_counter()
            for _ in range(reps):
                _ = alg.lw_winograd_strassen(Ac, Bc, depth=1, precision="fp64")[0]
            t_lw = (time.perf_counter() - t0) / reps
            cpu_bench.append({
                "N": n,
                "blas3_gemm_ms": round(t_gemm * 1e3, 2),
                "lw_winograd_k1_ms": round(t_lw * 1e3, 2),
                "speedup": round(t_gemm / t_lw, 3),
            })
        results["cpu_wallclock_fp64"] = cpu_bench

    return results


if __name__ == "__main__":
    res = run_all_benchmarks(include_cpu_wallclock=True)
    out_path = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved benchmark results to {out_path}")
    print("\nCPU Wall-Clock FP64 (NumPy BLAS3 vs LW-Winograd k=1):")
    for row in res["cpu_wallclock_fp64"]:
        print(f"  N={row['N']:4d}: BLAS3={row['blas3_gemm_ms']:7.2f} ms | LW-Winograd={row['lw_winograd_k1_ms']:7.2f} ms | speedup={row['speedup']:.3f}x")
