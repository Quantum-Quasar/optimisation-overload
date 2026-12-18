"""Comprehensive benchmark suite for FP8, OCP MX (MXFP4/6/8), and Blackwell NVFP4.

Experiments:
  1. Format comparison matrix across Gaussian, Laplace, Student-t (nu=3), and +/-12sigma LLM outliers
  2. NVFP4 vs. MXFP4 exact decomposition (scale-format gain at equal B vs. block-size gain)
     + E8M0 log-scale phase sweep (measuring average & worst-case power-of-two bin-packing waste)
  3. Block-size sweep B in {8, 16, 32, 64, 128} and effective-bits Pareto frontier
  4. Outlier mitigation: Raw vs. Optimal MSE Clipping vs. Hadamard Pre-Rotation vs. Hadamard + Clipping
  5. Quantized GEMM relative Frobenius error across formats & outlier regimes
  6. Wide-dynamic-range backward gradient underflow/overflow collapse (E4M3 vs. E5M2 vs. MX/NVFP4)

Outputs results.json and prints summary tables.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from distributions import (
    make_gaussian,
    make_laplace,
    make_llm_channel_outlier,
    make_llm_weight,
    make_student_t,
    make_wide_dynamic_range_gradient,
)
from formats import FP4_E2M1, FP6_E2M3, FP6_E3M2, FP8_E4M3, FP8_E5M2
from quantizers import (
    find_optimal_clip_alpha,
    quantize_fp8_channel,
    quantize_fp8_tensor,
    quantize_fp8_tile,
    quantize_mx,
    quantize_nvfp4,
    quantize_with_hadamard,
    quantized_gemm_rel_error,
    sqnr_db,
)


def run_all_benchmarks(save_path: Path | None = None) -> dict:
    t0 = time.perf_counter()
    shape = (128, 1024)  # 131,072 elements; divisible by 128 on both axes (4096 B=32 blocks)

    tensors = {
        "gaussian": make_gaussian(shape, seed=42),
        "laplace": make_laplace(shape, seed=42),
        "student_t_df3": make_student_t(shape, df=3.0, seed=42),
        "llm_outlier_12s": make_llm_channel_outlier(shape, outlier_frac=0.02, outlier_sigma=12.0, seed=42),
    }
    W = make_llm_weight((128, 1024), seed=123)
    G_wide = make_wide_dynamic_range_gradient((128, 1024), seed=77)

    # ------------------------------------------------------------------
    # Exp 1: Format Comparison Matrix across 4 distributions
    # ------------------------------------------------------------------
    format_fns = {
        "fp8_e4m3_tensor": lambda x, clip_alpha=1.0: quantize_fp8_tensor(x, FP8_E4M3, clip_alpha=clip_alpha),
        "fp8_e4m3_channel": lambda x, clip_alpha=1.0: quantize_fp8_channel(x, FP8_E4M3, clip_alpha=clip_alpha),
        "fp8_e4m3_tile128x128": lambda x, clip_alpha=1.0: quantize_fp8_tile(x, FP8_E4M3, (128, 128), clip_alpha=clip_alpha),
        "fp8_e4m3_tile1x128": lambda x, clip_alpha=1.0: quantize_fp8_tile(x, FP8_E4M3, (1, 128), clip_alpha=clip_alpha),
        "fp8_e5m2_tensor": lambda x, clip_alpha=1.0: quantize_fp8_tensor(x, FP8_E5M2, clip_alpha=clip_alpha),
        "fp8_e5m2_channel": lambda x, clip_alpha=1.0: quantize_fp8_channel(x, FP8_E5M2, clip_alpha=clip_alpha),
        "fp8_e5m2_tile128x128": lambda x, clip_alpha=1.0: quantize_fp8_tile(x, FP8_E5M2, (128, 128), clip_alpha=clip_alpha),
        "mxfp8_e4m3_b32": lambda x, clip_alpha=1.0: quantize_mx(x, FP8_E4M3, block_size=32, e8m0_mode="ceil", clip_alpha=clip_alpha),
        "mxfp8_e5m2_b32": lambda x, clip_alpha=1.0: quantize_mx(x, FP8_E5M2, block_size=32, e8m0_mode="ceil", clip_alpha=clip_alpha),
        "mxfp6_e3m2_b32": lambda x, clip_alpha=1.0: quantize_mx(x, FP6_E3M2, block_size=32, e8m0_mode="ceil", clip_alpha=clip_alpha),
        "mxfp6_e2m3_b32": lambda x, clip_alpha=1.0: quantize_mx(x, FP6_E2M3, block_size=32, e8m0_mode="ceil", clip_alpha=clip_alpha),
        "mxfp4_e2m1_b32_ceil": lambda x, clip_alpha=1.0: quantize_mx(x, FP4_E2M1, block_size=32, e8m0_mode="ceil", clip_alpha=clip_alpha),
        "mxfp4_e2m1_b32_ocp_floor": lambda x, clip_alpha=1.0: quantize_mx(x, FP4_E2M1, block_size=32, e8m0_mode="ocp_floor", clip_alpha=clip_alpha),
        "nvfp4_e2m1_b16": lambda x, clip_alpha=1.0: quantize_nvfp4(x, block_size=16, elem_spec=FP4_E2M1, clip_alpha=clip_alpha),
    }

    exp1_matrix: dict[str, dict] = {}
    for fname, fn in format_fns.items():
        row = {}
        for dname, X in tensors.items():
            res = fn(X)
            s = sqnr_db(X, res.dequant)
            row[dname] = {
                "sqnr_db": round(s, 4),
                "eff_bits": round(res.effective_bits, 6),
                "sqnr_per_bit": round(s / res.effective_bits, 4),
                "underflow_rate": round(res.underflow_rate, 6),
                "overflow_rate": round(res.overflow_rate, 6),
            }
        exp1_matrix[fname] = row

    # ------------------------------------------------------------------
    # Exp 2: NVFP4 vs. MXFP4 Exact Decomposition + E8M0 Phase Sweep
    # ------------------------------------------------------------------
    exp2_decomp: dict[str, dict] = {}
    analytical_e8m0_ceil_waste_db = float(10.0 * np.log10(3.0 / (2.0 * np.log(2.0))))
    for dname, X in tensors.items():
        mx32_ceil = sqnr_db(X, quantize_mx(X, FP4_E2M1, block_size=32, e8m0_mode="ceil").dequant)
        mx32_floor = sqnr_db(X, quantize_mx(X, FP4_E2M1, block_size=32, e8m0_mode="ocp_floor").dequant)
        mx16_ceil = sqnr_db(X, quantize_mx(X, FP4_E2M1, block_size=16, e8m0_mode="ceil").dequant)
        mx16_floor = sqnr_db(X, quantize_mx(X, FP4_E2M1, block_size=16, e8m0_mode="ocp_floor").dequant)
        nv32 = sqnr_db(X, quantize_nvfp4(X, block_size=32, elem_spec=FP4_E2M1).dequant)
        nv16 = sqnr_db(X, quantize_nvfp4(X, block_size=16, elem_spec=FP4_E2M1).dequant)
        exp2_decomp[dname] = {
            "mxfp4_b32_ceil_db": round(mx32_ceil, 4),
            "mxfp4_b32_ocp_floor_db": round(mx32_floor, 4),
            "mxfp4_b16_ceil_db": round(mx16_ceil, 4),
            "mxfp4_b16_ocp_floor_db": round(mx16_floor, 4),
            "nvfp4_b32_db": round(nv32, 4),
            "nvfp4_b16_db": round(nv16, 4),
            "scale_format_gain_at_b32_vs_ceil_db": round(nv32 - mx32_ceil, 4),
            "scale_format_gain_at_b16_vs_ceil_db": round(nv16 - mx16_ceil, 4),
            "scale_format_gain_at_b32_vs_floor_db": round(nv32 - mx32_floor, 4),
            "block_size_gain_e8m0_32_to_16_db": round(mx16_ceil - mx32_ceil, 4),
            "block_size_gain_e4m3_32_to_16_db": round(nv16 - nv32, 4),
            "total_nvfp4_b16_over_mxfp4_b32_ceil_db": round(nv16 - mx32_ceil, 4),
            "total_nvfp4_b16_over_mxfp4_b32_floor_db": round(nv16 - mx32_floor, 4),
        }

    # Exp 2b: E8M0 scale-phase sensitivity sweep across one octave sigma = 2^(k/16)
    X_g = tensors["gaussian"]
    phase_gaps_b32 = []
    phase_gaps_b16 = []
    mx32_phase = []
    nv32_phase = []
    for k in range(16):
        sigma = 2.0 ** (k / 16.0)
        Xs = X_g * sigma
        m32 = sqnr_db(Xs, quantize_mx(Xs, FP4_E2M1, block_size=32, e8m0_mode="ceil").dequant)
        n32 = sqnr_db(Xs, quantize_nvfp4(Xs, block_size=32, elem_spec=FP4_E2M1).dequant)
        m16 = sqnr_db(Xs, quantize_mx(Xs, FP4_E2M1, block_size=16, e8m0_mode="ceil").dequant)
        n16 = sqnr_db(Xs, quantize_nvfp4(Xs, block_size=16, elem_spec=FP4_E2M1).dequant)
        mx32_phase.append(m32)
        nv32_phase.append(n32)
        phase_gaps_b32.append(n32 - m32)
        phase_gaps_b16.append(n16 - m16)

    exp2_phase_sweep = {
        "b32_mean_e8m0_loss_db": round(float(np.mean(phase_gaps_b32)), 4),
        "b32_max_e8m0_loss_db": round(float(np.max(phase_gaps_b32)), 4),
        "b32_min_e8m0_loss_db": round(float(np.min(phase_gaps_b32)), 4),
        "b32_mxfp4_phase_ripple_db": round(float(np.max(mx32_phase) - np.min(mx32_phase)), 4),
        "b32_nvfp4_phase_ripple_db": round(float(np.max(nv32_phase) - np.min(nv32_phase)), 4),
        "b16_mean_e8m0_loss_db": round(float(np.mean(phase_gaps_b16)), 4),
        "b16_max_e8m0_loss_db": round(float(np.max(phase_gaps_b16)), 4),
    }

    # ------------------------------------------------------------------
    # Exp 3: Block-Size Sweep B in {8, 16, 32, 64, 128}
    # ------------------------------------------------------------------
    block_sizes = [8, 16, 32, 64, 128]
    exp3_sweep: dict[str, dict] = {}
    for dname in ("gaussian", "student_t_df3", "llm_outlier_12s"):
        X = tensors[dname]
        sweep_d = {}
        for B in block_sizes:
            r_mx4 = quantize_mx(X, FP4_E2M1, block_size=B, e8m0_mode="ceil")
            r_nv4 = quantize_nvfp4(X, block_size=B, elem_spec=FP4_E2M1)
            r_mx6_32 = quantize_mx(X, FP6_E3M2, block_size=B, e8m0_mode="ceil")
            r_mx6_23 = quantize_mx(X, FP6_E2M3, block_size=B, e8m0_mode="ceil")
            r_mx8 = quantize_mx(X, FP8_E4M3, block_size=B, e8m0_mode="ceil")
            sweep_d[str(B)] = {
                "mxfp4_ceil": {
                    "sqnr_db": round(sqnr_db(X, r_mx4.dequant), 4),
                    "eff_bits": round(r_mx4.effective_bits, 6),
                    "sqnr_per_bit": round(sqnr_db(X, r_mx4.dequant) / r_mx4.effective_bits, 4),
                },
                "nvfp4": {
                    "sqnr_db": round(sqnr_db(X, r_nv4.dequant), 4),
                    "eff_bits": round(r_nv4.effective_bits, 6),
                    "sqnr_per_bit": round(sqnr_db(X, r_nv4.dequant) / r_nv4.effective_bits, 4),
                },
                "mxfp6_e3m2": {
                    "sqnr_db": round(sqnr_db(X, r_mx6_32.dequant), 4),
                    "eff_bits": round(r_mx6_32.effective_bits, 6),
                    "sqnr_per_bit": round(sqnr_db(X, r_mx6_32.dequant) / r_mx6_32.effective_bits, 4),
                },
                "mxfp6_e2m3": {
                    "sqnr_db": round(sqnr_db(X, r_mx6_23.dequant), 4),
                    "eff_bits": round(r_mx6_23.effective_bits, 6),
                    "sqnr_per_bit": round(sqnr_db(X, r_mx6_23.dequant) / r_mx6_23.effective_bits, 4),
                },
                "mxfp8_e4m3": {
                    "sqnr_db": round(sqnr_db(X, r_mx8.dequant), 4),
                    "eff_bits": round(r_mx8.effective_bits, 6),
                    "sqnr_per_bit": round(sqnr_db(X, r_mx8.dequant) / r_mx8.effective_bits, 4),
                },
            }
        exp3_sweep[dname] = sweep_d

    # ------------------------------------------------------------------
    # Exp 4: Outlier Mitigation (Raw vs. Optimal MSE Clip vs. Hadamard vs. Hadamard+Clip)
    # ------------------------------------------------------------------
    exp4_mitigation: dict[str, dict] = {}
    mitigation_targets = {
        "mxfp4_b32_ceil": (lambda x, clip_alpha=1.0: quantize_mx(x, FP4_E2M1, block_size=32, e8m0_mode="ceil", clip_alpha=clip_alpha), 32),
        "nvfp4_b16_had16": (lambda x, clip_alpha=1.0: quantize_nvfp4(x, block_size=16, elem_spec=FP4_E2M1, clip_alpha=clip_alpha), 16),
        "nvfp4_b16_had32": (lambda x, clip_alpha=1.0: quantize_nvfp4(x, block_size=16, elem_spec=FP4_E2M1, clip_alpha=clip_alpha), 32),
        "mxfp6_e2m3_b32": (lambda x, clip_alpha=1.0: quantize_mx(x, FP6_E2M3, block_size=32, e8m0_mode="ceil", clip_alpha=clip_alpha), 32),
    }
    for fname, (qfn, h_size) in mitigation_targets.items():
        exp4_mitigation[fname] = {}
        for dname, X in tensors.items():
            raw_res = qfn(X, clip_alpha=1.0)
            raw_sqnr = sqnr_db(X, raw_res.dequant)

            alpha_clip, clip_res = find_optimal_clip_alpha(X, qfn, alpha_min=0.20, alpha_max=1.0, grid_points=13, refine_iters=5)
            clip_sqnr = sqnr_db(X, clip_res.dequant)

            had_res = quantize_with_hadamard(X, qfn, hadamard_size=h_size, seed=2026, clip_alpha=1.0)
            had_sqnr = sqnr_db(X, had_res.dequant)

            had_qfn = lambda z, clip_alpha=1.0, _qfn=qfn, _h=h_size: quantize_with_hadamard(z, _qfn, hadamard_size=_h, seed=2026, clip_alpha=clip_alpha)
            alpha_hc, hc_res = find_optimal_clip_alpha(X, had_qfn, alpha_min=0.55, alpha_max=1.0, grid_points=10, refine_iters=4)
            hc_sqnr = sqnr_db(X, hc_res.dequant)

            exp4_mitigation[fname][dname] = {
                "raw_sqnr_db": round(raw_sqnr, 4),
                "opt_clip_alpha": round(alpha_clip, 4),
                "opt_clip_sqnr_db": round(clip_sqnr, 4),
                "hadamard_sqnr_db": round(had_sqnr, 4),
                "hadamard_plus_clip_alpha": round(alpha_hc, 4),
                "hadamard_plus_clip_sqnr_db": round(hc_sqnr, 4),
                "hadamard_gain_db": round(had_sqnr - raw_sqnr, 4),
                "hadamard_clip_gain_db": round(hc_sqnr - raw_sqnr, 4),
            }

    # ------------------------------------------------------------------
    # Exp 5: Quantized GEMM Relative Frobenius Error (X @ W^T)
    # ------------------------------------------------------------------
    exp5_gemm: dict[str, dict] = {}
    gemm_configs = {
        "fp8_e4m3_tensor": (
            lambda x: quantize_fp8_tensor(x, FP8_E4M3),
            lambda w: quantize_fp8_tensor(w, FP8_E4M3),
            None,
        ),
        "fp8_e4m3_deepseek_tile": (
            lambda x: quantize_fp8_tile(x, FP8_E4M3, (1, 128)),
            lambda w: quantize_fp8_tile(w, FP8_E4M3, (128, 128)),
            None,
        ),
        "mxfp8_e4m3_b32": (
            lambda x: quantize_mx(x, FP8_E4M3, block_size=32, e8m0_mode="ceil"),
            lambda w: quantize_mx(w, FP8_E4M3, block_size=32, e8m0_mode="ceil"),
            None,
        ),
        "mxfp6_e2m3_b32": (
            lambda x: quantize_mx(x, FP6_E2M3, block_size=32, e8m0_mode="ceil"),
            lambda w: quantize_mx(w, FP6_E2M3, block_size=32, e8m0_mode="ceil"),
            None,
        ),
        "mxfp6_e3m2_b32": (
            lambda x: quantize_mx(x, FP6_E3M2, block_size=32, e8m0_mode="ceil"),
            lambda w: quantize_mx(w, FP6_E3M2, block_size=32, e8m0_mode="ceil"),
            None,
        ),
        "mxfp4_b32_raw": (
            lambda x: quantize_mx(x, FP4_E2M1, block_size=32, e8m0_mode="ceil"),
            lambda w: quantize_mx(w, FP4_E2M1, block_size=32, e8m0_mode="ceil"),
            None,
        ),
        "mxfp4_b32_had32": (
            lambda x: quantize_mx(x, FP4_E2M1, block_size=32, e8m0_mode="ceil"),
            lambda w: quantize_mx(w, FP4_E2M1, block_size=32, e8m0_mode="ceil"),
            32,
        ),
        "nvfp4_b16_raw": (
            lambda x: quantize_nvfp4(x, block_size=16, elem_spec=FP4_E2M1),
            lambda w: quantize_nvfp4(w, block_size=16, elem_spec=FP4_E2M1),
            None,
        ),
        "nvfp4_b16_had16": (
            lambda x: quantize_nvfp4(x, block_size=16, elem_spec=FP4_E2M1),
            lambda w: quantize_nvfp4(w, block_size=16, elem_spec=FP4_E2M1),
            16,
        ),
    }
    for cname, (qx, qw, hs) in gemm_configs.items():
        err_gauss = quantized_gemm_rel_error(tensors["gaussian"], W, qx, qw, hadamard_size=hs)
        err_t3 = quantized_gemm_rel_error(tensors["student_t_df3"], W, qx, qw, hadamard_size=hs)
        err_out = quantized_gemm_rel_error(tensors["llm_outlier_12s"], W, qx, qw, hadamard_size=hs)
        exp5_gemm[cname] = {
            "gaussian_rel_frob": round(err_gauss, 6),
            "student_t_df3_rel_frob": round(err_t3, 6),
            "llm_outlier_12s_rel_frob": round(err_out, 6),
        }

    # ------------------------------------------------------------------
    # Exp 6: Wide-Dynamic-Range Backward Gradient Underflow/Overflow
    # ------------------------------------------------------------------
    grad_formats = {
        "fp8_e4m3_tensor": lambda g: quantize_fp8_tensor(g, FP8_E4M3),
        "fp8_e5m2_tensor": lambda g: quantize_fp8_tensor(g, FP8_E5M2),
        "fp8_e4m3_channel": lambda g: quantize_fp8_channel(g, FP8_E4M3),
        "fp8_e5m2_channel": lambda g: quantize_fp8_channel(g, FP8_E5M2),
        "fp8_e4m3_tile128x128": lambda g: quantize_fp8_tile(g, FP8_E4M3, (128, 128)),
        "mxfp8_e4m3_b32": lambda g: quantize_mx(g, FP8_E4M3, block_size=32, e8m0_mode="ceil"),
        "mxfp8_e5m2_b32": lambda g: quantize_mx(g, FP8_E5M2, block_size=32, e8m0_mode="ceil"),
        "mxfp6_e3m2_b32": lambda g: quantize_mx(g, FP6_E3M2, block_size=32, e8m0_mode="ceil"),
        "mxfp4_e2m1_b32": lambda g: quantize_mx(g, FP4_E2M1, block_size=32, e8m0_mode="ceil"),
        "nvfp4_e2m1_b16": lambda g: quantize_nvfp4(g, block_size=16, elem_spec=FP4_E2M1),
    }
    exp6_grad: dict[str, dict] = {}
    row_rms = np.sqrt(np.mean(G_wide ** 2, axis=1))
    small_rows_mask = row_rms <= 1e-3
    for fname, fn in grad_formats.items():
        res = fn(G_wide)
        per_row_sqnrs = [sqnr_db(G_wide[i], res.dequant[i]) for i in range(G_wide.shape[0])]
        small_row_uf = float(
            np.sum((np.abs(G_wide[small_rows_mask]) > 0.0) & (res.dequant[small_rows_mask] == 0.0))
            / np.sum(np.abs(G_wide[small_rows_mask]) > 0.0)
        )
        exp6_grad[fname] = {
            "global_sqnr_db": round(sqnr_db(G_wide, res.dequant), 4),
            "mean_per_row_sqnr_db": round(float(np.mean(per_row_sqnrs)), 4),
            "median_per_row_sqnr_db": round(float(np.median(per_row_sqnrs)), 4),
            "underflow_rate": round(res.underflow_rate, 6),
            "small_row_underflow_rate": round(small_row_uf, 6),
            "overflow_rate": round(res.overflow_rate, 6),
            "eff_bits": round(res.effective_bits, 6),
        }

    elapsed = time.perf_counter() - t0
    results = {
        "meta": {
            "tensor_shape": list(shape),
            "elapsed_sec": round(elapsed, 3),
            "analytical_e8m0_ceil_waste_db": round(analytical_e8m0_ceil_waste_db, 4),
        },
        "exp1_format_matrix": exp1_matrix,
        "exp2_nvfp4_decomposition": exp2_decomp,
        "exp2b_e8m0_phase_sweep": exp2_phase_sweep,
        "exp3_block_size_sweep": exp3_sweep,
        "exp4_outlier_mitigation": exp4_mitigation,
        "exp5_gemm_rel_frob": exp5_gemm,
        "exp6_backward_gradients": exp6_grad,
    }

    if save_path is not None:
        save_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def _print_summary(res: dict) -> None:
    print(f"Benchmark completed in {res['meta']['elapsed_sec']}s")
    print(f"Analytical E8M0 ceil waste: {res['meta']['analytical_e8m0_ceil_waste_db']} dB\n")

    print("=== Exp 1: SQNR (dB) & Eff Bits ===")
    header = f"{'Format':26s} {'EffBit':>7s} {'Gauss':>8s} {'Laplace':>8s} {'Stud-t3':>8s} {'Out12s':>8s}"
    print(header)
    for fname, row in res["exp1_format_matrix"].items():
        eb = row["gaussian"]["eff_bits"]
        print(
            f"{fname:26s} {eb:7.3f} "
            f"{row['gaussian']['sqnr_db']:8.2f} "
            f"{row['laplace']['sqnr_db']:8.2f} "
            f"{row['student_t_df3']['sqnr_db']:8.2f} "
            f"{row['llm_outlier_12s']['sqnr_db']:8.2f}"
        )

    print("\n=== Exp 2: NVFP4 vs MXFP4 Decomposition (dB) ===")
    for dname, d in res["exp2_nvfp4_decomposition"].items():
        print(
            f"  {dname:16s}: MX32(ceil)={d['mxfp4_b32_ceil_db']:.2f}, MX32(floor)={d['mxfp4_b32_ocp_floor_db']:.2f}, "
            f"NV32={d['nvfp4_b32_db']:.2f} (+{d['scale_format_gain_at_b32_vs_ceil_db']:.2f} scale), "
            f"NV16={d['nvfp4_b16_db']:.2f} (+{d['block_size_gain_e4m3_32_to_16_db']:.2f} B16, "
            f"+{d['total_nvfp4_b16_over_mxfp4_b32_ceil_db']:.2f} total vs ceil)"
        )

    ps = res["exp2b_e8m0_phase_sweep"]
    print(
        f"\n=== Exp 2b: E8M0 Phase Sweep (Gaussian, 16 phases in [1,2)) ===\n"
        f"  B=32: mean E8M0 loss={ps['b32_mean_e8m0_loss_db']:.2f} dB, "
        f"max={ps['b32_max_e8m0_loss_db']:.2f} dB, min={ps['b32_min_e8m0_loss_db']:.2f} dB | "
        f"MXFP4 ripple={ps['b32_mxfp4_phase_ripple_db']:.2f} dB vs NVFP4 ripple={ps['b32_nvfp4_phase_ripple_db']:.2f} dB\n"
        f"  B=16: mean E8M0 loss={ps['b16_mean_e8m0_loss_db']:.2f} dB, "
        f"max={ps['b16_max_e8m0_loss_db']:.2f} dB"
    )

    print("\n=== Exp 3: Block-Size Sweep (Gaussian) ===")
    for B, d in res["exp3_block_size_sweep"]["gaussian"].items():
        print(
            f"  B={int(B):3d}: MXFP4={d['mxfp4_ceil']['sqnr_db']:.2f}dB ({d['mxfp4_ceil']['eff_bits']:.2f}b, "
            f"{d['mxfp4_ceil']['sqnr_per_bit']:.2f} dB/b) | "
            f"NVFP4={d['nvfp4']['sqnr_db']:.2f}dB ({d['nvfp4']['eff_bits']:.2f}b, "
            f"{d['nvfp4']['sqnr_per_bit']:.2f} dB/b) | "
            f"MXFP6-E2M3={d['mxfp6_e2m3']['sqnr_db']:.2f}dB ({d['mxfp6_e2m3']['eff_bits']:.2f}b, "
            f"{d['mxfp6_e2m3']['sqnr_per_bit']:.2f} dB/b)"
        )

    print("\n=== Exp 4: Outlier Mitigation (+/-12sigma) ===")
    for fname, dmap in res["exp4_outlier_mitigation"].items():
        d = dmap["llm_outlier_12s"]
        print(
            f"  {fname:16s}: raw={d['raw_sqnr_db']:.2f}dB | clip(a={d['opt_clip_alpha']:.2f})={d['opt_clip_sqnr_db']:.2f}dB | "
            f"had={d['hadamard_sqnr_db']:.2f}dB ({d['hadamard_gain_db']:+.2f}) | "
            f"had+clip={d['hadamard_plus_clip_sqnr_db']:.2f}dB"
        )

    print("\n=== Exp 5: GEMM Rel Frobenius Error ===")
    for cname, d in res["exp5_gemm_rel_frob"].items():
        print(
            f"  {cname:24s}: Gauss={d['gaussian_rel_frob']:.4f} | Stud-t3={d['student_t_df3_rel_frob']:.4f} | "
            f"Out12s={d['llm_outlier_12s_rel_frob']:.4f}"
        )

    print("\n=== Exp 6: Wide-Dynamic-Range Backward Gradients ===")
    for fname, d in res["exp6_backward_gradients"].items():
        print(
            f"  {fname:22s}: globSQNR={d['global_sqnr_db']:6.2f}dB | meanRowSQNR={d['mean_per_row_sqnr_db']:6.2f}dB | "
            f"UF={d['underflow_rate']*100:6.2f}% | smallRowUF={d['small_row_underflow_rate']*100:6.2f}%"
        )


if __name__ == "__main__":
    out_file = Path(__file__).parent / "results.json"
    results = run_all_benchmarks(save_path=out_file)
    _print_summary(results)
