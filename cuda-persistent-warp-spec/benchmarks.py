"""Deterministic benchmark & adversarial falsification suite for cuda-persistent-warp-spec.

Runs:
1. GEMM sweeps (square & non-square) on H100-SXM5 and B200-SXM (FP16 & FP8)
2. FlashAttention-3 Forward & Backward sweeps on H100-SXM5 and B200-SXM
3. Four Adversarial Falsification (`breaks_at`) stress tests:
   - Dead End 1: Over-allocating ring-buffer stages S > S* and S > S_max (SMEM spill)
   - Dead End 2: Uniform register allocation without `setmaxnreg` (producer waste + consumer spill)
   - Dead End 3: Persistent kernels on tiny/ragged grids (T_tiles < N_SM tail quantization)
   - Dead End 4: Naive row-major tile rasterization thrashing L2 (2x-4x DRAM traffic blowup)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from adastage_pingpong import (
    compute_adagrid_split_k,
    compute_optimal_l2_swizzle_width,
    compute_register_split,
    simulate_l2_rasterization,
)
from hw_specs import B200_SXM, H100_SXM5, GPUArchSpec
from pipeline_sim import simulate_flash_attention, simulate_gemm


def run_gemm_benchmarks() -> Dict[str, Any]:
    shapes = [
        ("square_4k", 4096, 4096, 4096),
        ("square_8k", 8192, 8192, 8192),
        ("tall_skinny_8k_1k", 8192, 1024, 8192),
        ("wide_1k_8k", 1024, 8192, 8192),
        ("rect_16k_2k_4k", 16384, 2048, 4096),
    ]
    methods = [
        "non_persistent",
        "persistent_linear",
        "persistent_hilbert",
        "warp_spec_fixed",
        "adastage_l2swizzle",
    ]
    results: Dict[str, Any] = {}
    for arch in (H100_SXM5, B200_SXM):
        for dtype in ("fp16", "fp8"):
            key = f"{arch.name}_{dtype}"
            results[key] = {}
            for sname, m, n, k in shapes:
                row = {}
                for method in methods:
                    res = simulate_gemm(arch, m, n, k, dtype=dtype, method=method)
                    row[method] = {
                        "tflops": round(res.achieved_tflops, 2),
                        "util_pct": round(res.peak_tflops_util * 100.0, 2),
                        "time_ms": round(res.time_ms, 4),
                        "stages": res.stages,
                        "s_star": res.s_star,
                        "swizzle_w": res.swizzle_width,
                        "l2_hit_pct": round(res.l2_hit_rate * 100.0, 2),
                        "dram_taf": round(res.dram_taf, 3),
                        "spill_regs": res.spill_regs,
                    }
                base_tf = row["non_persistent"]["tflops"]
                lin_tf = row["persistent_linear"]["tflops"]
                ada_tf = row["adastage_l2swizzle"]["tflops"]
                row["speedup_vs_non_persistent"] = round(ada_tf / base_tf, 3)
                row["speedup_vs_persistent_linear"] = round(ada_tf / lin_tf, 3)
                results[key][sname] = row
    return results


def run_flash_attention_benchmarks() -> Dict[str, Any]:
    configs = [
        ("seq4k_fwd_causal", 4, 32, 4096, 128, True, "forward"),
        ("seq8k_fwd_causal", 4, 32, 8192, 128, True, "forward"),
        ("seq16k_fwd_causal", 2, 32, 16384, 128, True, "forward"),
        ("seq8k_bwd_causal", 4, 32, 8192, 128, True, "backward"),
        ("seq8k_fwd_full", 4, 32, 8192, 128, False, "forward"),
    ]
    methods = ["fa2_non_persistent", "fa3_ws_lockstep", "fa3_adastage_pingpong"]
    results: Dict[str, Any] = {}
    for arch in (H100_SXM5, B200_SXM):
        for dtype in ("fp16", "fp8"):
            key = f"{arch.name}_{dtype}"
            results[key] = {}
            for cname, b, h, n, d, causal, direction in configs:
                row = {}
                for method in methods:
                    res = simulate_flash_attention(
                        arch,
                        batch=b,
                        num_heads=h,
                        seq_len=n,
                        head_dim=d,
                        causal=causal,
                        direction=direction,
                        dtype=dtype,
                        method=method,
                    )
                    row[method] = {
                        "tflops": round(res.achieved_tflops, 2),
                        "util_pct": round(res.peak_tflops_util * 100.0, 2),
                        "time_ms": round(res.time_ms, 4),
                        "stages": res.stages,
                        "s_star": res.s_star,
                        "sfu_overlap_pct": round(res.sfu_overlap_fraction * 100.0, 1),
                        "t_wgmma": round(res.t_wgmma_per_kv_tile, 1),
                        "t_sfu": round(res.t_sfu_per_kv_tile, 1),
                        "spill_regs": res.spill_regs,
                    }
                fa2_tf = row["fa2_non_persistent"]["tflops"]
                lock_tf = row["fa3_ws_lockstep"]["tflops"]
                pp_tf = row["fa3_adastage_pingpong"]["tflops"]
                row["speedup_vs_fa2"] = round(pp_tf / fa2_tf, 3)
                row["speedup_vs_lockstep"] = round(pp_tf / lock_tf, 3)
                results[key][cname] = row
    return results


def run_falsification_suite() -> Dict[str, Any]:
    """Run all 4 adversarial falsification (`breaks_at`) stress tests."""
    out: Dict[str, Any] = {}

    # Dead End 1: Over-allocating ring-buffer stages S > S* and S > S_max
    stage_sweep = []
    # Use H100 FP16 8192^3 with BM=128, BN=256, BK=64 -> stage_bytes = (128+256)*64*2 = 49,152 B (~48 KB)
    # 228 KB - 16 KB = 212 KB -> S_max = 4 stages!
    for s in range(1, 7):
        r = simulate_gemm(
            H100_SXM5, 8192, 8192, 8192, dtype="fp16", method="adastage_l2swizzle", stages_override=s
        )
        stage_sweep.append(
            {
                "S": s,
                "s_star": r.s_star,
                "s_max_smem": r.s_max_smem,
                "smem_overflow": r.smem_overflow,
                "tflops": round(r.achieved_tflops, 2),
                "stall_cycles": round(r.producer_stall_cycles, 1),
            }
        )
    # Also test a smaller tile (BM=128, BN=128, BK=64 -> 32 KB/stage, S_max=6) where S* < S_max
    # to show 0.0% gain past S* before SMEM overflow!
    small_tile_sweep = []
    for s in range(1, 8):
        r = simulate_gemm(
            H100_SXM5,
            8192,
            8192,
            8192,
            dtype="fp16",
            method="adastage_l2swizzle",
            bm=128,
            bn=128,
            bk=64,
            stages_override=s,
        )
        small_tile_sweep.append(
            {
                "S": s,
                "s_star": r.s_star,
                "s_max_smem": r.s_max_smem,
                "smem_overflow": r.smem_overflow,
                "tflops": round(r.achieved_tflops, 2),
                "stall_cycles": round(r.producer_stall_cycles, 1),
            }
        )
    out["dead_end_1_stage_overalloc"] = {
        "bm128_bn256_sweep": stage_sweep,
        "bm128_bn128_sweep": small_tile_sweep,
    }

    # Dead End 2: Uniform register allocation without `setmaxnreg` on H100
    reg_uniform = compute_register_split(H100_SXM5, use_setmaxnreg=False)
    reg_asym = compute_register_split(H100_SXM5, use_setmaxnreg=True)
    gemm_uniform = simulate_gemm(
        H100_SXM5, 8192, 8192, 8192, dtype="fp16", method="adastage_l2swizzle", use_setmaxnreg_override=False
    )
    gemm_asym = simulate_gemm(
        H100_SXM5, 8192, 8192, 8192, dtype="fp16", method="adastage_l2swizzle", use_setmaxnreg_override=True
    )
    fa3_uniform = simulate_flash_attention(
        H100_SXM5, 4, 32, 8192, 128, True, "forward", "fp16", "fa3_adastage_pingpong", use_setmaxnreg_override=False
    )
    fa3_asym = simulate_flash_attention(
        H100_SXM5, 4, 32, 8192, 128, True, "forward", "fp16", "fa3_adastage_pingpong", use_setmaxnreg_override=True
    )
    out["dead_end_2_uniform_regs"] = {
        "uniform_r_prod": reg_uniform.r_prod,
        "uniform_r_cons": reg_uniform.r_cons,
        "uniform_wasted_prod_regs": reg_uniform.wasted_prod_regs_total,
        "uniform_spill_regs_per_cons_thread": reg_uniform.spill_regs_per_cons_thread,
        "asym_r_prod": reg_asym.r_prod,
        "asym_r_cons": reg_asym.r_cons,
        "asym_spill_regs": reg_asym.spill_regs_per_cons_thread,
        "gemm_uniform_tflops": round(gemm_uniform.achieved_tflops, 2),
        "gemm_asym_tflops": round(gemm_asym.achieved_tflops, 2),
        "gemm_slowdown_x": round(gemm_asym.achieved_tflops / gemm_uniform.achieved_tflops, 3),
        "fa3_uniform_tflops": round(fa3_uniform.achieved_tflops, 2),
        "fa3_asym_tflops": round(fa3_asym.achieved_tflops, 2),
        "fa3_slowdown_x": round(fa3_asym.achieved_tflops / fa3_uniform.achieved_tflops, 3),
    }

    # Dead End 3: Persistent kernels on tiny/ragged grids (T_tiles < N_SM)
    tiny_shapes = [
        ("tiny_512x1024_k8192", 512, 1024, 8192),  # 4 x 4 = 16 tiles (< 132 SMs -> 87.9% idle!)
        ("tiny_1024x1024_k8192", 1024, 1024, 8192),  # 8 x 4 = 32 tiles (< 132 SMs -> 75.8% idle!)
        ("ragged_1024x2048_k8192", 1024, 2048, 8192),  # 8 x 8 = 64 tiles (< 132 SMs -> 51.5% idle!)
    ]
    tiny_results = {}
    for name, m, n, k in tiny_shapes:
        r_static = simulate_gemm(H100_SXM5, m, n, k, dtype="fp16", method="warp_spec_fixed")
        r_adagrid = simulate_gemm(H100_SXM5, m, n, k, dtype="fp16", method="adastage_l2swizzle")
        tiny_results[name] = {
            "output_tiles": (m // 128) * (n // 256),
            "h100_sms": H100_SXM5.num_sms,
            "static_persistent_sm_util_pct": round(r_static.active_sm_util * 100.0, 2),
            "static_persistent_tflops": round(r_static.achieved_tflops, 2),
            "adagrid_split_k": r_adagrid.split_k,
            "adagrid_sm_util_pct": round(r_adagrid.active_sm_util * 100.0, 2),
            "adagrid_tflops": round(r_adagrid.achieved_tflops, 2),
            "adagrid_speedup_x": round(r_adagrid.achieved_tflops / r_static.achieved_tflops, 3),
        }
    out["dead_end_3_tiny_grid_persistent"] = tiny_results

    # Dead End 4: Naive row-major tile rasterization thrashing H100's 50 MB L2 cache
    l2_shapes = [
        ("gemm_8192_cube_fp16", 8192, 8192, 8192),
        ("gemm_12288_cube_fp16", 12288, 12288, 8192),
        ("gemm_16384_4096_8192_fp16", 16384, 4096, 8192),
    ]
    l2_results = {}
    for name, m, n, k in l2_shapes:
        r_row = simulate_l2_rasterization(
            m, n, k, 128, 256, 64, 2, H100_SXM5.l2_cache_bytes, H100_SXM5.num_sms, "row_major"
        )
        r_hilb = simulate_l2_rasterization(
            m, n, k, 128, 256, 64, 2, H100_SXM5.l2_cache_bytes, H100_SXM5.num_sms, "hilbert"
        )
        w_star = compute_optimal_l2_swizzle_width(
            m, n, k, 128, 256, 64, 2, H100_SXM5.l2_cache_bytes, H100_SXM5.num_sms
        )
        r_swiz = simulate_l2_rasterization(
            m, n, k, 128, 256, 64, 2, H100_SXM5.l2_cache_bytes, H100_SXM5.num_sms, "l2_wave_swizzle", w_star
        )
        l2_results[name] = {
            "w_star": w_star,
            "row_major_dram_mb": round(r_row.actual_dram_bytes / 1e6, 2),
            "row_major_taf": round(r_row.traffic_amplification_factor, 3),
            "row_major_l2_hit_pct": round(r_row.l2_hit_rate * 100.0, 2),
            "hilbert_dram_mb": round(r_hilb.actual_dram_bytes / 1e6, 2),
            "hilbert_taf": round(r_hilb.traffic_amplification_factor, 3),
            "l2_swizzle_dram_mb": round(r_swiz.actual_dram_bytes / 1e6, 2),
            "l2_swizzle_taf": round(r_swiz.traffic_amplification_factor, 3),
            "l2_swizzle_l2_hit_pct": round(r_swiz.l2_hit_rate * 100.0, 2),
            "dram_blowup_row_vs_swizzle_x": round(
                r_row.actual_dram_bytes / max(1, r_swiz.actual_dram_bytes), 3
            ),
        }
    out["dead_end_4_row_major_l2_thrash"] = l2_results

    return out


def main() -> None:
    report = {
        "gemm": run_gemm_benchmarks(),
        "flash_attention": run_flash_attention_benchmarks(),
        "falsifications": run_falsification_suite(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
