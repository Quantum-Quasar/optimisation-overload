"""
Comprehensive deterministic benchmark suite for Dynamic 4D Gaussian Splatting
(4DGS) vs Neural Radiance Caches (NRC).

Evaluates:
  1. Pixel-level 4DGS image quality (PSNR, max channel error, exact Porter-Duff
     depth-chunk associativity, adaptive SH compression, Hybrid-4DGS-NRC on
     smooth vs high-frequency far-field backgrounds, and aggressive opacity
     pruning collapse).
  2. Production-scale (2M-10M splats, 1080p/4K) HBM bandwidth breakdown,
     static/dynamic split sort caching (with f_dyn crossover sweep), SM
     tile-splitting makespan under severe foreground skew, and Pure-NRC /
     Hybrid-4DGS-NRC crossover.
"""

from __future__ import annotations

from typing import Dict, Any
import json
import numpy as np

from scene_rasterizer import (
    SH_BYTES_FP32_DEG3,
    compute_psnr,
    generate_4dgs_scene,
    quantize_sh_adaptive,
    render_4dgs_frame,
    render_hybrid_4dgs_nrc,
)
from hw_sim import (
    H100_SXM5,
    RTX_4090,
    WORKLOADS,
    compute_hbm_and_fps,
    generate_tile_load_distribution,
    simulate_sm_makespan,
)


def run_pixel_quality_suite() -> Dict[str, Any]:
    """Run exact pixel-level 4DGS rasterization benchmarks and parity checks."""
    scene = generate_4dgs_scene(n_splats=2800, width=96, height=96, tile_size=16, seed=20261218)

    # 1. Exact unpruned FP32 4DGS reference
    ref = render_4dgs_frame(scene, t=0.1, sh_override=None, t_cutoff=0.0, alpha_prune_thresh=0.0, chunk_size=0)
    img_ref = ref["image"]

    # 2. Exact Porter-Duff depth-chunked tile splitting parity (no early exit, FP32 SH)
    chunk_exact = render_4dgs_frame(scene, t=0.1, sh_override=None, t_cutoff=0.0, alpha_prune_thresh=0.0, chunk_size=32)
    chunk_max_diff = float(np.max(np.abs(img_ref - chunk_exact["image"])))
    chunk_psnr = compute_psnr(img_ref, chunk_exact["image"])

    # 3. Transmittance early-termination only (epsilon = 0.005)
    eps = 0.005
    t_exit = render_4dgs_frame(scene, t=0.1, sh_override=None, t_cutoff=eps, alpha_prune_thresh=0.0, chunk_size=0)
    t_exit_max_err = float(np.max(np.abs(img_ref - t_exit["image"])))
    t_exit_psnr = compute_psnr(img_ref, t_exit["image"])

    # 4. Adaptive SH-degree + mixed-precision quantization
    sh_q, degrees, sh_bytes_adapt = quantize_sh_adaptive(scene.sh_coeffs, scene.radius, scene.depth)
    sh_bytes_fp32 = len(scene.radius) * SH_BYTES_FP32_DEG3
    sh_compression = sh_bytes_fp32 / float(sh_bytes_adapt)

    # 5. Full SpatioTemp-Tile4DGS (safe temporal prune 1/255 + adaptive SH + T<=0.005 + chunk=32)
    st_res = render_4dgs_frame(
        scene,
        t=0.1,
        sh_override=sh_q,
        t_cutoff=eps,
        alpha_prune_thresh=1.0 / 255.0,
        chunk_size=32,
    )
    st_psnr = compute_psnr(img_ref, st_res["image"])
    st_eval_reduction = ref["total_splat_evals"] / float(max(1, st_res["total_splat_evals"]))

    # 6. Dead End D4: Aggressive opacity pruning sweep
    prune_sweep = {}
    for thresh in (0.004, 0.02, 0.05, 0.08):
        pr = render_4dgs_frame(
            scene,
            t=0.1,
            sh_override=None,
            t_cutoff=0.0,
            alpha_prune_thresh=thresh,
            chunk_size=0,
        )
        prune_sweep[f"alpha_{thresh:.3f}"] = {
            "psnr_db": round(compute_psnr(img_ref, pr["image"]), 3),
            "active_splats": pr["active_splats"],
            "pruned_frac": round(1.0 - pr["active_splats"] / float(len(scene.radius)), 4),
        }

    # 7. Hybrid-4DGS-NRC on smooth far-field background
    bg_mask = scene.depth > 11.8
    bg_only_scene = generate_4dgs_scene(n_splats=2800, width=96, height=96, tile_size=16, seed=20261218)
    bg_only_scene.base_opacity[~bg_mask] = 0.0
    ref_bg = render_4dgs_frame(bg_only_scene, t=0.1, t_cutoff=0.0, chunk_size=0)["image"]

    hybrid_res = render_hybrid_4dgs_nrc(
        scene,
        ref_bg_image=ref_bg,
        t=0.1,
        z_cut=11.8,
        sh_override=sh_q,
        t_cutoff=eps,
        chunk_size=32,
        nrc_grid_res=24,
    )
    hybrid_psnr = compute_psnr(img_ref, hybrid_res["image"])

    # 8. Hybrid-4DGS-NRC breaks_at stress test: high-frequency checkerboard far-wall
    hf_scene = generate_4dgs_scene(
        n_splats=2800, width=96, height=96, tile_size=16, seed=20261218, high_freq_bg=True
    )
    hf_ref = render_4dgs_frame(hf_scene, t=0.1, t_cutoff=0.0, chunk_size=0)["image"]
    hf_bg_only = generate_4dgs_scene(
        n_splats=2800, width=96, height=96, tile_size=16, seed=20261218, high_freq_bg=True
    )
    hf_bg_only.base_opacity[hf_bg_only.depth <= 11.8] = 0.0
    hf_ref_bg = render_4dgs_frame(hf_bg_only, t=0.1, t_cutoff=0.0, chunk_size=0)["image"]
    hf_sh_q, _, _ = quantize_sh_adaptive(hf_scene.sh_coeffs, hf_scene.radius, hf_scene.depth)
    hf_hybrid = render_hybrid_4dgs_nrc(
        hf_scene,
        ref_bg_image=hf_ref_bg,
        t=0.1,
        z_cut=11.8,
        sh_override=hf_sh_q,
        t_cutoff=eps,
        chunk_size=32,
        nrc_grid_res=24,
    )
    hybrid_high_freq_bg_psnr = compute_psnr(hf_ref, hf_hybrid["image"])

    # 9. Pure-NRC low-rank approximation of the full dynamic scene
    hybrid_pure_nrc = render_hybrid_4dgs_nrc(
        scene,
        ref_bg_image=img_ref,
        t=0.1,
        z_cut=0.0,
        sh_override=None,
        t_cutoff=0.0,
        chunk_size=0,
        nrc_grid_res=20,
    )
    pure_nrc_psnr = compute_psnr(img_ref, hybrid_pure_nrc["image"])

    # 10. Sub-pixel SH ablation (Dead End D2)
    sh_subpx_d0 = scene.sh_coeffs.copy()
    subpx_mask = scene.radius < 1.35
    sh_subpx_d0[subpx_mask, 1:, :] = 0.0
    subpx_res = render_4dgs_frame(scene, t=0.1, sh_override=sh_subpx_d0, t_cutoff=0.0, chunk_size=0)
    subpx_d0_psnr = compute_psnr(img_ref, subpx_res["image"])

    return {
        "n_splats": len(scene.radius),
        "ref_splat_evals": ref["total_splat_evals"],
        "porter_duff_chunk_max_diff": chunk_max_diff,
        "porter_duff_chunk_psnr_db": round(chunk_psnr, 3),
        "transmittance_eps": eps,
        "transmittance_max_channel_err": t_exit_max_err,
        "transmittance_psnr_db": round(t_exit_psnr, 3),
        "sh_fp32_bytes": sh_bytes_fp32,
        "sh_adaptive_bytes": sh_bytes_adapt,
        "sh_compression_ratio": round(sh_compression, 3),
        "sh_degree_counts": {str(d): int(np.sum(degrees == d)) for d in range(4)},
        "subpixel_deg0_psnr_db": round(subpx_d0_psnr, 3),
        "subpixel_splat_frac": round(float(np.mean(subpx_mask)), 4),
        "spatiotemp_tile4dgs_psnr_db": round(st_psnr, 3),
        "spatiotemp_tile4dgs_eval_reduction": round(st_eval_reduction, 3),
        "hybrid_4dgs_nrc_psnr_db": round(hybrid_psnr, 3),
        "hybrid_4dgs_nrc_high_freq_bg_psnr_db": round(hybrid_high_freq_bg_psnr, 3),
        "hybrid_offloaded_bg_splats": hybrid_res["offloaded_bg_splats"],
        "pure_nrc_psnr_db": round(pure_nrc_psnr, 3),
        "aggressive_prune_sweep": prune_sweep,
    }


def run_hardware_roofline_suite() -> Dict[str, Any]:
    """Run production-scale (2M-10M splats) HBM & SM tile-skew simulations."""
    methods = [
        "naive_4dgs",
        "uniform_sh3_only",
        "unsplit_tiles_only",
        "spatiotemp_tile4dgs",
        "hybrid_4dgs_nrc",
        "pure_nrc",
    ]
    gpus = [RTX_4090, H100_SXM5]
    results: Dict[str, Any] = {}

    for gpu in gpus:
        gpu_res: Dict[str, Any] = {}
        for wl in WORKLOADS:
            wl_res: Dict[str, Any] = {}
            for m in methods:
                wl_res[m] = compute_hbm_and_fps(wl, gpu, m, chunk_cap=512)
            naive = wl_res["naive_4dgs"]
            st = wl_res["spatiotemp_tile4dgs"]
            hyb = wl_res["hybrid_4dgs_nrc"]
            unsplit = wl_res["unsplit_tiles_only"]
            wl_res["summary_ratios"] = {
                "st_hbm_reduction_x": round(naive["total_hbm_gb"] / st["total_hbm_gb"], 3),
                "st_sort_hbm_reduction_x": round(naive["sort_hbm_gb"] / st["sort_hbm_gb"], 3),
                "st_fps_speedup_x": round(st["fps"] / naive["fps"], 3),
                "hybrid_hbm_reduction_x": round(naive["total_hbm_gb"] / hyb["total_hbm_gb"], 3),
                "hybrid_fps_speedup_x": round(hyb["fps"] / naive["fps"], 3),
                "tile_split_makespan_speedup_x": round(
                    unsplit["makespan_splats"] / st["makespan_splats"], 3
                ),
                "unsplit_imbalance_ratio": round(unsplit["imbalance_ratio"], 3),
                "split_imbalance_ratio": round(st["imbalance_ratio"], 3),
            }
            gpu_res[wl.name] = wl_res
        results[gpu.name] = gpu_res

    # Explicit foreground skew stress test on 1080p_5M_fg_skew100x
    skew_wl = WORKLOADS[1]
    loads = generate_tile_load_distribution(skew_wl, eval_frac=1.0, seed=42)
    unsplit_skew = simulate_sm_makespan(loads, num_sms=RTX_4090.num_sms, chunk_cap=0)
    split_skew = simulate_sm_makespan(loads, num_sms=RTX_4090.num_sms, chunk_cap=512)
    results["skew_stress"] = {
        "max_to_median_tile_ratio": round(float(np.max(loads) / np.median(loads)), 2),
        "unsplit_makespan": round(unsplit_skew["makespan_splats"], 1),
        "split_makespan": round(split_skew["makespan_splats"], 1),
        "makespan_speedup_x": round(unsplit_skew["makespan_splats"] / split_skew["makespan_splats"], 3),
        "unsplit_sm_util": round(unsplit_skew["mean_sm_util"], 4),
        "split_sm_util": round(split_skew["mean_sm_util"], 4),
    }

    # Split-sort dynamic fraction crossover sweep (P=6 passes -> theoretical crossover f_dyn = 1 - 1/P = 0.8333)
    p_passes = 6
    fdyn_sweep = {}
    for f_dyn in (0.10, 0.25, 0.50, 0.80, 0.85, 1.00):
        naive_rw = 2.0 * p_passes
        split_rw = 2.0 * p_passes * f_dyn + 2.0  # excluding amortized keyframe term
        fdyn_sweep[f"fdyn_{f_dyn:.2f}"] = round(naive_rw / split_rw, 3)
    results["split_sort_fdyn_speedup"] = fdyn_sweep

    return results


def main() -> None:
    pixel_res = run_pixel_quality_suite()
    hw_res = run_hardware_roofline_suite()
    print("=== PIXEL QUALITY SUITE ===")
    print(json.dumps(pixel_res, indent=2))
    print("\n=== HARDWARE ROOFLINE SUMMARY (RTX-4090 & H100-SXM5) ===")
    for gpu_name in ("RTX-4090", "H100-SXM5"):
        print(f"\n[{gpu_name}]")
        for wl_name, wl_data in hw_res[gpu_name].items():
            s = wl_data["summary_ratios"]
            naive = wl_data["naive_4dgs"]
            st = wl_data["spatiotemp_tile4dgs"]
            hyb = wl_data["hybrid_4dgs_nrc"]
            nrc = wl_data["pure_nrc"]
            print(
                f"  {wl_name:26s} | Naive: {naive['total_hbm_gb']:5.2f} GB ({naive['fps']:5.1f} FPS) | "
                f"ST-Tile4DGS: {st['total_hbm_gb']:4.2f} GB ({st['fps']:5.1f} FPS, {s['st_hbm_reduction_x']:.2f}x HBM, {s['st_fps_speedup_x']:.2f}x FPS) | "
                f"Hybrid-NRC: {hyb['total_hbm_gb']:4.2f} GB ({hyb['fps']:5.1f} FPS, {s['hybrid_hbm_reduction_x']:.2f}x HBM) | "
                f"Pure-NRC: {nrc['total_hbm_gb']:4.2f} GB ({nrc['fps']:5.1f} FPS)"
            )
    print("\n=== FOREGROUND SKEW STRESS ===")
    print(json.dumps(hw_res["skew_stress"], indent=2))
    print("\n=== SPLIT-SORT f_dyn CROSSOVER (P=6) ===")
    print(json.dumps(hw_res["split_sort_fdyn_speedup"], indent=2))


if __name__ == "__main__":
    main()
