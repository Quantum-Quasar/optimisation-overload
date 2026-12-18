"""
Hardware Roofline, HBM Bandwidth, Radix-Sort Caching, and GPU SM Tile-Scheduling
Simulator for Production-Scale (2M-10M splats, 1080p/4K) Dynamic 4DGS vs
Neural Radiance Caches (NRC).

Models:
  - RTX 4090 (128 SMs, 1,008 GB/s HBM/GDDR6X, 82.6 FP32 TFLOPS)
  - H100-SXM5 (132 SMs, 3,350 GB/s HBM3, 67.0 FP32 TFLOPS / 989 FP16 TC TFLOPS)
Deterministic list-scheduling SM makespan simulator (no wall-clock noise).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import heapq
import math
import numpy as np


@dataclass(frozen=True)
class GPUProfile:
    name: str
    num_sms: int
    hbm_bw_gbps: float       # GB/s
    fp32_tflops: float       # FP32 TFLOPS
    fp16_tc_tflops: float    # Tensor Core FP16 TFLOPS (used by NRC MLP)
    l2_cache_mb: float       # MB
    warp_size: int = 32


RTX_4090 = GPUProfile(
    name="RTX-4090",
    num_sms=128,
    hbm_bw_gbps=1008.0,
    fp32_tflops=82.6,
    fp16_tc_tflops=330.0,
    l2_cache_mb=72.0,
)

H100_SXM5 = GPUProfile(
    name="H100-SXM5",
    num_sms=132,
    hbm_bw_gbps=3350.0,
    fp32_tflops=67.0,
    fp16_tc_tflops=989.0,
    l2_cache_mb=50.0,
)


@dataclass(frozen=True)
class Workload4DGS:
    name: str
    n_splats: int               # Total 4D Gaussians (2M - 10M)
    width: int
    height: int
    tile_size: int              # 16x16
    avg_tiles_per_splat: float  # K_tiles (typically 3.5 - 5.0)
    dynamic_frac: float         # Fraction of splats moving/evolving per frame
    temporal_active_frac: float # Fraction with temporal Gaussian > 1/255 at frame t
    fg_skew_ratio: float        # Ratio of heaviest foreground tile to median tile
    fg_hotspot_tiles: int       # Number of dense foreground hotspot tiles (< num_sms)
    sh_deg_dist: Tuple[float, float, float, float]
    far_bg_static_frac: float   # Fraction of splats eligible for far-field NRC offload
    keyframe_interval: int = 16 # Frames between static sort-cache refreshes
    early_exit_eval_frac: float = 0.34


WORKLOADS: List[Workload4DGS] = [
    Workload4DGS(
        name="1080p_2M_indoor_balanced",
        n_splats=2_000_000,
        width=1920,
        height=1080,
        tile_size=16,
        avg_tiles_per_splat=3.5,
        dynamic_frac=0.18,
        temporal_active_frac=0.82,
        fg_skew_ratio=120.0,
        fg_hotspot_tiles=16,
        sh_deg_dist=(0.56, 0.24, 0.13, 0.07),
        far_bg_static_frac=0.38,
    ),
    Workload4DGS(
        name="1080p_5M_fg_skew100x",
        n_splats=5_000_000,
        width=1920,
        height=1080,
        tile_size=16,
        avg_tiles_per_splat=4.2,
        dynamic_frac=0.15,
        temporal_active_frac=0.78,
        fg_skew_ratio=450.0,   # Localized close-up hair/foliage hotspot (>100x skew)
        fg_hotspot_tiles=12,   # Concentrated on 12 tiles << 128 SMs -> severe tail stall!
        sh_deg_dist=(0.60, 0.22, 0.12, 0.06),
        far_bg_static_frac=0.52,
    ),
    Workload4DGS(
        name="4K_10M_outdoor_pan",
        n_splats=10_000_000,
        width=3840,
        height=2160,
        tile_size=16,
        avg_tiles_per_splat=4.8,
        dynamic_frac=0.12,
        temporal_active_frac=0.74,
        fg_skew_ratio=600.0,
        fg_hotspot_tiles=20,
        sh_deg_dist=(0.64, 0.20, 0.11, 0.05),
        far_bg_static_frac=0.60,
    ),
    Workload4DGS(
        name="1080p_4M_high_motion",
        n_splats=4_000_000,
        width=1920,
        height=1080,
        tile_size=16,
        avg_tiles_per_splat=4.0,
        dynamic_frac=0.45,
        temporal_active_frac=0.88,
        fg_skew_ratio=280.0,
        fg_hotspot_tiles=18,
        sh_deg_dist=(0.50, 0.25, 0.15, 0.10),
        far_bg_static_frac=0.25,
    ),
]


def generate_tile_load_distribution(
    wl: Workload4DGS,
    eval_frac: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically generate per-tile splat loads matching the workload's
    total tile-splat pairs M and localized foreground depth-complexity skew.
    """
    rng = np.random.default_rng(seed)
    nx = (wl.width + wl.tile_size - 1) // wl.tile_size
    ny = (wl.height + wl.tile_size - 1) // wl.tile_size
    n_tiles = nx * ny

    n_fg_tiles = max(1, min(wl.fg_hotspot_tiles, n_tiles - 1))
    n_bg_tiles = n_tiles - n_fg_tiles

    bg_w = rng.lognormal(mean=0.0, sigma=0.25, size=n_bg_tiles)
    med_bg = float(np.median(bg_w))

    # Localized foreground hotspot tiles peaking at fg_skew_ratio * med_bg
    ramp = np.linspace(0.45, 1.0, n_fg_tiles)
    fg_w = med_bg * wl.fg_skew_ratio * (ramp ** 1.2)

    weights = np.concatenate([bg_w, fg_w])
    total_pairs = wl.n_splats * wl.avg_tiles_per_splat * eval_frac
    loads = np.maximum(1, np.round(weights / np.sum(weights) * total_pairs).astype(np.int64))
    return loads


def simulate_sm_makespan(
    tile_loads: np.ndarray,
    num_sms: int,
    chunk_cap: int = 0,
    reduction_overhead_per_chunk: float = 12.0,
) -> Dict[str, float]:
    """Deterministic LPT list-scheduling simulation across `num_sms` GPU SMs.

    When `chunk_cap > 0`, any tile with load L > chunk_cap is split into
    B = ceil(L / chunk_cap) depth chunks of size <= chunk_cap, plus a small
    associative Porter-Duff merge cost `reduction_overhead_per_chunk * (B - 1)`.
    """
    work_items: List[float] = []
    extra_merge_work = 0.0
    split_tiles = 0

    for load in tile_loads:
        l_val = float(load)
        if chunk_cap > 0 and l_val > chunk_cap:
            n_chunks = int(math.ceil(l_val / chunk_cap))
            per_chunk = l_val / n_chunks
            work_items.extend([per_chunk] * n_chunks)
            extra_merge_work += reduction_overhead_per_chunk * (n_chunks - 1)
            split_tiles += 1
        else:
            work_items.append(l_val)

    work_items.sort(reverse=True)
    heap: List[Tuple[float, int]] = [(0.0, i) for i in range(num_sms)]
    heapq.heapify(heap)
    for w in work_items:
        cur, sm_id = heapq.heappop(heap)
        heapq.heappush(heap, (cur + w, sm_id))

    sm_loads = [h[0] for h in heap]
    makespan = max(sm_loads) + (extra_merge_work / num_sms)
    total_work = float(np.sum(tile_loads)) + extra_merge_work
    ideal_makespan = total_work / num_sms
    mean_sm_util = ideal_makespan / makespan if makespan > 0 else 1.0
    imbalance_ratio = makespan / ideal_makespan if ideal_makespan > 0 else 1.0

    return {
        "makespan_splats": float(makespan),
        "ideal_makespan_splats": float(ideal_makespan),
        "mean_sm_util": float(mean_sm_util),
        "imbalance_ratio": float(imbalance_ratio),
        "max_tile_load": float(np.max(tile_loads)),
        "num_work_items": float(len(work_items)),
        "split_tiles": float(split_tiles),
    }


def compute_hbm_and_fps(
    wl: Workload4DGS,
    gpu: GPUProfile,
    method: str,
    chunk_cap: int = 512,
) -> Dict[str, float]:
    """Compute exact per-frame HBM traffic breakdown (GB), SM tile-scheduling
    makespan, and roofline FPS for a given method on `gpu`.
    """
    n = wl.n_splats
    n_pixels = wl.width * wl.height

    if method == "pure_nrc":
        samples_per_px = 32
        total_samples = n_pixels * samples_per_px
        hash_bytes_per_sample = 64.0 * 0.40
        fb_bytes = n_pixels * 12.0
        total_hbm_gb = (total_samples * hash_bytes_per_sample + fb_bytes) / 1e9
        t_hbm_ms = (total_hbm_gb / gpu.hbm_bw_gbps) * 1e3
        total_flops = total_samples * 24_576.0
        t_comp_ms = (total_flops / (gpu.fp16_tc_tflops * 1e12 * 0.55)) * 1e3
        frame_ms = max(t_hbm_ms, t_comp_ms)
        return {
            "method": method,
            "sort_hbm_gb": 0.0,
            "geom_sh_hbm_gb": total_hbm_gb,
            "raster_hbm_gb": 0.0,
            "total_hbm_gb": total_hbm_gb,
            "t_hbm_ms": t_hbm_ms,
            "t_comp_ms": t_comp_ms,
            "frame_ms": frame_ms,
            "fps": 1000.0 / frame_ms,
            "imbalance_ratio": 1.15,
            "mean_sm_util": 0.87,
        }

    geom_fp32_b = 44.0
    geom_fp16_b = 24.0
    sh_fp32_b = 192.0
    d0, d1, d2, d3 = wl.sh_deg_dist
    sh_adapt_b = d0 * 6.0 + d1 * 12.0 + d2 * 36.0 + d3 * 60.0

    kv_bytes = 12.0
    radix_passes = 6

    use_split_sort = method in ("spatiotemp_tile4dgs", "hybrid_4dgs_nrc", "uniform_sh3_only", "unsplit_tiles_only")
    use_temporal_prune = method in ("spatiotemp_tile4dgs", "hybrid_4dgs_nrc", "unsplit_tiles_only")
    use_adaptive_sh = method in ("spatiotemp_tile4dgs", "hybrid_4dgs_nrc", "unsplit_tiles_only")
    use_early_exit = method in ("spatiotemp_tile4dgs", "hybrid_4dgs_nrc", "uniform_sh3_only", "unsplit_tiles_only")
    use_tile_split = method in ("spatiotemp_tile4dgs", "hybrid_4dgs_nrc", "uniform_sh3_only")
    use_nrc_bg = method == "hybrid_4dgs_nrc"

    active_n = n * (wl.temporal_active_frac if use_temporal_prune else 1.0)
    if use_nrc_bg:
        active_n = active_n * (1.0 - wl.far_bg_static_frac)

    m_pairs = active_n * wl.avg_tiles_per_splat

    geom_b = geom_fp16_b if use_adaptive_sh else geom_fp32_b
    sh_b = sh_adapt_b if use_adaptive_sh else sh_fp32_b
    proj_write_b = 24.0 if use_adaptive_sh else 32.0
    geom_sh_hbm_gb = (active_n * (geom_b + sh_b + proj_write_b)) / 1e9

    if use_split_sort:
        m_dyn = m_pairs * wl.dynamic_frac
        m_stat = m_pairs * (1.0 - wl.dynamic_frac)
        sort_pairs_rw = (
            2.0 * radix_passes * m_dyn
            + (2.0 * radix_passes * m_stat) / float(wl.keyframe_interval)
            + 2.0 * (m_stat + m_dyn)
        )
    else:
        sort_pairs_rw = 2.0 * radix_passes * m_pairs
    sort_hbm_gb = (sort_pairs_rw * kv_bytes) / 1e9

    eval_frac = wl.early_exit_eval_frac if use_early_exit else 1.0
    m_eval = m_pairs * eval_frac
    raster_fetch_b = (proj_write_b * 0.50) + 4.0
    fb_write_b = n_pixels * 12.0
    raster_hbm_gb = (m_eval * raster_fetch_b + fb_write_b) / 1e9

    nrc_extra_hbm_gb = 0.0
    nrc_extra_comp_ms = 0.0
    if use_nrc_bg:
        nrc_extra_hbm_gb = (n_pixels * 32.0) / 1e9
        nrc_extra_comp_ms = (n_pixels * 16_384.0) / (gpu.fp16_tc_tflops * 1e12 * 0.65) * 1e3

    total_hbm_gb = geom_sh_hbm_gb + sort_hbm_gb + raster_hbm_gb + nrc_extra_hbm_gb

    scale_factor = (active_n / float(n)) * eval_frac
    tile_loads = generate_tile_load_distribution(wl, eval_frac=scale_factor, seed=42)
    sched = simulate_sm_makespan(
        tile_loads,
        num_sms=gpu.num_sms,
        chunk_cap=chunk_cap if use_tile_split else 0,
    )

    t_non_raster_hbm_ms = ((geom_sh_hbm_gb + sort_hbm_gb + nrc_extra_hbm_gb) / gpu.hbm_bw_gbps) * 1e3
    t_raster_hbm_ideal_ms = (raster_hbm_gb / gpu.hbm_bw_gbps) * 1e3

    # Realistic per-tile-splat raster cost: 256 px * 40 effective FP32 ops (expf + conic + blend + warp sync)
    flops_per_tile_splat = 256.0 * 40.0
    sm_fp32_gflops = (gpu.fp32_tflops * 1e3) / gpu.num_sms
    t_raster_comp_ms = (sched["makespan_splats"] * flops_per_tile_splat) / (sm_fp32_gflops * 1e9) * 1e3

    t_raster_hbm_ms = t_raster_hbm_ideal_ms * (1.0 + 0.50 * (sched["imbalance_ratio"] - 1.0))
    t_raster_ms = max(t_raster_hbm_ms, t_raster_comp_ms)
    frame_ms = t_non_raster_hbm_ms + t_raster_ms + nrc_extra_comp_ms

    return {
        "method": method,
        "sort_hbm_gb": float(sort_hbm_gb),
        "geom_sh_hbm_gb": float(geom_sh_hbm_gb),
        "raster_hbm_gb": float(raster_hbm_gb + nrc_extra_hbm_gb),
        "total_hbm_gb": float(total_hbm_gb),
        "t_non_raster_hbm_ms": float(t_non_raster_hbm_ms),
        "t_raster_ms": float(t_raster_ms),
        "frame_ms": float(frame_ms),
        "fps": float(1000.0 / frame_ms),
        "imbalance_ratio": float(sched["imbalance_ratio"]),
        "mean_sm_util": float(sched["mean_sm_util"]),
        "makespan_splats": float(sched["makespan_splats"]),
        "max_tile_load": float(sched["max_tile_load"]),
    }
