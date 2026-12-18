"""Analytical 10-hour+ video memory, compression, and two-stage query latency roofline model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class LongVideoSpec:
    """10-hour video ingestion specification (default: 10h @ 2 FPS, ColPali 32x32 patches)."""

    duration_sec: int = 36_000          # 10 hours
    fps: float = 2.0                    # 2 FPS -> 72,000 frames
    patches_per_frame: int = 1024       # 32x32 ColPali visual patch grid
    dim_projected: int = 128            # ColPali projected late-interaction dim
    dim_unprojected: int = 512          # Unprojected / high-res patch dim (or 1024 FP16)
    query_tokens: int = 16              # Typical multi-token query length L_q
    dram_bw_gbs: float = 20.0           # Conservative single-channel / effective CPU DRAM BW (GB/s)
    compute_gflops: float = 40.0        # Conservative single-core AVX2/AVX-512 throughput (GFLOP/s)

    @property
    def total_frames(self) -> int:
        return int(round(self.duration_sec * self.fps))

    @property
    def total_patches(self) -> int:
        return self.total_frames * self.patches_per_frame


@dataclass(frozen=True)
class HierVideoConfig:
    """Configuration for 3-tier HierVideo-MUVERA-RaBitQ index."""

    keyframe_ratio: float = 0.05        # 20x temporal shot+OCR compression (3,600 / 72,000)
    fde_dim: int = 2048                 # MUVERA FDE dimensionality
    rabitq_bits: int = 2                # 2-bit RaBitQ quantization for Tier-1 FDE
    rabitq_meta_bytes: int = 16         # Per-vector norm/scale/offset metadata (4x FP32)
    salient_patches: int = 256          # Tier-2 salient patches retained per keyframe
    patch_quant_bytes: int = 1          # INT8 patch quantization (1 B/dim)
    rerank_m: int = 128                 # Stage-2 exact MaxSim rerank pool size
    fixed_overhead_us: float = 500.0    # Query FDE encoding + top-M heap selection (us)


def raw_colpali_index_metrics(spec: LongVideoSpec) -> Dict[str, float]:
    """Exact RAM & brute-force scan latency for unquantized per-frame per-patch ColPali."""
    f = spec.total_frames
    p = spec.patches_per_frame
    total_patches = f * p

    # Raw vector bytes
    bytes_d128_fp32 = total_patches * spec.dim_projected * 4
    bytes_d128_fp16 = total_patches * spec.dim_projected * 2
    bytes_d512_fp32 = total_patches * spec.dim_unprojected * 4
    # Per-patch HNSW graph (M=32 -> ~256 B/node) on top of D=128 FP32
    bytes_d128_fp32_hnsw = bytes_d128_fp32 + total_patches * 256

    # Brute-force MaxSim latency (DRAM bandwidth + compute) for D=128 FP32
    mem_ms = (bytes_d128_fp32 / (spec.dram_bw_gbs * 1e9)) * 1e3
    flops = total_patches * spec.query_tokens * 2 * spec.dim_projected
    cmp_ms = (flops / (spec.compute_gflops * 1e9)) * 1e3

    return {
        "total_frames": float(f),
        "total_patches": float(total_patches),
        "ram_d128_fp32_gb": bytes_d128_fp32 / 1e9,
        "ram_d128_fp16_gb": bytes_d128_fp16 / 1e9,
        "ram_d512_fp32_gb": bytes_d512_fp32 / 1e9,
        "ram_d128_fp32_hnsw_gb": bytes_d128_fp32_hnsw / 1e9,
        "scan_latency_ms": mem_ms + cmp_ms,
        "bytes_d128_fp32": float(bytes_d128_fp32),
        "bytes_d128_fp16": float(bytes_d128_fp16),
        "bytes_d512_fp32": float(bytes_d512_fp32),
    }


def hier_video_index_metrics(
    spec: LongVideoSpec,
    cfg: HierVideoConfig,
    keyframes_override: int | None = None,
) -> Dict[str, float]:
    """Exact RAM, compression ratios, and two-stage query latency for HierVideo-MUVERA-RaBitQ."""
    raw = raw_colpali_index_metrics(spec)
    k_kf = keyframes_override if keyframes_override is not None else int(round(spec.total_frames * cfg.keyframe_ratio))

    # Tier 1: RaBitQ-quantized MUVERA FDE in L3-resident RAM
    bytes_per_fde = (cfg.fde_dim * cfg.rabitq_bits) // 8 + cfg.rabitq_meta_bytes
    tier1_bytes = k_kf * bytes_per_fde

    # Tier 2: Compact INT8 salient patches per keyframe (for exact MaxSim reranking)
    bytes_per_patch = spec.dim_projected * cfg.patch_quant_bytes
    tier2_bytes = k_kf * cfg.salient_patches * bytes_per_patch

    # Full-patch INT8 variant (all 1024 patches retained, zero spatial pruning)
    tier2_full_patch_bytes = k_kf * spec.patches_per_frame * bytes_per_patch

    total_bytes = tier1_bytes + tier2_bytes
    total_full_patch_bytes = tier1_bytes + tier2_full_patch_bytes

    # Two-stage roofline latency (microseconds -> milliseconds)
    bw_b_per_us = spec.dram_bw_gbs * 1e3          # 20 GB/s = 20,000 B/us
    ops_per_us = spec.compute_gflops * 1e3        # 40 GFLOP/s = 40,000 ops/us

    stage1_mem_us = tier1_bytes / bw_b_per_us
    stage1_cmp_us = (k_kf * cfg.fde_dim * 2) / ops_per_us
    stage2_bytes = cfg.rerank_m * cfg.salient_patches * bytes_per_patch
    stage2_mem_us = stage2_bytes / bw_b_per_us
    stage2_cmp_us = (cfg.rerank_m * spec.query_tokens * cfg.salient_patches * 2 * spec.dim_projected) / ops_per_us

    total_latency_us = stage1_mem_us + stage1_cmp_us + stage2_mem_us + stage2_cmp_us + cfg.fixed_overhead_us

    return {
        "keyframes": float(k_kf),
        "bytes_per_fde": float(bytes_per_fde),
        "tier1_ram_mb": tier1_bytes / 1e6,
        "tier2_ram_mb": tier2_bytes / 1e6,
        "total_ram_mb": total_bytes / 1e6,
        "total_full_patch_ram_mb": total_full_patch_bytes / 1e6,
        "compression_vs_d128_fp32": raw["bytes_d128_fp32"] / total_bytes,
        "compression_vs_d128_fp16": raw["bytes_d128_fp16"] / total_bytes,
        "compression_vs_d512_fp32": raw["bytes_d512_fp32"] / total_bytes,
        "compression_full_patch_vs_d128_fp32": raw["bytes_d128_fp32"] / total_full_patch_bytes,
        "stage1_latency_ms": (stage1_mem_us + stage1_cmp_us) / 1e3,
        "stage2_latency_ms": (stage2_mem_us + stage2_cmp_us) / 1e3,
        "total_latency_ms": total_latency_us / 1e3,
    }


def nyquist_miss_rate_analytical(needle_duration_sec: float, sample_fps: float) -> float:
    """Exact theoretical miss probability for uniform sampling of a brief needle event.

    For a needle of duration `d` arriving uniformly at random within a sampling period
    `dt = 1 / fps`, the probability that NO sample lands inside `[t0, t0 + d]` is
    `max(0.0, 1.0 - d / dt)`.
    """
    dt = 1.0 / sample_fps
    if needle_duration_sec >= dt:
        return 0.0
    return 1.0 - (needle_duration_sec / dt)
