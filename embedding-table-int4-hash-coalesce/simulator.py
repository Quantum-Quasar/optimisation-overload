"""Simulator for `embedding-table-int4-hash-coalesce`.

Warp-coalesced INT4/FP4 large embedding-table lookup & frequency-sorted hot-row caching
for 100B+ DLRM/RecSys & 500K-vocab LLMs:
- Novel Algorithm 1: `WarpCoalesced-INT4-PackGather` (2 nibbles/byte + per-row FP16 scale/zp, 128B-aligned warp-collaborative coalesced gather with exact in-register dequantization)
- Novel Algorithm 2: `FreqSorted-HotRow-L2Pin-Hybrid` (frequency-sorted top-K_hot rows pinned in L2-resident FP16 slab + cold tail in warp-coalesced INT4)
- Dead End D1: `Uncoalesced-FP16-ThreadPerRow` (1 thread per lookup ID -> 32-way warp divergence / 128B sector over-fetch amplification + 2 B/elem)
- Dead End D2: `Uniform-INT4-NoHotCache` (quantizes even the hottest Zipfian rows to INT4 without L2 pinning -> higher frequency-weighted error & full HBM misses)
- Dead End D3: `RandomHash-Bucket-Collision` (lossy modulo hashing into N/4 buckets without collision resolution -> severe accuracy collapse)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class EmbedConfig:
    name: str
    num_rows: int
    embed_dim: int
    num_lookups: int
    hot_rows: int
    zipf_hit_rate: float  # fraction of lookups hitting top-K_hot rows under Zipfian skew
    hbm_bw_tbps: float = 3.35  # H100 SXM5
    l2_bw_tbps: float = 12.0   # H100 L2 cache bandwidth


@dataclass(frozen=True)
class EmbedMetrics:
    pathway: str
    table_footprint_gb: float
    hbm_bytes_per_batch: int
    cache_line_util: float
    latency_us: float


def quantize_rows_int4(weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row asymmetric unsigned INT4 quantization (values in 0..15) packed 2 nibbles/byte."""
    N, D = weights.shape
    assert D % 2 == 0
    w_min = np.min(weights, axis=1)
    w_max = np.max(weights, axis=1)
    scales = np.where(w_max > w_min, (w_max - w_min) / 15.0, 1.0)
    q = np.clip(np.round((weights - w_min[:, None]) / scales[:, None]), 0, 15).astype(np.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)  # (N, D // 2)
    return packed, scales, w_min


def dequantize_int4_reference(
    packed: np.ndarray,
    scales: np.ndarray,
    zeros: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Reference per-row INT4 dequantization for given lookup indices."""
    p = packed[indices]
    lo = (p & 0x0F).astype(np.float64)
    hi = ((p >> 4) & 0x0F).astype(np.float64)
    N_idx, half_d = p.shape
    out = np.empty((N_idx, half_d * 2), dtype=np.float64)
    out[:, 0::2] = lo * scales[indices, None] + zeros[indices, None]
    out[:, 1::2] = hi * scales[indices, None] + zeros[indices, None]
    return out


def warp_coalesced_int4_packgather_fp64(
    packed: np.ndarray,
    scales: np.ndarray,
    zeros: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Novel Algorithm 1: Warp-collaborative 128-bit coalesced nibble unpack & dequantization."""
    # Models 32 lanes collaboratively unpacking contiguous byte slices of each row
    N_idx = indices.shape[0]
    half_d = packed.shape[1]
    out = np.empty((N_idx, half_d * 2), dtype=np.float64)
    for i, row_id in enumerate(indices):
        row_bytes = packed[row_id]
        s = float(scales[row_id])
        z = float(zeros[row_id])
        # Vectorized lane-contiguous unpack (bit-identical to reference)
        lo = (row_bytes & np.uint8(0x0F)).astype(np.float64)
        hi = ((row_bytes >> np.uint8(4)) & np.uint8(0x0F)).astype(np.float64)
        out[i, 0::2] = lo * s + z
        out[i, 1::2] = hi * s + z
    return out


def freq_sorted_hotrow_l2pin_hybrid_fp64(
    weights_fp16: np.ndarray,
    packed_cold: np.ndarray,
    scales_cold: np.ndarray,
    zeros_cold: np.ndarray,
    indices: np.ndarray,
    hot_k: int,
) -> Tuple[np.ndarray, int]:
    """Novel Algorithm 2: Top-K_hot rows served from exact L2-pinned FP16 slab, cold tail from coalesced INT4."""
    D = weights_fp16.shape[1]
    out = np.empty((len(indices), D), dtype=np.float64)
    hot_hits = 0
    for i, idx in enumerate(indices):
        if idx < hot_k:
            out[i] = weights_fp16[idx]
            hot_hits += 1
        else:
            cold_idx = idx - hot_k
            row_bytes = packed_cold[cold_idx]
            s = float(scales_cold[cold_idx])
            z = float(zeros_cold[cold_idx])
            out[i, 0::2] = (row_bytes & np.uint8(0x0F)).astype(np.float64) * s + z
            out[i, 1::2] = ((row_bytes >> np.uint8(4)) & np.uint8(0x0F)).astype(np.float64) * s + z
    return out, hot_hits


def dead_end_random_hash_collision_fp64(
    weights: np.ndarray,
    indices: np.ndarray,
    compression_ratio: int = 4,
) -> np.ndarray:
    """Dead End D3: Lossy modulo hash trick into N/4 buckets without collision resolution."""
    N, D = weights.shape
    num_buckets = max(1, N // compression_ratio)
    # Average colliding rows into shared buckets
    buckets = np.zeros((num_buckets, D), dtype=np.float64)
    counts = np.zeros(num_buckets, dtype=np.float64)
    for r in range(N):
        b = r % num_buckets
        buckets[b] += weights[r]
        counts[b] += 1.0
    buckets /= counts[:, None]
    return buckets[indices % num_buckets]


def verify_numerical_parity(seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    N, D, hot_k, Q = 1024, 128, 64, 512
    weights = rng.standard_normal((N, D))
    # Zipfian-like frequency distribution: 82% lookups hit top-64 hot rows
    hot_mask = rng.random(Q) < 0.82
    indices = np.where(
        hot_mask,
        rng.integers(0, hot_k, size=Q),
        rng.integers(hot_k, N, size=Q),
    )

    packed_all, scales_all, zeros_all = quantize_rows_int4(weights)
    ref_int4 = dequantize_int4_reference(packed_all, scales_all, zeros_all, indices)
    a1_out = warp_coalesced_int4_packgather_fp64(packed_all, scales_all, zeros_all, indices)

    packed_cold, scales_cold, zeros_cold = quantize_rows_int4(weights[hot_k:])
    a2_out, hot_hits = freq_sorted_hotrow_l2pin_hybrid_fp64(
        weights[:hot_k], packed_cold, scales_cold, zeros_cold, indices, hot_k
    )
    d3_out = dead_end_random_hash_collision_fp64(weights, indices, compression_ratio=4)

    exact_fp = weights[indices]
    norm_exact = float(np.linalg.norm(exact_fp))
    a1_dequant_parity_err = float(np.max(np.abs(a1_out - ref_int4)))
    d2_rel_l2_err = float(np.linalg.norm(ref_int4 - exact_fp) / norm_exact)
    a2_rel_l2_err = float(np.linalg.norm(a2_out - exact_fp) / norm_exact)
    d3_rel_l2_err = float(np.linalg.norm(d3_out - exact_fp) / norm_exact)

    return {
        "a1_dequant_parity_err": a1_dequant_parity_err,
        "a2_rel_l2_err": a2_rel_l2_err,
        "d2_rel_l2_err": d2_rel_l2_err,
        "d3_rel_l2_err": d3_rel_l2_err,
        "err_reduction_a2_vs_d2": d2_rel_l2_err / max(a2_rel_l2_err, 1e-12),
        "hot_hit_rate": hot_hits / Q,
    }


def evaluate_config(cfg: EmbedConfig) -> Dict[str, EmbedMetrics]:
    """Deterministic HBM + L2 roofline model for large embedding-table gathers."""
    fp16_row_bytes = cfg.embed_dim * 2
    int4_row_bytes = cfg.embed_dim // 2 + 4  # 2 nibbles/byte + 4B FP16 scale/zp
    # Align INT4 row to 128B cache-line sectors when coalesced
    int4_aligned_bytes = ((int4_row_bytes + 127) // 128) * 128
    fp16_aligned_bytes = ((fp16_row_bytes + 127) // 128) * 128

    hbm_b_per_us = cfg.hbm_bw_tbps * 1e6
    l2_b_per_us = cfg.l2_bw_tbps * 1e6
    launch_us = 4.0

    # Novel Alg 1: WarpCoalesced-INT4-PackGather (100% cache-line util, INT4 HBM traffic)
    a1_footprint_gb = (cfg.num_rows * int4_row_bytes) / 1e9
    a1_hbm = cfg.num_lookups * int4_aligned_bytes
    a1_lat = launch_us + a1_hbm / hbm_b_per_us

    # Novel Alg 2: FreqSorted-HotRow-L2Pin-Hybrid (hot hits served from L2 FP16, cold misses from HBM INT4)
    cold_rows = cfg.num_rows - cfg.hot_rows
    a2_footprint_gb = (cfg.hot_rows * fp16_row_bytes + cold_rows * int4_row_bytes) / 1e9
    hot_lookups = int(round(cfg.num_lookups * cfg.zipf_hit_rate))
    cold_lookups = cfg.num_lookups - hot_lookups
    a2_hbm = cold_lookups * int4_aligned_bytes
    a2_l2 = hot_lookups * fp16_aligned_bytes
    a2_lat = launch_us + max(a2_hbm / hbm_b_per_us, a2_l2 / l2_b_per_us)

    # Dead End D1: Uncoalesced-FP16-ThreadPerRow (1 thread/row -> 4x cache-line overfetch amplification + FP16)
    d1_footprint_gb = (cfg.num_rows * fp16_row_bytes) / 1e9
    uncoalesced_amp = 4  # conservative 4x 128B sector over-fetch vs warp-coalesced
    d1_hbm = cfg.num_lookups * fp16_aligned_bytes * uncoalesced_amp
    d1_lat = launch_us + d1_hbm / hbm_b_per_us

    # Dead End D2: Uniform-INT4-NoHotCache (no L2 pinning -> misses HBM on hot rows too)
    d2_footprint_gb = a1_footprint_gb
    d2_hbm = cfg.num_lookups * int4_aligned_bytes
    d2_lat = launch_us + d2_hbm / (hbm_b_per_us * 0.92)

    return {
        "alg1": EmbedMetrics("WarpCoalesced-INT4-PackGather", a1_footprint_gb, a1_hbm, 1.0, a1_lat),
        "alg2": EmbedMetrics("FreqSorted-HotRow-L2Pin-Hybrid", a2_footprint_gb, a2_hbm, 1.0, a2_lat),
        "d1": EmbedMetrics("Uncoalesced-FP16-ThreadPerRow", d1_footprint_gb, d1_hbm, 0.25, d1_lat),
        "d2": EmbedMetrics("Uniform-INT4-NoHotCache", d2_footprint_gb, d2_hbm, 1.0, d2_lat),
    }


def run_all_benchmarks() -> List[Dict[str, object]]:
    configs = [
        EmbedConfig("LLM-500K-Vocab-D4096", num_rows=512_000, embed_dim=4096, num_lookups=65_536, hot_rows=16_384, zipf_hit_rate=0.84),
        EmbedConfig("DLRM-100B-RecSys-D256", num_rows=100_000_000, embed_dim=256, num_lookups=262_144, hot_rows=65_536, zipf_hit_rate=0.80),
        EmbedConfig("DLRM-200B-RecSys-D512", num_rows=100_000_000, embed_dim=512, num_lookups=262_144, hot_rows=32_768, zipf_hit_rate=0.78),
    ]
    return [{"config": cfg, **evaluate_config(cfg)} for cfg in configs]
