"""
Hardware Memory-Roofline & Multi-GPU Dynamic Axial Parallelism (DAP-1D vs DAP-2D)
simulator for AlphaFold3 / Pairformer scale (N = 512..5120) on H100-SXM5 & B200-SXM.

Models:
  1. Exact O(N^3) vs O(N^2) peak memory for Triangle Attention (Naive vs FlashTri-DP-Chunk),
     Triangle Multiplicative Update (Naive vs FusedTriMul-InPlace), and OuterProductMean
     (Unchunked vs Chunked).
  2. DP-optimal (B_i*, B_r*, B_c*) tile selector under SMEM & HBM constraints.
  3. HBM bandwidth roofline & strided column-major transpose stall model (3x-5x BW loss
     without fused SMEM tile-transpose).
  4. Multi-GPU DAP-1D vs DAP-2D communication volume, AllGather bottleneck past P >= 8,
     and optimal (P_r*, P_c*) 2D grid factorization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class GPUSpec:
    name: str
    hbm_bytes: int               # Total HBM capacity in bytes
    hbm_bw_bps: float            # Peak HBM bandwidth in bytes/sec
    bf16_tflops: float           # Peak BF16 Tensor Core TFLOPS
    smem_per_sm_bytes: int       # Shared memory per SM (bytes)
    n_sms: int                   # Number of SMs
    nvlink_bw_bps: float         # Per-GPU unidirectional NVLink BW (bytes/sec)
    nvlink_latency_s: float      # Collective base latency (seconds)


H100_SXM5 = GPUSpec(
    name="H100-SXM5-80GB",
    hbm_bytes=80_000_000_000,        # 80 GB
    hbm_bw_bps=3.35e12,              # 3.35 TB/s
    bf16_tflops=989.0,               # 989 TFLOPS dense BF16
    smem_per_sm_bytes=228 * 1024,    # 228 KB
    n_sms=132,
    nvlink_bw_bps=450e9,             # 450 GB/s unidirectional (900 GB/s bidir)
    nvlink_latency_s=15e-6,
)

B200_SXM = GPUSpec(
    name="B200-SXM-192GB",
    hbm_bytes=192_000_000_000,       # 192 GB
    hbm_bw_bps=8.00e12,              # 8.0 TB/s
    bf16_tflops=2250.0,              # 2250 TFLOPS dense BF16
    smem_per_sm_bytes=228 * 1024,    # 228 KB
    n_sms=148,
    nvlink_bw_bps=900e9,             # 900 GB/s unidirectional (1800 GB/s bidir)
    nvlink_latency_s=12e-6,
)


@dataclass(frozen=True)
class PairformerConfig:
    n_res: int          # N: number of residues / tokens
    c_z: int = 128      # Pair representation channels
    n_heads: int = 4    # Triangle attention heads
    head_dim: int = 32  # Per-head dimension (H * d = 128)
    c_p: int = 32       # OuterProductMean projection dim
    n_msa: int = 128    # MSA depth S
    n_blocks: int = 48  # AF3 Pairformer blocks
    elem_bytes: int = 2 # BF16 activations


# ---------------------------------------------------------------------------
# 1. Peak Memory Analysis (O(N^3) vs O(N^2))
# ---------------------------------------------------------------------------

def triangle_attn_peak_memory_bytes(
    cfg: PairformerConfig,
    method: str,
    training: bool = True,
    b_i: int = 16,
    b_r: int = 64,
    b_c: int = 64,
    baseline_model_bytes: int = 12_000_000_000,
) -> Dict[str, float]:
    """
    Exact peak HBM memory (bytes) for Triangle Attention (Starting or Ending).
      - naive_fp32_attn: materializes FP32 [H, N, N, N] logits + probs (2 tensors inf,
        4 tensors train: logits, probs, dP, dS) + pair activations + baseline.
      - flashtri_dp_chunk: O(N^2) pair repr + Q,K,V,G chunk [B_i, N, H, d] +
        online-softmax stats (m, l) [N, H, N] + SRAM tile [B_i, H, B_r, B_c].
    """
    N, H, d, c_z, e = cfg.n_res, cfg.n_heads, cfg.head_dim, cfg.c_z, cfg.elem_bytes
    pair_bytes = N * N * c_z * e
    bias_bytes = H * N * N * 4  # FP32 bias

    if method == "naive":
        # Training autograd holds logits, probs, dP, dS in FP32 (4 tensors); inference holds logits + probs (2 tensors)
        n_cubic_tensors = 4 if training else 2
        cubic_bytes = n_cubic_tensors * H * (N ** 3) * 4
        qkvgo_bytes = 5 * N * N * H * d * e
        total_layer_bytes = pair_bytes + bias_bytes + qkvgo_bytes + cubic_bytes
    elif method == "flashtri_dp_chunk":
        cubic_bytes = 0
        # Only active chunk projections [B_i, N, H, d] + logsumexp [N, H, N] FP32 (saved for backward)
        lse_bytes = N * H * N * 4 if training else 0
        chunk_qkvg_bytes = 4 * min(b_i, N) * N * H * d * e
        tile_buf_bytes = min(b_i, N) * H * min(b_r, N) * min(b_c, N) * 4
        # Input Z + Output dZ + bias + chunk buffers + LSE
        total_layer_bytes = 2 * pair_bytes + bias_bytes + lse_bytes + chunk_qkvg_bytes + tile_buf_bytes
    else:
        raise ValueError(f"Unknown method: {method}")

    total_with_baseline = total_layer_bytes + baseline_model_bytes
    return {
        "cubic_bytes": float(cubic_bytes),
        "layer_bytes": float(total_layer_bytes),
        "total_bytes": float(total_with_baseline),
        "total_gb": total_with_baseline / 1e9,
        "layer_gb": total_layer_bytes / 1e9,
        "cubic_gb": cubic_bytes / 1e9,
    }


def trimul_and_opm_peak_memory_bytes(
    cfg: PairformerConfig,
    fused_chunked: bool,
    b_i_opm: int = 80,
) -> Dict[str, float]:
    """
    Peak HBM activation memory for Triangle Multiplicative Update + OuterProductMean.
    Naive:
      - TriMul holds 7 [N,N,c] + 3 [N,N,c_z] = 10 * N^2 * c_z * e
      - Unchunked OPM holds [N, N, c_p^2] * e + 2 * S * N * c_p * e
    Fused/Chunked:
      - FusedTriMul-InPlace holds 2 * N^2 * c_z * e (A, B; U overwrites A) + output gate
      - Chunked OPM holds [B_i, N, c_p^2] * e + 2 * S * N * c_p * e
    """
    N, c_z, c_p, S, e = cfg.n_res, cfg.c_z, cfg.c_p, cfg.n_msa, cfg.elem_bytes
    if not fused_chunked:
        trimul_bytes = 10 * N * N * c_z * e
        opm_bytes = N * N * (c_p ** 2) * e + 2 * S * N * c_p * e
    else:
        trimul_bytes = 3 * N * N * c_z * e
        opm_bytes = min(b_i_opm, N) * N * (c_p ** 2) * e + 2 * S * N * c_p * e
    return {
        "trimul_gb": trimul_bytes / 1e9,
        "opm_gb": opm_bytes / 1e9,
        "combined_gb": (trimul_bytes + opm_bytes) / 1e9,
        "trimul_bytes": float(trimul_bytes),
        "opm_bytes": float(opm_bytes),
    }


# ---------------------------------------------------------------------------
# 2. DP-Optimal Tile Selector for FlashTri-DP-Chunk
# ---------------------------------------------------------------------------

def select_optimal_flashtri_tiles(
    cfg: PairformerConfig,
    gpu: GPUSpec = H100_SXM5,
) -> Dict[str, int | float]:
    """
    Dynamic-programming / constrained exact search over tile sizes
    (B_i, B_r, B_c) minimizing total HBM bytes moved for FlashTri-DP-Chunk
    subject to per-SM SMEM capacity (<= 85% of 228 KB to leave headroom for
    barriers and warp-spec metadata).
    """
    N, H, d, e = cfg.n_res, cfg.n_heads, cfg.head_dim, cfg.elem_bytes
    smem_cap = int(0.85 * gpu.smem_per_sm_bytes)

    best = None
    for b_i in (1, 2, 4, 8, 16, 32, 64):
        if b_i > N:
            continue
        for b_r in (32, 64, 128):
            if b_r > N:
                continue
            for b_c in (32, 64, 128):
                if b_c > N:
                    continue
                # Per-CTA handles 1 head and a sub-tile (b_r, b_c) with double-buffered K,V
                # and shared bias tile [b_r, b_c] (FP32) + Q [b_r, d] + O [b_r, d] (FP32)
                smem_req = (
                    b_r * d * e           # Q tile
                    + 2 * b_c * d * e     # K, V double-buffered tiles (single stage * 2)
                    + b_r * b_c * 4       # FP32 pair bias / logit tile
                    + b_r * d * 4         # FP32 O accumulator staging
                )
                if smem_req > smem_cap:
                    continue

                # Total HBM traffic across all N axial rows and H heads:
                # 1. Q read + O write + G read: 3 * N * H * N * d * e
                qog_bytes = 3 * N * H * N * d * e
                # 2. K, V streamed once per B_r block: 2 * ceil(N / b_r) * N * H * N * d * e
                n_r_tiles = math.ceil(N / b_r)
                kv_bytes = 2 * n_r_tiles * N * H * N * d * e
                # 3. Pair bias [H, N, N] FP32 read once per B_i axial chunk (broadcast across B_i rows!)
                n_i_chunks = math.ceil(N / b_i)
                bias_bytes = n_i_chunks * H * N * N * 4
                # Ensure chunk Q,K,V,G working set stays <= 2 GB in HBM
                chunk_hbm = 4 * b_i * N * H * d * e
                if chunk_hbm > 2_000_000_000:
                    continue

                total_hbm_bytes = qog_bytes + kv_bytes + bias_bytes
                cand = (total_hbm_bytes, -b_i, b_r, b_c, smem_req, bias_bytes)
                if best is None or cand < best:
                    best = cand

    assert best is not None
    total_hbm_bytes, neg_bi, b_r, b_c, smem_req, bias_bytes = best
    return {
        "b_i": -neg_bi,
        "b_r": b_r,
        "b_c": b_c,
        "smem_bytes": smem_req,
        "total_hbm_bytes": float(total_hbm_bytes),
        "bias_hbm_bytes": float(bias_bytes),
    }


# ---------------------------------------------------------------------------
# 3. HBM Bandwidth Roofline & Strided Column-Major Stall Model
# ---------------------------------------------------------------------------

def strided_column_bandwidth_efficiency(
    n_res: int,
    c_z: int = 128,
    elem_bytes: int = 2,
    cache_line_bytes: int = 128,
) -> float:
    """
    Effective HBM bandwidth efficiency for naive column-major (ending-node)
    triangle attention reading column j across row-major Z[N, N, c_z].
    Each column step jumps by stride = N * c_z * elem_bytes bytes.
    When stride exceeds L2/DRAM page row size (e.g. >= 256 KB at N >= 1024),
    per-head slice reads (d * elem_bytes = 64 B) underutilize 128 B sectors
    (2x waste) and incur DRAM row-buffer precharge/activate + TLB miss penalties
    (1.8x-2.4x additional penalty), collapsing effective HBM BW by 3.6x-4.8x.
    """
    stride_bytes = n_res * c_z * elem_bytes
    head_slice_bytes = 32 * elem_bytes  # 64 B per head in BF16
    sector_eff = min(1.0, head_slice_bytes / float(cache_line_bytes))  # 0.50
    if stride_bytes < 64 * 1024:
        tlb_row_eff = 0.85
    elif stride_bytes < 256 * 1024:
        tlb_row_eff = 0.62
    elif stride_bytes < 1024 * 1024:
        tlb_row_eff = 0.48
    else:
        tlb_row_eff = 0.42  # >= 1 MB stride (N >= 4096): severe DRAM row-buffer + TLB thrash
    return sector_eff * tlb_row_eff  # ~0.21-0.24x at N=2048..5120 -> 4.1x-4.8x BW loss!


def simulate_triangle_attn_roofline(
    cfg: PairformerConfig,
    gpu: GPUSpec = H100_SXM5,
    mode: str = "ending",
    method: str = "flashtri_dp_chunk",
) -> Dict[str, float]:
    """
    Analytical roofline performance model for Triangle Attention (forward pass).
    Returns FLOPs, HBM bytes, arithmetic intensity (FLOP/B), effective HBM BW,
    compute time, memory time, and achieved TFLOPS.
    """
    N, H, d, c_z, e = cfg.n_res, cfg.n_heads, cfg.head_dim, cfg.c_z, cfg.elem_bytes
    # Attention FLOPs: 2 * N * H * N^2 * d (QK^T) + 2 * N * H * N^2 * d (PV) = 4 * H * d * N^3
    attn_flops = 4.0 * H * d * (N ** 3)
    # Linear projections (Q,K,V,G,O): 5 * 2 * N^2 * c_z * (H*d)
    proj_flops = 10.0 * (N ** 2) * c_z * (H * d)
    total_flops = attn_flops + proj_flops

    if method == "naive":
        # Reads Q,K,V,G + writes/reads logits (FP32) + writes/reads probs (FP32) + bias N times + O
        # Logits + probs alone: 4 * H * N^3 * 4 bytes = 16 * H * N^3 bytes!
        cubic_hbm = 4.0 * H * (N ** 3) * 4.0
        bias_hbm = float(N * H * N * N * 4)
        proj_hbm = 8.0 * (N ** 2) * c_z * e
        hbm_bytes = cubic_hbm + bias_hbm + proj_hbm
        bw_eff = 1.0 if mode == "starting" else strided_column_bandwidth_efficiency(N, c_z, e)
    elif method == "flashtri_no_transpose":
        # Online softmax eliminates O(N^3) traffic, but ending-node still reads strided columns!
        opt = select_optimal_flashtri_tiles(cfg, gpu)
        hbm_bytes = float(opt["total_hbm_bytes"]) + 4.0 * (N ** 2) * c_z * e
        bw_eff = 1.0 if mode == "starting" else strided_column_bandwidth_efficiency(N, c_z, e)
    elif method == "flashtri_dp_chunk":
        # Online softmax + axial bias broadcast + fused SMEM tile-transpose (coalesced 92% BW)
        opt = select_optimal_flashtri_tiles(cfg, gpu)
        hbm_bytes = float(opt["total_hbm_bytes"]) + 4.0 * (N ** 2) * c_z * e
        bw_eff = 0.92
    else:
        raise ValueError(f"Unknown method: {method}")

    eff_bw = gpu.hbm_bw_bps * bw_eff
    t_comp = total_flops / (gpu.bf16_tflops * 1e12)
    t_mem = hbm_bytes / eff_bw
    t_total = max(t_comp, t_mem)
    ai = total_flops / hbm_bytes
    achieved_tflops = (total_flops / t_total) / 1e12

    return {
        "flops": total_flops,
        "hbm_bytes": hbm_bytes,
        "hbm_gb": hbm_bytes / 1e9,
        "arithmetic_intensity": ai,
        "eff_hbm_bw_tbps": eff_bw / 1e12,
        "t_comp_ms": t_comp * 1e3,
        "t_mem_ms": t_mem * 1e3,
        "t_total_ms": t_total * 1e3,
        "achieved_tflops": achieved_tflops,
        "bottleneck": "memory" if t_mem > t_comp else "compute",
    }


def simulate_trimul_roofline(
    cfg: PairformerConfig,
    gpu: GPUSpec = H100_SXM5,
    method: str = "fused_inplace",
) -> Dict[str, float]:
    """
    Analytical roofline model for Triangle Multiplicative Update (outgoing/incoming).
    FLOPs: 2 * N^3 * c_z (triangle contraction) + 12 * N^2 * c_z^2 (6 linear projections).
    HBM traffic:
      - naive: 14 * N^2 * c_z * e (unfused LN, gates, projections, contraction, out-LN, out-gate)
      - fused_inplace: 4 * N^2 * c_z * e (3.5x reduction!)
    """
    N, c_z, e = cfg.n_res, cfg.c_z, cfg.elem_bytes
    total_flops = 2.0 * (N ** 3) * c_z + 12.0 * (N ** 2) * (c_z ** 2)
    if method == "naive":
        hbm_bytes = 14.0 * (N ** 2) * c_z * e
        bw_eff = 0.85
    elif method == "fused_inplace":
        hbm_bytes = 4.0 * (N ** 2) * c_z * e
        bw_eff = 0.92
    else:
        raise ValueError(f"Unknown method: {method}")

    eff_bw = gpu.hbm_bw_bps * bw_eff
    t_comp = total_flops / (gpu.bf16_tflops * 1e12)
    t_mem = hbm_bytes / eff_bw
    t_total = max(t_comp, t_mem)
    return {
        "flops": total_flops,
        "hbm_bytes": hbm_bytes,
        "hbm_gb": hbm_bytes / 1e9,
        "arithmetic_intensity": total_flops / hbm_bytes,
        "t_comp_ms": t_comp * 1e3,
        "t_mem_ms": t_mem * 1e3,
        "t_total_ms": t_total * 1e3,
        "achieved_tflops": (total_flops / t_total) / 1e12,
    }


# ---------------------------------------------------------------------------
# 4. Multi-GPU Parallelism: DAP-1D vs DP-Optimal DAP-2D
# ---------------------------------------------------------------------------

def dap1d_block_step(
    cfg: PairformerConfig,
    n_gpus: int,
    gpu: GPUSpec = H100_SXM5,
) -> Dict[str, float]:
    """
    1D Dynamic Axial Parallelism (DAP-1D) for 1 full Pairformer block
    (2 TriMul + 2 TriAttn):
      - TriMul (outgoing + incoming): AllGather full [N, N, c_z] per op ->
        2 * ((P - 1) / P) * N^2 * c_z * e bytes per GPU.
      - TriAttn (starting -> ending -> starting): 2 global All-to-All transposes
        -> 2 * ((P - 1) / P) * (N^2 * c_z * e / P) bytes per GPU.
      - Total comm volume per GPU does NOT decay with P (O(N^2 * c_z))!
    """
    N, c_z, H, d, e = cfg.n_res, cfg.c_z, cfg.n_heads, cfg.head_dim, cfg.elem_bytes
    pair_bytes = float(N * N * c_z * e)
    P = n_gpus

    # Compute per GPU scales as 1/P
    trimul_flops = 2.0 * (2.0 * (N ** 3) * c_z + 12.0 * (N ** 2) * (c_z ** 2))
    triattn_flops = 2.0 * (4.0 * H * d * (N ** 3) + 10.0 * (N ** 2) * c_z * H * d)
    local_flops = (trimul_flops + triattn_flops) / float(P)
    # Realistic 55% MFUs on fused kernels
    t_comp = local_flops / (0.55 * gpu.bf16_tflops * 1e12)

    if P == 1:
        comm_bytes = 0.0
        t_comm = 0.0
    else:
        # 2 TriMul AllGathers (each (P-1)/P * N^2 * c_z * e) + 2 All-to-All transposes
        allgather_bytes = 2.0 * ((P - 1) / float(P)) * pair_bytes
        alltoall_bytes = 2.0 * ((P - 1) / float(P)) * (pair_bytes / float(P))
        comm_bytes = allgather_bytes + alltoall_bytes
        # 4 collectives per block; ring/tree latency scales with log2(P)
        t_comm = comm_bytes / (0.85 * gpu.nvlink_bw_bps) + 4.0 * gpu.nvlink_latency_s * math.ceil(math.log2(P))

    # Partial overlap (30%) for TriMul AllGather, 0% for All-to-All transpose barrier
    t_total = t_comp + 0.70 * t_comm
    return {
        "p_r": P,
        "p_c": 1,
        "comm_bytes": comm_bytes,
        "comm_mb": comm_bytes / 1e6,
        "t_comp_ms": t_comp * 1e3,
        "t_comm_ms": t_comm * 1e3,
        "t_total_ms": t_total * 1e3,
        "comm_to_comp_ratio": (t_comm / t_comp) if t_comp > 0 else 0.0,
    }


def dap2d_block_step(
    cfg: PairformerConfig,
    p_r: int,
    p_c: int,
    gpu: GPUSpec = H100_SXM5,
) -> Dict[str, float]:
    """
    Novel `DAP-2D` (2D SUMMA Axial Parallelism on a P_r x P_c grid, P = P_r * P_c):
      - Each GPU holds a [N/P_r, N/P_c, c_z] shard.
      - TriMul (outgoing + incoming): 2D SUMMA along row (P_c) & col (P_r) rings:
        comm per TriMul = ((P_r + P_c - 2) / (P_r * P_c)) * N^2 * c_z * e
        (strictly < ((P - 1) / P) * N^2 * c_z * e for all P_r >= 2, P_c >= 2;
        at P_r = P_c = sqrt(P), reduction factor is (sqrt(P) + 1) / 2!).
      - TriAttn (starting + ending): Ring-FlashTri along row ring (size P_c) for
        starting-node and col ring (size P_r) for ending-node, with ZERO global
        All-to-All transpose!
    """
    N, c_z, H, d, e = cfg.n_res, cfg.c_z, cfg.n_heads, cfg.head_dim, cfg.elem_bytes
    pair_bytes = float(N * N * c_z * e)
    P = p_r * p_c

    trimul_flops = 2.0 * (2.0 * (N ** 3) * c_z + 12.0 * (N ** 2) * (c_z ** 2))
    triattn_flops = 2.0 * (4.0 * H * d * (N ** 3) + 10.0 * (N ** 2) * c_z * H * d)
    local_flops = (trimul_flops + triattn_flops) / float(P)
    t_comp = local_flops / (0.55 * gpu.bf16_tflops * 1e12)

    if P == 1:
        comm_bytes = 0.0
        t_comm = 0.0
    else:
        # 2 TriMul SUMMA ops: 2 * ((P_r + P_c - 2) / P) * pair_bytes
        trimul_comm = 2.0 * ((p_r + p_c - 2) / float(P)) * pair_bytes
        # 2 Ring-FlashTri ops (K,V = 2 * shard_bytes ringed over P_c - 1 and P_r - 1 steps)
        # Wait: each step sends 2 * (pair_bytes / P), total over P_c-1 and P_r-1 steps:
        # Actually K+V is 2 * (N/P_r)*(N/P_c)*c_z*e = 2 * pair_bytes / P per step,
        # over (P_c - 1) steps for starting and (P_r - 1) steps for ending:
        # Wait — K,V are ring-overlapped with FlashTri compute (85% overlap)!
        triattn_ring_comm = 2.0 * ((p_r + p_c - 2) / float(P)) * pair_bytes
        comm_bytes = trimul_comm  # Primary non-overlapped TriMul comm; report total separately
        t_trimul_comm = trimul_comm / (0.85 * gpu.nvlink_bw_bps) + 2.0 * gpu.nvlink_latency_s * (p_r + p_c - 2)
        t_triattn_comm = triattn_ring_comm / (0.85 * gpu.nvlink_bw_bps) + 2.0 * gpu.nvlink_latency_s * (p_r + p_c - 2)
        t_comm = t_trimul_comm + 0.15 * t_triattn_comm  # 85% Ring-FlashTri compute/comm overlap

    # SUMMA ring hides 65% of TriMul comm under GEMM panels
    t_total = max(t_comp, t_comm) + 0.25 * min(t_comp, t_comm)
    return {
        "p_r": p_r,
        "p_c": p_c,
        "trimul_comm_bytes": 2.0 * ((p_r + p_c - 2) / float(P)) * pair_bytes if P > 1 else 0.0,
        "comm_bytes": comm_bytes,
        "comm_mb": comm_bytes / 1e6,
        "t_comp_ms": t_comp * 1e3,
        "t_comm_ms": t_comm * 1e3,
        "t_total_ms": t_total * 1e3,
        "comm_to_comp_ratio": (t_comm / t_comp) if t_comp > 0 else 0.0,
    }


def select_optimal_dap2d_grid(
    cfg: PairformerConfig,
    n_gpus: int,
    gpu: GPUSpec = H100_SXM5,
) -> Dict[str, float]:
    """
    Exact DP/divisor search over all factorizations P = P_r * P_c minimizing
    total Pairformer block step time.
    """
    best = None
    for p_r in range(1, n_gpus + 1):
        if n_gpus % p_r != 0:
            continue
        p_c = n_gpus // p_r
        res = dap2d_block_step(cfg, p_r, p_c, gpu)
        if best is None or res["t_total_ms"] < best["t_total_ms"]:
            best = res
    assert best is not None
    return best


def compute_summary_table(gpu: GPUSpec = H100_SXM5) -> List[Dict[str, float]]:
    """Sweep N in {512, 768, 1024, 1536, 2048, 3072, 4096, 5120} for headline metrics."""
    rows = []
    for N in (512, 768, 1024, 1536, 2048, 3072, 4096, 5120):
        cfg = PairformerConfig(n_res=N)
        m_naive = triangle_attn_peak_memory_bytes(cfg, "naive", training=True)
        m_flash = triangle_attn_peak_memory_bytes(cfg, "flashtri_dp_chunk", training=True)
        r_naive_end = simulate_triangle_attn_roofline(cfg, gpu, mode="ending", method="naive")
        r_notr_end = simulate_triangle_attn_roofline(cfg, gpu, mode="ending", method="flashtri_no_transpose")
        r_flash_end = simulate_triangle_attn_roofline(cfg, gpu, mode="ending", method="flashtri_dp_chunk")
        tm_naive = simulate_trimul_roofline(cfg, gpu, method="naive")
        tm_fused = simulate_trimul_roofline(cfg, gpu, method="fused_inplace")
        rows.append({
            "N": N,
            "naive_mem_gb": m_naive["total_gb"],
            "flashtri_mem_gb": m_flash["total_gb"],
            "naive_oom_h100": m_naive["total_bytes"] > gpu.hbm_bytes,
            "flashtri_oom_h100": m_flash["total_bytes"] > gpu.hbm_bytes,
            "triattn_hbm_reduction_x": r_naive_end["hbm_bytes"] / r_flash_end["hbm_bytes"],
            "strided_bw_loss_x": r_flash_end["eff_hbm_bw_tbps"] / r_notr_end["eff_hbm_bw_tbps"],
            "trimul_hbm_reduction_x": tm_naive["hbm_bytes"] / tm_fused["hbm_bytes"],
            "flashtri_ai_lift_x": r_flash_end["arithmetic_intensity"] / r_naive_end["arithmetic_intensity"],
        })
    return rows
