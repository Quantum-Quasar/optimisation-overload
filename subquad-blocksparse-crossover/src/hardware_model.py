"""
Calibrated H100-SXM5 and B200-SXM WGMMA Hardware Cost & Roofline Model
for Subquadratic Block-Sparse Attention Crossover L*.

Calibrated directly against Wave 12 (`subquadratic-kernel-attn/src/roofline_model.py`)
for FlashAttention-3 and SA-FMM-Attn parity, and extended with Hopper/Blackwell
native `wgmma.mma_async` 64x64 / 128x64 tile scheduling, warp-specialized TMA
producer/consumer overlap, and unaligned micro-block padding waste physics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class WGMMAHardwareSpec:
    name: str
    peak_bf16_tflops: float      # Peak BF16 Tensor-Core TFLOP/s
    hbm_bw_tb_s: float           # HBM bandwidth (TB/s)
    wgmma_m: int                 # Native WGMMA tile M (64)
    wgmma_n: int                 # Native WGMMA tile N (64)
    fa3_mfu: float               # FlashAttention-3 measured MFU (Wave 12 parity)
    blocksparse_tc_mfu: float    # Native 64x64/128x64 WGMMA block-sparse MFU
    tma_bw_eff: float            # Coalesced TMA async bulk load BW efficiency
    gather_mfu: float            # Unaligned token-level gather MFU (Wave 12 parity)
    gather_bw_eff: float         # Uncoalesced HBM gather BW efficiency


H100_SXM5 = WGMMAHardwareSpec(
    name="H100-SXM5",
    peak_bf16_tflops=989.0,
    hbm_bw_tb_s=3.35,
    wgmma_m=64,
    wgmma_n=64,
    fa3_mfu=0.75,            # ~741.75 TFLOP/s (Shah et al. FA3, Wave 12 exact)
    blocksparse_tc_mfu=0.68, # ~672.5 TFLOP/s (native 64x64/128x64 WGMMA + online softmax)
    tma_bw_eff=0.92,         # Coalesced 64-token contiguous TMA block loads
    gather_mfu=0.10,         # ~98.9 TFLOP/s (Wave 12 exact)
    gather_bw_eff=0.35,      # Wave 12 exact
)

B200_SXM = WGMMAHardwareSpec(
    name="B200-SXM",
    peak_bf16_tflops=2250.0,
    hbm_bw_tb_s=8.00,
    wgmma_m=64,
    wgmma_n=64,
    fa3_mfu=0.72,            # ~1620.0 TFLOP/s (Wave 12 exact)
    blocksparse_tc_mfu=0.65, # ~1462.5 TFLOP/s (Blackwell 2nd-gen TMA + UMMA/WGMMA)
    tma_bw_eff=0.92,
    gather_mfu=0.085,        # ~191.25 TFLOP/s (Wave 12 exact)
    gather_bw_eff=0.32,      # Wave 12 exact
)


def wgmma_padding_efficiency(block_m: int, block_n: int, hw: WGMMAHardwareSpec = H100_SXM5) -> float:
    """Compute fraction of WGMMA tile FLOPs doing useful work (<= 1.0).

    Hopper/Blackwell WGMMA executes fixed m64 x n64 (or m128 x n64) instructions.
    Any micro-block smaller than (wgmma_m, wgmma_n) pads to ceil(b / W) * W,
    wasting 1 - (b_m * b_n) / (padded_m * padded_n) of Tensor Core throughput.
    """
    padded_m = math.ceil(block_m / hw.wgmma_m) * hw.wgmma_m
    padded_n = math.ceil(block_n / hw.wgmma_n) * hw.wgmma_n
    return (block_m * block_n) / float(padded_m * padded_n)


def _roofline_time_ms(flops: float, hbm_bytes: float, eff_tflops: float, eff_bw_tb_s: float) -> float:
    """Return max(compute_ms, memory_ms) in milliseconds."""
    t_compute_ms = (flops / (eff_tflops * 1e12)) * 1e3
    t_mem_ms = (hbm_bytes / (eff_bw_tb_s * 1e12)) * 1e3
    return max(t_compute_ms, t_mem_ms)


def estimate_attention_cost(
    method: str,
    L: int,
    hw: WGMMAHardwareSpec = H100_SXM5,
    d: int = 128,
    num_heads: int = 32,
    batch_size: int = 1,
    causal: bool = True,
    active_blocks: float = 2.5,
    block_size: int = 64,
    active_block_frac_override: float | None = None,
) -> Dict[str, float]:
    """Estimate forward-pass latency (ms), FLOPs, HBM bytes, and effective MFU.

    Methods:
      - 'fa3': Exact FlashAttention-3 (Wave 12 parity)
      - 'sa_fmm_wave12': Wave 12 SA-FMM-Attn baseline (L* ~ 3,859 H100 / 3,747 B200)
      - 'tc_rope_block_fmm': Novel 64x64/128x64 WGMMA-aligned TC-RoPE-BlockFMM
      - 'fixed_stride_64': Fixed-stride 64x64 WGMMA block-sparse baseline
      - 'unaligned_16x16': Adversarial 16x16 micro-block sparse (WGMMA padding waste)
      - 'naive_token_sparse': Naive unaligned token-level top-k sparse attention
    """
    BH = batch_size * num_heads
    elem_bytes = 2.0  # BF16

    if method == "fa3":
        causal_factor = 0.5 if causal else 1.0
        flops = causal_factor * 4.0 * BH * (L ** 2) * d
        hbm_bytes = 4.0 * BH * L * d * elem_bytes
        eff_tflops = hw.peak_bf16_tflops * hw.fa3_mfu
        lat_ms = _roofline_time_ms(flops, hbm_bytes, eff_tflops, hw.hbm_bw_tb_s)
        eff_mfu = hw.fa3_mfu

    elif method == "sa_fmm_wave12":
        # Exact Wave 12 SA-FMM-Attn model (subquadratic-kernel-attn/src/roofline_model.py)
        b_w12 = 256
        depth = math.log2(max(L / float(b_w12), 2.0))
        build_flops = 4.0 * BH * L * d * depth
        exact_flops = 4.0 * BH * L * (1.5 * b_w12) * d
        mp_flops = 4.0 * BH * L * (4.0 * depth) * d
        flops = build_flops + exact_flops + mp_flops

        hbm_exact = 6.0 * BH * L * d * elem_bytes
        hbm_mp = 4.0 * BH * L * d * elem_bytes
        t_exact = _roofline_time_ms(exact_flops, hbm_exact, hw.peak_bf16_tflops * 0.50, hw.hbm_bw_tb_s)
        t_mp = _roofline_time_ms(
            build_flops + mp_flops,
            hbm_mp,
            hw.peak_bf16_tflops * 0.14,
            hw.hbm_bw_tb_s * hw.gather_bw_eff,
        )
        lat_ms = t_exact + t_mp
        hbm_bytes = hbm_exact + hbm_mp
        eff_mfu = (flops / (lat_ms * 1e-3)) / (hw.peak_bf16_tflops * 1e12)

    elif method == "tc_rope_block_fmm":
        # Native 64x64 / 128x64 WGMMA-aligned block-sparse + 2-level RoPE envelope
        # + single-tile far-field FMM summary fused into warp-specialized online softmax.
        num_blocks = max(L / float(block_size), 1.0)
        avg_causal_blocks = (num_blocks + 1.0) / 2.0 if causal else num_blocks

        if active_block_frac_override is not None:
            eff_active_blocks = max(1.0, active_block_frac_override * avg_causal_blocks)
        else:
            eff_active_blocks = min(active_blocks, avg_causal_blocks)

        # Single WGMMA far-field summary tile (64 cols) whenever blocks are pruned
        has_far = 1.0 if avg_causal_blocks > eff_active_blocks + 0.25 else 0.0
        far_tile_cols = float(block_size) if has_far else 0.0

        # 2-level envelope build (amortized 1-pass KV metadata) + screening GEMM
        super_blocks = max(num_blocks / 4.0, 1.0)
        l1_screen_cols = (super_blocks / 2.0) if causal else super_blocks
        l2_screen_cols = min(eff_active_blocks * 2.0, avg_causal_blocks)
        screen_flops = 2.0 * BH * L * (l1_screen_cols + l2_screen_cols) * (0.56 * d)
        build_flops = 2.0 * BH * L * d

        # WGMMA exact active tiles + single far-field summary tile
        wgmma_cols = eff_active_blocks * block_size + far_tile_cols
        wgmma_flops = 4.0 * BH * L * wgmma_cols * d
        flops = build_flops + screen_flops + wgmma_flops

        # HBM traffic: Q read, K/V read (L2-cached across Q tiles), O write + ~1.5% envelope metadata
        meta_bytes = 0.03 * BH * L * d * elem_bytes
        hbm_bytes = 4.0 * BH * L * d * elem_bytes + meta_bytes

        pad_eff = wgmma_padding_efficiency(block_size, block_size, hw)
        eff_tflops = hw.peak_bf16_tflops * hw.blocksparse_tc_mfu * pad_eff

        # Warp-specialized producer/consumer overlap:
        # Envelope build + screening runs in producer warpgroup; only 15% non-overlapped
        # prologue/synchronization latency adds on top of the WGMMA mainloop roofline.
        t_mainloop = _roofline_time_ms(wgmma_flops, hbm_bytes, eff_tflops, hw.hbm_bw_tb_s * hw.tma_bw_eff)
        t_screen_full = _roofline_time_ms(
            build_flops + screen_flops,
            meta_bytes,
            hw.peak_bf16_tflops * 0.50,
            hw.hbm_bw_tb_s * hw.tma_bw_eff,
        )
        lat_ms = t_mainloop + 0.25 * t_screen_full
        eff_mfu = (flops / (lat_ms * 1e-3)) / (hw.peak_bf16_tflops * 1e12)

    elif method == "fixed_stride_64":
        num_blocks = max(L / float(block_size), 1.0)
        avg_causal_blocks = (num_blocks + 1.0) / 2.0 if causal else num_blocks
        eff_blocks = min(avg_causal_blocks, 1.0 + avg_causal_blocks / 4.0)
        flops = 4.0 * BH * L * (eff_blocks * block_size) * d
        hbm_bytes = 4.0 * BH * L * d * elem_bytes
        eff_tflops = hw.peak_bf16_tflops * hw.blocksparse_tc_mfu
        lat_ms = _roofline_time_ms(flops, hbm_bytes, eff_tflops, hw.hbm_bw_tb_s * hw.tma_bw_eff)
        eff_mfu = hw.blocksparse_tc_mfu

    elif method == "unaligned_16x16":
        # Adversarial 16x16 micro-blocks: 16x16 inside 64x64 WGMMA = 6.25% efficiency
        # (93.75% WGMMA padding waste!)
        micro_b = 16
        pad_eff = wgmma_padding_efficiency(micro_b, micro_b, hw)  # 0.0625
        useful_keys = min(float(L) * (0.5 if causal else 1.0), 128.0)
        useful_flops = 4.0 * BH * L * useful_keys * d
        padded_flops = useful_flops / pad_eff
        hbm_bytes = 6.0 * BH * L * d * elem_bytes
        eff_tflops = hw.peak_bf16_tflops * hw.blocksparse_tc_mfu * pad_eff
        lat_ms = _roofline_time_ms(useful_flops, hbm_bytes, eff_tflops, hw.hbm_bw_tb_s * 0.45)
        flops = padded_flops
        eff_mfu = hw.blocksparse_tc_mfu * pad_eff

    elif method == "naive_token_sparse":
        top_k = min(float(L) * (0.5 if causal else 1.0), 128.0)
        flops = 4.0 * BH * L * top_k * d + 2.0 * BH * L * d * math.log2(max(L, 2)) * 4.0
        hbm_bytes = 10.0 * BH * L * d * elem_bytes
        eff_tflops = hw.peak_bf16_tflops * hw.gather_mfu
        lat_ms = _roofline_time_ms(flops, hbm_bytes, eff_tflops, hw.hbm_bw_tb_s * hw.gather_bw_eff)
        eff_mfu = hw.gather_mfu

    else:
        raise ValueError(f"Unknown method: {method}")

    return {
        "method": method,
        "hw": hw.name,
        "L": float(L),
        "flops": flops,
        "hbm_bytes": hbm_bytes,
        "latency_ms": lat_ms,
        "eff_mfu": eff_mfu,
    }


def find_crossover_L(
    method: str,
    hw: WGMMAHardwareSpec = H100_SXM5,
    d: int = 128,
    num_heads: int = 32,
    batch_size: int = 1,
    causal: bool = True,
    active_blocks: float = 2.5,
    lo: int = 64,
    hi: int = 262_144,
) -> int:
    """Binary search for exact sequence length L* where method_ms < fa3_ms."""
    while lo < hi:
        mid = (lo + hi) // 2
        t_fa3 = estimate_attention_cost("fa3", mid, hw, d, num_heads, batch_size, causal)["latency_ms"]
        t_m = estimate_attention_cost(method, mid, hw, d, num_heads, batch_size, causal, active_blocks=active_blocks)["latency_ms"]
        if t_m < t_fa3:
            hi = mid
        else:
            lo = mid + 1
    return lo


def run_hardware_sweep(
    seq_lengths: Tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096, 16384, 65536),
    causal: bool = True,
    active_blocks: float = 2.5,
) -> Dict[str, object]:
    """Run calibrated H100-SXM5 and B200-SXM latency & crossover sweep."""
    methods = (
        "fa3",
        "tc_rope_block_fmm",
        "sa_fmm_wave12",
        "fixed_stride_64",
        "unaligned_16x16",
        "naive_token_sparse",
    )
    out = {}
    for hw in (H100_SXM5, B200_SXM):
        rows = []
        for L in seq_lengths:
            row: Dict[str, float] = {"L": float(L)}
            for m in methods:
                est = estimate_attention_cost(m, L, hw=hw, causal=causal, active_blocks=active_blocks)
                row[f"{m}_ms"] = round(est["latency_ms"], 5)
            row["tc_fmm_speedup_vs_fa3"] = round(row["fa3_ms"] / row["tc_rope_block_fmm_ms"], 3)
            row["sa_fmm_speedup_vs_fa3"] = round(row["fa3_ms"] / row["sa_fmm_wave12_ms"], 3)
            row["unaligned_16x16_speedup_vs_fa3"] = round(row["fa3_ms"] / row["unaligned_16x16_ms"], 3)
            rows.append(row)

        crossovers = {
            m: find_crossover_L(m, hw=hw, causal=causal, active_blocks=active_blocks)
            for m in ("tc_rope_block_fmm", "sa_fmm_wave12", "unaligned_16x16", "naive_token_sparse")
        }
        out[hw.name] = {"rows": rows, "crossovers": crossovers}
    return out
