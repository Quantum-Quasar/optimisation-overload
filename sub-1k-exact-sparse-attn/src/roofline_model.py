"""
Calibrated H100-SXM5 & B200-SXM Tensor Core Roofline + Kernel Launch / Metadata
Latency Model for `sub-1k-exact-sparse-attn`.

Directly calibrated to the `subquadratic-kernel-attn` FlashAttention-3 and SA-FMM-Attn
roofline baseline so crossover reductions (L* ~ 3,859/3,747 -> L* <= 1,024) are strictly
apples-to-apples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_bf16_tflops: float      # Peak Tensor-Core BF16 TFLOP/s
    hbm_bw_tb_s: float           # HBM bandwidth in TB/s
    fa3_mfu: float               # FlashAttention-3 effective Tensor-Core utilization
    fused_tc_mfu: float          # Single-pass 64x64 WGMMA block-sparse TC utilization (0% pad waste)
    linear_mfu: float            # Dense low-rank / far-field GEMM utilization
    gather_mfu: float            # Irregular gather / sort / scatter effective utilization
    gather_bw_eff: float         # Uncoalesced HBM gather bandwidth efficiency
    launch_us: float             # Per-kernel CUDA launch + grid-sync latency (microseconds)


H100_SXM5 = HardwareSpec(
    name="H100-SXM5",
    peak_bf16_tflops=989.0,
    hbm_bw_tb_s=3.35,
    fa3_mfu=0.75,        # ~741.8 TFLOP/s (Shah et al. FA3)
    fused_tc_mfu=0.68,   # ~672.5 TFLOP/s (single-pass 64x64 WGMMA m64n64k16, 0% pad waste)
    linear_mfu=0.45,     # ~445.1 TFLOP/s
    gather_mfu=0.10,     # ~98.9 TFLOP/s (unaligned gather / sort penalty)
    gather_bw_eff=0.35,
    launch_us=3.5,
)

B200_SXM = HardwareSpec(
    name="B200-SXM",
    peak_bf16_tflops=2250.0,
    hbm_bw_tb_s=8.00,
    fa3_mfu=0.72,        # ~1620.0 TFLOP/s
    fused_tc_mfu=0.66,   # ~1485.0 TFLOP/s (Blackwell 5th-gen TC aligned 64x64)
    linear_mfu=0.42,     # ~945.0 TFLOP/s
    gather_mfu=0.085,    # ~191.3 TFLOP/s (higher compute/BW ratio amplifies gather penalty)
    gather_bw_eff=0.32,
    launch_us=3.0,
)


def _roofline_time_ms(flops: float, hbm_bytes: float, eff_tflops: float, eff_bw_tb_s: float) -> float:
    """Return max(compute_ms, memory_ms) in milliseconds."""
    t_compute_ms = (flops / (eff_tflops * 1e12)) * 1e3
    t_mem_ms = (hbm_bytes / (eff_bw_tb_s * 1e12)) * 1e3
    return max(t_compute_ms, t_mem_ms)


def estimate_attention_latency_ms(
    method: str,
    L: int,
    hw: HardwareSpec = H100_SXM5,
    d: int = 128,
    num_heads: int = 32,
    batch_size: int = 8,
    causal: bool = True,
    k_exact_tiles: float = 2.5,
    rank: int = 32,
    include_launch: bool = True,
) -> Dict[str, float]:
    """Estimate forward-pass attention latency (ms), FLOPs, HBM bytes, and launch overhead.

    Methods:
      - 'fa3': Exact FlashAttention-3 (1 launch, 0.75/0.72 MFU)
      - 'sa_fmm': Prior Wave SA-FMM-Attn (2 launches, unfused B=256 exact + gather multipole)
      - 'token_gather_tc': Dead End 1 — Unaligned fine-grained token gather on Tensor Cores
      - 'twopass_topk': Dead End 2 — Separate 2-pass top-k sort + scatter + sparse attention
      - 'tc_rope_multipole': Novel Method 1 — Single-pass 64x64 WGMMA-fused TC-RoPE-Multipole
      - 'wb_tc_attn': Novel Method 2 — Single-pass Warp-Bitmask 64x64 + Rank-r Far-Field
    """
    BH = batch_size * num_heads
    elem_bytes = 2.0  # BF16
    launch_ms_unit = (hw.launch_us * 1e-3) if include_launch else 0.0

    if method == "fa3":
        causal_factor = 0.5 if causal else 1.0
        flops = causal_factor * 4.0 * BH * (L ** 2) * d
        hbm_bytes = 4.0 * BH * L * d * elem_bytes
        eff_tflops = hw.peak_bf16_tflops * hw.fa3_mfu
        n_launches = 1
        lat_ms = _roofline_time_ms(flops, hbm_bytes, eff_tflops, hw.hbm_bw_tb_s) + n_launches * launch_ms_unit

    elif method == "sa_fmm":
        # Exact match to prior Wave `subquadratic-kernel-attn` SA-FMM-Attn model (+ 2-pass launch)
        block_size = 256
        depth = math.log2(max(L / float(block_size), 2.0))
        build_flops = 4.0 * BH * L * d * depth
        exact_flops = 4.0 * BH * L * (1.5 * block_size) * d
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
        n_launches = 2
        hbm_bytes = hbm_exact + hbm_mp
        lat_ms = t_exact + t_mp + n_launches * launch_ms_unit

    elif method == "token_gather_tc":
        # Dead End 1: Unaligned fine-grained token-level top-k gather on 64x64 Tensor Cores
        # 64-query union inflates padded keys to ~6x top_k; uncoalesced gather BW + low MFU
        top_k_tok = 64
        padded_union_tok = min(L, 6 * top_k_tok)
        route_flops = 2.0 * BH * L * (L / 4.0) * d * 0.25 + 4.0 * BH * L * math.log2(max(L, 2)) * 8.0
        exact_flops = 4.0 * BH * L * padded_union_tok * d
        flops = route_flops + exact_flops
        hbm_bytes = 10.0 * BH * L * d * elem_bytes
        n_launches = 2
        t_route = _roofline_time_ms(
            route_flops,
            4.0 * BH * L * d * elem_bytes,
            hw.peak_bf16_tflops * hw.gather_mfu,
            hw.hbm_bw_tb_s * hw.gather_bw_eff,
        )
        t_exec = _roofline_time_ms(
            exact_flops,
            6.0 * BH * L * d * elem_bytes,
            hw.peak_bf16_tflops * (hw.gather_mfu * 1.4),
            hw.hbm_bw_tb_s * hw.gather_bw_eff,
        )
        lat_ms = t_route + t_exec + n_launches * launch_ms_unit

    elif method == "twopass_topk":
        # Dead End 2: Separate two-pass 64x64 block scoring + top-k sort/scatter + sparse pass
        # Pass 1: Read Q and block summaries, compute scores, bitonic/radix top-k sort, write indices to HBM
        # Pass 2: Read Q, K, V + index table from HBM, compute 64x64 sparse attention
        n_blk = max(1.0, L / 64.0)
        # Pass 1 routing + sort (low MFU gather/sort + extra Q read + index scatter)
        p1_flops = 2.0 * BH * L * n_blk * d + 8.0 * BH * L * n_blk * math.log2(max(n_blk, 2.0))
        p1_hbm = (3.0 * BH * L * d + 4.0 * BH * L * n_blk) * elem_bytes
        t_pass1 = _roofline_time_ms(
            p1_flops,
            p1_hbm,
            hw.peak_bf16_tflops * 0.16,
            hw.hbm_bw_tb_s * 0.55,
        )
        # Pass 2 sparse attention (exact k_exact_tiles * 64 + HBM re-read of Q, K, V, O + indices)
        eff_k = min(float(L), k_exact_tiles * 64.0)
        p2_flops = 4.0 * BH * L * eff_k * d
        p2_hbm = 5.5 * BH * L * d * elem_bytes
        t_pass2 = _roofline_time_ms(
            p2_flops,
            p2_hbm,
            hw.peak_bf16_tflops * 0.56,
            hw.hbm_bw_tb_s * 0.85,
        )
        n_launches = 3  # score + top-k sort/scatter + sparse attn
        flops = p1_flops + p2_flops
        hbm_bytes = p1_hbm + p2_hbm
        lat_ms = t_pass1 + t_pass2 + n_launches * launch_ms_unit

    elif method == "tc_rope_multipole":
        # Novel Method 1: Single-pass 64x64 WGMMA-aligned Block-Fused TC-RoPE-Multipole
        # - 1 fused persistent CTA kernel (zero extra launch overhead vs FA3)
        # - Block summaries (1/64 size, ~1.7% KV overhead) fit in Hopper/Blackwell SMEM
        # - For L > 4096, 2-level hierarchical superblocks cap summary nodes at 64 + L/4096
        # - Exact 64x64 tiles run on native WGMMA m64n64k16 at hw.fused_tc_mfu (0% padding waste)
        n_summary = (L / 64.0) if L <= 4096 else (64.0 + (L / 4096.0) * 8.0)
        eff_k = min(float(L) * (0.5 if causal else 1.0), k_exact_tiles * 64.0)
        # Summary certificate + far-field multipole on SMEM centroids (fused into producer/consumer warps)
        summary_flops = 4.0 * BH * L * n_summary * d
        exact_flops = 4.0 * BH * L * eff_k * d
        flops = summary_flops + exact_flops
        # HBM: Q (1) + O (1) + exact KV tiles (2) + 1.7% tile summaries (~0.04) = 4.04 * BH * L * d * 2
        hbm_bytes = 4.04 * BH * L * d * elem_bytes
        n_launches = 1
        eff_tflops = hw.peak_bf16_tflops * hw.fused_tc_mfu
        lat_ms = _roofline_time_ms(flops, hbm_bytes, eff_tflops, hw.hbm_bw_tb_s) + n_launches * launch_ms_unit

    elif method == "wb_tc_attn":
        # Novel Method 2: Single-Pass Warp-Bitmask 64x64 Block-Sparse + Rank-r Low-Rank Far-Field
        # - 1 fused persistent CTA kernel (zero extra launch overhead vs FA3)
        # - Certificate scan over SMEM block envelopes + exact 64x64 WGMMA tiles
        # - Far-field evaluated via strictly O(L * d * r) centered 2nd-order low-rank state
        n_env_scan = min(L / 64.0, 64.0 + math.log2(max(L / 64.0, 2.0)) * 4.0)
        eff_k = min(float(L) * (0.5 if causal else 1.0), k_exact_tiles * 64.0)
        env_flops = 2.0 * BH * L * n_env_scan * d
        exact_flops = 4.0 * BH * L * eff_k * d
        far_lr_flops = 4.0 * BH * L * float(rank) * d
        flops = env_flops + exact_flops + far_lr_flops
        hbm_bytes = 4.05 * BH * L * d * elem_bytes
        n_launches = 1
        eff_tflops = hw.peak_bf16_tflops * hw.fused_tc_mfu
        lat_ms = _roofline_time_ms(flops, hbm_bytes, eff_tflops, hw.hbm_bw_tb_s) + n_launches * launch_ms_unit

    else:
        raise ValueError(f"Unknown method: {method}")

    return {
        "method": method,
        "hw": hw.name,
        "L": L,
        "flops": flops,
        "hbm_bytes": hbm_bytes,
        "n_launches": n_launches,
        "latency_ms": lat_ms,
    }


def find_wallclock_crossover(
    method: str,
    hw: HardwareSpec = H100_SXM5,
    d: int = 128,
    num_heads: int = 32,
    batch_size: int = 8,
    causal: bool = True,
    include_launch: bool = True,
) -> int:
    """Binary search for exact sequence length L* where method_ms < fa3_ms."""
    lo, hi = 256, 262_144
    while lo < hi:
        mid = (lo + hi) // 2
        t_fa3 = estimate_attention_latency_ms(
            "fa3", mid, hw=hw, d=d, num_heads=num_heads, batch_size=batch_size,
            causal=causal, include_launch=include_launch,
        )["latency_ms"]
        t_sub = estimate_attention_latency_ms(
            method, mid, hw=hw, d=d, num_heads=num_heads, batch_size=batch_size,
            causal=causal, include_launch=include_launch,
        )["latency_ms"]
        if t_sub < t_fa3:
            hi = mid
        else:
            lo = mid + 1
    return lo


def run_roofline_sweep(
    seq_lengths: Sequence[int] = (512, 768, 1024, 2048, 4096, 16384, 65536),
    causal: bool = True,
    batch_size: int = 8,
    num_heads: int = 32,
    d: int = 128,
) -> Dict[str, object]:
    """Run calibrated H100-SXM5 and B200-SXM roofline & crossover sweep."""
    methods = (
        "fa3",
        "sa_fmm",
        "token_gather_tc",
        "twopass_topk",
        "tc_rope_multipole",
        "wb_tc_attn",
    )
    results = {}
    for hw in (H100_SXM5, B200_SXM):
        rows = []
        for L in seq_lengths:
            row: Dict[str, float] = {"L": L}
            for m in methods:
                est = estimate_attention_latency_ms(
                    m, L, hw=hw, d=d, num_heads=num_heads, batch_size=batch_size, causal=causal,
                )
                row[f"{m}_ms"] = round(est["latency_ms"], 4)
            row["tc_rope_speedup_vs_fa3"] = round(row["fa3_ms"] / row["tc_rope_multipole_ms"], 2)
            row["wb_tc_speedup_vs_fa3"] = round(row["fa3_ms"] / row["wb_tc_attn_ms"], 2)
            row["sa_fmm_speedup_vs_fa3"] = round(row["fa3_ms"] / row["sa_fmm_ms"], 2)
            row["twopass_speedup_vs_fa3"] = round(row["fa3_ms"] / row["twopass_topk_ms"], 2)
            row["token_gather_speedup_vs_fa3"] = round(row["fa3_ms"] / row["token_gather_tc_ms"], 2)
            rows.append(row)

        crossovers = {
            m: find_wallclock_crossover(
                m, hw=hw, d=d, num_heads=num_heads, batch_size=batch_size, causal=causal,
            )
            for m in ("sa_fmm", "token_gather_tc", "twopass_topk", "tc_rope_multipole", "wb_tc_attn")
        }
        # Also record zero-launch-latency baseline crossover for SA-FMM parity check
        sa_fmm_no_launch = find_wallclock_crossover(
            "sa_fmm", hw=hw, d=d, num_heads=num_heads, batch_size=batch_size,
            causal=causal, include_launch=False,
        )
        results[hw.name] = {
            "rows": rows,
            "crossovers": crossovers,
            "sa_fmm_prior_wave_L_star": sa_fmm_no_launch,
        }
    return results
