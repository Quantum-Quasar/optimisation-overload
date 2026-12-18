"""
Calibrated H100 SXM5 and B200 FlashAttention-3 Tensor-Core Roofline Simulator
for Exact vs Subquadratic Kernelized Attention Crossover L*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_bf16_tflops: float      # Peak Tensor-Core BF16 TFLOP/s
    hbm_bw_tb_s: float           # HBM bandwidth in TB/s
    fa3_mfu: float               # FlashAttention-3 effective Tensor-Core utilization
    linear_mfu: float            # Dense GEMM linear attention (FAVOR+/Hedgehog) utilization
    gather_mfu: float            # Irregular gather/LSH/Tree-traversal effective utilization
    gather_bw_eff: float         # Uncoalesced HBM gather bandwidth efficiency


H100_SXM5 = HardwareSpec(
    name="H100-SXM5",
    peak_bf16_tflops=989.0,
    hbm_bw_tb_s=3.35,
    fa3_mfu=0.75,      # ~742 TFLOP/s (Shah et al. FA3 measured)
    linear_mfu=0.45,   # ~445 TFLOP/s (chunkwise parallel GLA/FAVOR+ with exp/norm overhead)
    gather_mfu=0.10,   # ~99 TFLOP/s (SortLSH / irregular tree gather penalty)
    gather_bw_eff=0.35,
)

B200_SXM = HardwareSpec(
    name="B200-SXM",
    peak_bf16_tflops=2250.0,
    hbm_bw_tb_s=8.00,
    fa3_mfu=0.72,      # ~1620 TFLOP/s
    linear_mfu=0.42,   # ~945 TFLOP/s
    gather_mfu=0.085,  # ~191 TFLOP/s (higher compute/BW ratio amplifies gather penalty)
    gather_bw_eff=0.32,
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
    batch_size: int = 1,
    causal: bool = True,
    rank: int = 256,
    block_size: int = 256,
) -> Dict[str, float]:
    """Estimate forward-pass attention latency (ms), FLOPs, and HBM bytes.

    Methods:
      - 'fa3': Exact FlashAttention-3 (4 B H L^2 d FLOPs full, 2 B H L^2 d causal)
      - 'favor_plus': FAVOR+ with m=rank random features
      - 'hedgehog': Hedgehog with 2*r=rank features
      - 'hyper_attn': HyperAttention (SortLSH + block_size exact + uniform samples)
      - 'sa_fmm': Spectral-Anchored Hybrid FMM-Softmax (tree build + exact near/needle + multipole)
    """
    BH = batch_size * num_heads
    elem_bytes = 2.0  # BF16

    if method == "fa3":
        causal_factor = 0.5 if causal else 1.0
        flops = causal_factor * 4.0 * BH * (L ** 2) * d
        hbm_bytes = 4.0 * BH * L * d * elem_bytes
        eff_tflops = hw.peak_bf16_tflops * hw.fa3_mfu
        lat_ms = _roofline_time_ms(flops, hbm_bytes, eff_tflops, hw.hbm_bw_tb_s)

    elif method in ("favor_plus", "hedgehog"):
        chunk = 128
        causal_intra = (2.0 * BH * L * chunk * d) if causal else 0.0
        # 2*L*d*r (Q,K proj) + 2*L*r*d (KV) + 2*L*r*d (Q(KV)) + exp/norm overhead ~ 8*L*d*r
        flops = 8.0 * BH * L * d * rank + causal_intra
        hbm_bytes = (6.0 * BH * L * d + 4.0 * BH * (L / chunk) * rank * d) * elem_bytes
        eff_tflops = hw.peak_bf16_tflops * hw.linear_mfu
        lat_ms = _roofline_time_ms(flops, hbm_bytes, eff_tflops, hw.hbm_bw_tb_s)

    elif method == "hyper_attn":
        # 2 LSH rounds + radix sort + block_size exact + block_size uniform samples
        sort_flops = 4.0 * BH * L * d * 16 + 2.0 * BH * L * math.log2(max(L, 2)) * 8
        block_flops = 4.0 * BH * L * block_size * d
        sample_flops = 4.0 * BH * L * block_size * d
        flops = sort_flops + block_flops + sample_flops
        # Permutation / gather reads Q,K,V multiple times with uncoalesced gather BW
        hbm_bytes = 12.0 * BH * L * d * elem_bytes
        eff_tflops = hw.peak_bf16_tflops * hw.gather_mfu
        lat_ms = _roofline_time_ms(flops, hbm_bytes, eff_tflops, hw.hbm_bw_tb_s * hw.gather_bw_eff)

    elif method == "sa_fmm":
        depth = math.log2(max(L / float(block_size), 2.0))
        build_flops = 4.0 * BH * L * d * depth
        # Exact near+needle tiles (~1.5 * block_size keys per query) run on TC (0.50 MFU)
        exact_flops = 4.0 * BH * L * (1.5 * block_size) * d
        # Far-field multipole evaluation (O(log(L/B)) nodes per query) on gather path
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
    else:
        raise ValueError(f"Unknown method: {method}")

    return {
        "method": method,
        "hw": hw.name,
        "L": L,
        "flops": flops,
        "hbm_bytes": hbm_bytes,
        "latency_ms": lat_ms,
    }


def find_wallclock_crossover(
    method: str,
    hw: HardwareSpec = H100_SXM5,
    d: int = 128,
    num_heads: int = 32,
    causal: bool = True,
    rank: int = 256,
    block_size: int = 256,
) -> int:
    """Binary search for the exact sequence length L* where method_ms < fa3_ms."""
    lo, hi = 256, 2_097_152
    while lo < hi:
        mid = (lo + hi) // 2
        t_fa3 = estimate_attention_latency_ms("fa3", mid, hw, d, num_heads, 1, causal, rank, block_size)["latency_ms"]
        t_sub = estimate_attention_latency_ms(method, mid, hw, d, num_heads, 1, causal, rank, block_size)["latency_ms"]
        if t_sub < t_fa3:
            hi = mid
        else:
            lo = mid + 1
    return lo


def run_roofline_sweep(
    seq_lengths: List[int] = (1024, 4096, 16384, 65536, 262144),
    causal: bool = True,
) -> Dict[str, object]:
    """Run full H100 and B200 roofline sweep across sequence lengths."""
    results = {}
    for hw in (H100_SXM5, B200_SXM):
        hw_rows = []
        for L in seq_lengths:
            row = {"L": L}
            for m in ("fa3", "favor_plus", "hedgehog", "hyper_attn", "sa_fmm"):
                est = estimate_attention_latency_ms(m, L, hw=hw, causal=causal)
                row[f"{m}_ms"] = round(est["latency_ms"], 4)
            row["sa_fmm_speedup_vs_fa3"] = round(row["fa3_ms"] / row["sa_fmm_ms"], 2)
            row["hyper_speedup_vs_fa3"] = round(row["fa3_ms"] / row["hyper_attn_ms"], 2)
            row["favor_speedup_vs_fa3"] = round(row["fa3_ms"] / row["favor_plus_ms"], 2)
            hw_rows.append(row)

        crossovers = {
            m: find_wallclock_crossover(m, hw=hw, causal=causal)
            for m in ("favor_plus", "hedgehog", "hyper_attn", "sa_fmm")
        }
        results[hw.name] = {"rows": hw_rows, "crossovers": crossovers}
    return results
