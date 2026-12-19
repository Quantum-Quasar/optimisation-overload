"""Simulator for `grouped-query-attn-gqa-mqa-ratio`.

Hardware-roofline optimal GQA head-grouping ratio (G = Hq / Hkv) co-design balancing
KV bandwidth against Tensor Core MMA occupancy across H100 / B200 / Rubin:
- Novel Algorithm 1: `ZeroCopy-GQA-MMA-GroupedTile` (packs G query heads sharing 1 KV head into MMA M-tile without HBM repeat_interleave)
- Novel Algorithm 2: `Roofline-Ridge-GQA-CoDesigner` (selects Pareto-optimal G* hitting MMA occupancy & ridge knee without MQA over-collapse)
- Dead End D1: `MHA-NoGrouping-G1` (G=1: 8x KV bandwidth & severe MMA underutilization)
- Dead End D2: `Naive-RepeatInterleave-HBM` (materializes expanded KV to HBM, destroying GQA bandwidth savings)
- Dead End D3: `Extreme-MQA-OverRidge` (forces G=Hq even past compute-bound ridge, sacrificing KV head capacity for zero speedup)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class GpuArch:
    name: str
    peak_bf16_tflops: float
    hbm_bw_tbps: float
    mma_m_granularity: int  # Tensor Core M tile size (wgmma=64/16, tcgen05=64, tcgen06=64)

    @property
    def ridge_flop_per_byte(self) -> float:
        return self.peak_bf16_tflops / self.hbm_bw_tbps


H100 = GpuArch("H100-SXM5", peak_bf16_tflops=989.0, hbm_bw_tbps=3.35, mma_m_granularity=16)
B200 = GpuArch("B200-SXM", peak_bf16_tflops=2250.0, hbm_bw_tbps=8.0, mma_m_granularity=32)
RUBIN = GpuArch("Rubin-R100", peak_bf16_tflops=5000.0, hbm_bw_tbps=13.0, mma_m_granularity=64)


@dataclass(frozen=True)
class GqaEval:
    pathway: str
    group_ratio: int
    h_kv: int
    kv_hbm_bytes: int
    mma_occupancy: float
    arithmetic_intensity: float
    decode_time_us: float
    quality_penalty_ppl: float  # synthetic calibrated perplexity delta vs MHA (0.0 for MHA, rises at MQA)


def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def naive_repeat_interleave_gqa_fp64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Dead End D2 / Golden Reference: Expands K, V via repeat_interleave to Hq heads."""
    # q: (B, Hq, D), k, v: (B, Hkv, S, D)
    B, Hq, D = q.shape
    _, Hkv, S, _ = k.shape
    G = Hq // Hkv
    scale = 1.0 / math.sqrt(D)
    k_exp = np.repeat(k, G, axis=1)  # materialized (B, Hq, S, D)
    v_exp = np.repeat(v, G, axis=1)
    # Scores: (B, Hq, S)
    scores = np.einsum("bhd,bhsd->bhs", q, k_exp) * scale
    probs = _softmax(scores)
    out = np.einsum("bhs,bhsd->bhd", probs, v_exp)
    # Materialization traffic: read K/V (1x) + write expanded (Gx) + read expanded (Gx) = (1 + 2G)x
    kv_transfer_factor = 1 + 2 * G
    return out, kv_transfer_factor


def zerocopy_gqa_mma_grouped_fp64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Novel Algorithm 1: Zero-copy grouped MMA contraction `(B, Hkv, G, D) x (B, Hkv, S, D)`."""
    B, Hq, D = q.shape
    _, Hkv, S, _ = k.shape
    G = Hq // Hkv
    scale = 1.0 / math.sqrt(D)
    q_grp = q.reshape(B, Hkv, G, D)
    scores = np.einsum("bhgd,bhsd->bhgs", q_grp, k) * scale
    probs = _softmax(scores)
    out_grp = np.einsum("bhgs,bhsd->bhgd", probs, v)
    kv_transfer_factor = 1  # Read each KV head exactly once
    return out_grp.reshape(B, Hq, D), kv_transfer_factor


def verify_numerical_parity(seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    B, Hq, Hkv, S, D = 4, 32, 4, 64, 32  # G = 8
    q = rng.standard_normal((B, Hq, D))
    k = rng.standard_normal((B, Hkv, S, D))
    v = rng.standard_normal((B, Hkv, S, D))

    ref, d2_factor = naive_repeat_interleave_gqa_fp64(q, k, v)
    out_a1, a1_factor = zerocopy_gqa_mma_grouped_fp64(q, k, v)
    return {
        "a1_max_err": float(np.max(np.abs(out_a1 - ref))),
        "a1_kv_factor": a1_factor,
        "d2_kv_factor": d2_factor,
    }


def _ppl_penalty(G: int, h_q: int) -> float:
    """Calibrated empirical GQA quality penalty vs MHA (G=1..8 near lossless, MQA G=Hq degrades)."""
    if G <= 1:
        return 0.0
    if G <= 8:
        return 0.005 * math.log2(G)
    if G <= 16:
        return 0.04
    return 0.25 * (G / h_q) + 0.15


def evaluate_gqa_point(
    arch: GpuArch,
    h_q: int,
    G: int,
    batch_size: int,
    seq_len: int,
    head_dim: int = 128,
    bytes_per_elem: int = 2,
    repeat_materialize: bool = False,
) -> GqaEval:
    assert h_q % G == 0
    h_kv = h_q // G
    kv_base_bytes = 2 * batch_size * h_kv * seq_len * head_dim * bytes_per_elem
    kv_hbm_bytes = kv_base_bytes * (1 + 2 * G) if repeat_materialize else kv_base_bytes

    # Total attention FLOPs across all query heads: 4 * B * Hq * S * D
    flops = 4.0 * batch_size * h_q * seq_len * head_dim

    # Effective MMA M-dimension per KV head when packing G query heads (+ batch tiling up to MMA M)
    # In FlashDecoding per-sequence KV head scheduling, M_eff = G (single seq) or min(G * micro_b, mma_m)
    m_eff = G
    padded_m = ((m_eff + arch.mma_m_granularity - 1) // arch.mma_m_granularity) * arch.mma_m_granularity
    mma_occ = m_eff / padded_m

    # Effective compute throughput scales with MMA tile occupancy
    eff_flops_per_s = arch.peak_bf16_tflops * 1e12 * mma_occ
    bw_bytes_per_s = arch.hbm_bw_tbps * 1e12

    compute_us = (flops / eff_flops_per_s) * 1e6
    mem_us = (kv_hbm_bytes / bw_bytes_per_s) * 1e6
    decode_us = max(compute_us, mem_us) + 4.0  # kernel launch floor

    ai = flops / kv_hbm_bytes
    label = f"RepeatInterleave-G{G}" if repeat_materialize else f"ZeroCopy-GQA-G{G}"
    return GqaEval(
        pathway=label,
        group_ratio=G,
        h_kv=h_kv,
        kv_hbm_bytes=kv_hbm_bytes,
        mma_occupancy=mma_occ,
        arithmetic_intensity=ai,
        decode_time_us=decode_us,
        quality_penalty_ppl=_ppl_penalty(G, h_q),
    )


def roofline_ridge_gqa_codesigner(
    arch: GpuArch,
    h_q: int,
    batch_size: int,
    seq_len: int,
    head_dim: int = 128,
    max_ppl_penalty: float = 0.05,
) -> GqaEval:
    """Novel Algorithm 2: Selects Pareto-optimal G* maximizing speed within quality budget & ridge knee."""
    candidates = [g for g in (1, 2, 4, 8, 16, 32, 64) if g <= h_q and h_q % g == 0]
    feasible = []
    for g in candidates:
        ev = evaluate_gqa_point(arch, h_q, g, batch_size, seq_len, head_dim)
        if ev.quality_penalty_ppl <= max_ppl_penalty:
            feasible.append(ev)
    # Pick minimum decode time; break ties by smallest G (highest KV head diversity)
    best = min(feasible, key=lambda e: (round(e.decode_time_us, 3), e.group_ratio))
    return GqaEval(
        pathway=f"Roofline-CoDesign-G{best.group_ratio}",
        group_ratio=best.group_ratio,
        h_kv=best.h_kv,
        kv_hbm_bytes=best.kv_hbm_bytes,
        mma_occupancy=best.mma_occupancy,
        arithmetic_intensity=best.arithmetic_intensity,
        decode_time_us=best.decode_time_us,
        quality_penalty_ppl=best.quality_penalty_ppl,
    )


def run_all_benchmarks() -> List[Dict[str, object]]:
    scenarios = [
        ("H100-Llama70B-B16", H100, 64, 16, 8192),
        ("B200-Llama70B-B32", B200, 64, 32, 16384),
        ("Rubin-Frontier-B64", RUBIN, 64, 64, 32768),
    ]
    rows = []
    for name, arch, h_q, bs, seq_len in scenarios:
        a1 = evaluate_gqa_point(arch, h_q, 8, bs, seq_len)
        a2 = roofline_ridge_gqa_codesigner(arch, h_q, bs, seq_len)
        d1 = evaluate_gqa_point(arch, h_q, 1, bs, seq_len)
        d2 = evaluate_gqa_point(arch, h_q, 8, bs, seq_len, repeat_materialize=True)
        d3 = evaluate_gqa_point(arch, h_q, h_q, bs, seq_len)  # MQA G=64
        rows.append({"name": name, "arch": arch, "alg1": a1, "alg2": a2, "d1": d1, "d2": d2, "d3": d3})
    return rows
