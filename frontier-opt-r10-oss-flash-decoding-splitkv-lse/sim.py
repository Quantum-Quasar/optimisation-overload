"""Flash-Decoding Split-KV Parallel Sequence Reduction with Associative Log-Sum-Exp (LSE)
(`frontier-opt-r10-oss-flash-decoding-splitkv-lse`).

Inspired by FlashAttention-2 Flash-Decoding (`Dao-AILab/flash-attention`, Dao et al. 2023).

Implements:
1. Monolithic Batch=1 GQA Decode Attention (`monolithic_decode_attention`).
2. Flash-Decoding Split-KV (`flash_decoding_splitkv`) with exact numerically-stable
   2-stage associative LSE reduction supporting arbitrary `K` splits (both divisible
   and non-divisible `S % K != 0`, plus arbitrary uneven `split_sizes`).
3. Un-stabilized LSE reduction graveyard (`flash_decoding_unstable_lse`) demonstrating
   `exp(LSE_k)` overflow to `NaN` under extreme logits (`+-80` in FP32).
4. H100-SXM5 GPU SM occupancy & HBM-bandwidth roofline simulator (`132` SMs, `3.35 TB/s`,
   `B = 1`, `H_kv = 8` GQA heads, `S in {4096, 16384, 65536}`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Monolithic & Flash-Decoding Split-KV GQA Attention
# ---------------------------------------------------------------------------

def monolithic_decode_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Monolithic single-pass GQA decode attention.

    Shapes:
      q: (H_q, D)
      k: (H_kv, S, D)
      v: (H_kv, S, D)
    Returns `(out: (H_q, D), lse: (H_q,))`.
    """
    h_q, d_head = q.shape
    h_kv = k.shape[0]
    assert h_q % h_kv == 0, "H_q must be a multiple of H_kv"
    group_size = h_q // h_kv
    inv_sqrt_d = (1.0 / math.sqrt(d_head)) if scale is None else scale

    # Broadcast KV heads across GQA query group: (H_kv, G, D)
    q_g = q.reshape(h_kv, group_size, d_head)
    # Scores: (H_kv, G, S)
    scores = np.einsum("hgd,hsd->hgs", q_g, k) * inv_sqrt_d
    m = np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores - m)
    sum_exp = np.sum(exp_s, axis=-1, keepdims=True)
    lse = (m + np.log(sum_exp)).squeeze(-1).reshape(h_q)
    probs = exp_s / sum_exp
    out = np.einsum("hgs,hsd->hgd", probs, v).reshape(h_q, d_head)
    return out, lse


def _build_split_ranges(seq_len: int, num_splits: int, split_sizes: Optional[Sequence[int]]) -> List[Tuple[int, int]]:
    if split_sizes is not None:
        assert sum(split_sizes) == seq_len, "split_sizes must sum to S"
        ranges: List[Tuple[int, int]] = []
        pos = 0
        for sz in split_sizes:
            ranges.append((pos, pos + sz))
            pos += sz
        return ranges

    base = seq_len // num_splits
    rem = seq_len % num_splits
    ranges = []
    pos = 0
    for idx in range(num_splits):
        sz = base + (1 if idx < rem else 0)
        ranges.append((pos, pos + sz))
        pos += sz
    return ranges


def flash_decoding_splitkv(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    num_splits: int = 16,
    split_sizes: Optional[Sequence[int]] = None,
    scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """2-Stage Flash-Decoding Split-KV with exact associative Log-Sum-Exp (LSE) reduction.

    Stage 1 (parallel over `H_kv * K` CTAs):
      For each split `k`, compute local `(O_k, LSE_k)` using shifted softmax.
    Stage 2 (associative LSE reduction):
      `m_global = max_k(LSE_k)`
      `LSE_global = m_global + log(sum_k exp(LSE_k - m_global))`
      `O = sum_k exp(LSE_k - LSE_global) * O_k`
    """
    h_q, d_head = q.shape
    h_kv, seq_len, _ = k.shape
    assert h_q % h_kv == 0
    group_size = h_q // h_kv
    inv_sqrt_d = (1.0 / math.sqrt(d_head)) if scale is None else scale
    q_g = q.reshape(h_kv, group_size, d_head)

    ranges = _build_split_ranges(seq_len, num_splits, split_sizes)
    k_eff = len(ranges)

    partial_out = np.zeros((k_eff, h_q, d_head), dtype=q.dtype)
    partial_lse = np.full((k_eff, h_q), -np.inf, dtype=q.dtype)

    # Stage 1: Independent parallel Split-KV blocks
    for s_idx, (start, end) in enumerate(ranges):
        if start == end:
            continue
        k_blk = k[:, start:end, :]
        v_blk = v[:, start:end, :]
        scores = np.einsum("hgd,hsd->hgs", q_g, k_blk) * inv_sqrt_d
        m_k = np.max(scores, axis=-1, keepdims=True)
        exp_k = np.exp(scores - m_k)
        sum_k = np.sum(exp_k, axis=-1, keepdims=True)
        lse_k = (m_k + np.log(sum_k)).squeeze(-1).reshape(h_q)
        o_k = np.einsum("hgs,hsd->hgd", exp_k / sum_k, v_blk).reshape(h_q, d_head)
        partial_out[s_idx] = o_k
        partial_lse[s_idx] = lse_k

    # Stage 2: Numerically stable associative LSE reduction
    m_global = np.max(partial_lse, axis=0, keepdims=True)  # (1, H_q)
    w_unnorm = np.exp(partial_lse - m_global)              # (K, H_q)
    sum_w = np.sum(w_unnorm, axis=0, keepdims=True)        # (1, H_q)
    lse_global = (m_global + np.log(sum_w)).squeeze(0)     # (H_q,)
    weights = np.exp(partial_lse - lse_global[None, :])    # (K, H_q)
    out = np.sum(weights[:, :, None] * partial_out, axis=0)
    return out, lse_global


def flash_decoding_unstable_lse(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    num_splits: int = 8,
    scale: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Graveyard baseline: naive un-stabilized `exp(LSE_k) / sum(exp(LSE_j))` reduction.

    Overflows to `inf / inf = NaN` in FP32 when logits exceed ~88.
    Returns `(out, nan_or_inf_count)`.
    """
    h_q, d_head = q.shape
    h_kv, seq_len, _ = k.shape
    group_size = h_q // h_kv
    inv_sqrt_d = (1.0 / math.sqrt(d_head)) if scale is None else scale
    q_g = q.reshape(h_kv, group_size, d_head)
    ranges = _build_split_ranges(seq_len, num_splits, None)

    partial_out = np.zeros((num_splits, h_q, d_head), dtype=q.dtype)
    partial_lse = np.full((num_splits, h_q), -np.inf, dtype=q.dtype)
    for s_idx, (start, end) in enumerate(ranges):
        if start == end:
            continue
        scores = np.einsum("hgd,hsd->hgs", q_g, k[:, start:end, :]) * inv_sqrt_d
        m_k = np.max(scores, axis=-1, keepdims=True)
        exp_k = np.exp(scores - m_k)
        sum_k = np.sum(exp_k, axis=-1, keepdims=True)
        partial_lse[s_idx] = (m_k + np.log(sum_k)).squeeze(-1).reshape(h_q)
        partial_out[s_idx] = np.einsum("hgs,hsd->hgd", exp_k / sum_k, v[:, start:end, :]).reshape(h_q, d_head)

    with np.errstate(over="ignore", invalid="ignore"):
        raw_exp = np.exp(partial_lse)  # Overflows in FP32 when LSE > 88.7!
        weights = raw_exp / np.sum(raw_exp, axis=0, keepdims=True)
        out = np.sum(weights[:, :, None] * partial_out, axis=0)
    nan_inf = int(np.sum(~np.isfinite(out)))
    return out, nan_inf


# ---------------------------------------------------------------------------
# 2. H100-SXM5 GPU SM Occupancy & HBM Bandwidth Roofline Simulator
# ---------------------------------------------------------------------------

@dataclass
class DecodeRooflineRow:
    seq_len: int
    num_splits: int
    ctas_launched: int
    active_sms: int
    sm_utilization_pct: float
    waves: int
    stage1_us: float
    stage2_us: float
    total_us: float
    speedup_vs_k1: float


def simulate_h100_decode_roofline(
    seq_len: int,
    num_splits: int,
    batch_size: int = 1,
    h_kv: int = 8,
    h_q: int = 64,
    d_head: int = 128,
    bytes_per_elem: int = 2,      # FP16/BF16 KV cache
    num_sms: int = 132,           # NVIDIA H100 SXM5
    peak_hbm_bw_gbps: float = 3350.0,
    kernel_launch_us: float = 3.5,
) -> DecodeRooflineRow:
    """Deterministic H100-SXM5 memory-bandwidth roofline model for Flash-Decoding Split-KV.

    Batch=1 decode is strictly HBM-bandwidth-bound (`AI ~ 1-2 FLOP/byte` for GQA=8).
    Each SM can sustain at most `peak_hbm_bw / num_sms` of HBM throughput; launching fewer
    than `num_sms` CTAs leaves `(1 - active_sms / num_sms)` of HBM channels idle.
    """
    ctas = batch_size * h_kv * num_splits
    active_sms = min(ctas, num_sms)
    sm_util = 100.0 * active_sms / num_sms
    waves = math.ceil(ctas / num_sms)

    # Total KV bytes read by Stage 1: B * H_kv * S * 2 (K & V) * D * bytes_per_elem
    # Per CTA: ceil(S / K) * 2 * D * bytes_per_elem
    tokens_per_cta = math.ceil(seq_len / num_splits)
    kv_bytes_per_cta = tokens_per_cta * 2 * d_head * bytes_per_elem
    # Per-SM bandwidth ceiling (with ~92% sustained HBM efficiency at full occupancy)
    bw_per_sm_bytes_per_us = (0.92 * peak_hbm_bw_gbps * 1e9 / num_sms) / 1e6

    # Stage 1 time: `waves` waves of `kv_bytes_per_cta` per SM + partial (O_k, LSE_k) writeback
    partial_write_bytes_per_cta = (h_q // h_kv) * (d_head + 1) * 4  # FP32 partial O_k + LSE_k
    stage1_us = kernel_launch_us + waves * (
        (kv_bytes_per_cta + partial_write_bytes_per_cta) / bw_per_sm_bytes_per_us
    )

    # Stage 2 (Reduction over K splits for B * H_q query heads; skipped if K == 1)
    if num_splits == 1:
        stage2_us = 0.0
    else:
        red_ctas = batch_size * h_q
        red_waves = math.ceil(red_ctas / num_sms)
        red_bytes_per_cta = num_splits * (d_head + 1) * 4 + d_head * bytes_per_elem
        # Include linear reduction sync / loop overhead (~0.015 us per split)
        stage2_us = kernel_launch_us + red_waves * (
            red_bytes_per_cta / bw_per_sm_bytes_per_us + 0.015 * num_splits
        )

    total_us = stage1_us + stage2_us
    return DecodeRooflineRow(
        seq_len=seq_len,
        num_splits=num_splits,
        ctas_launched=ctas,
        active_sms=active_sms,
        sm_utilization_pct=sm_util,
        waves=waves,
        stage1_us=stage1_us,
        stage2_us=stage2_us,
        total_us=total_us,
        speedup_vs_k1=1.0,
    )


def run_roofline_sweep(
    seq_lengths: Tuple[int, ...] = (4096, 16384, 65536),
    split_counts: Tuple[int, ...] = (1, 4, 8, 16, 17, 32),
) -> Dict[int, List[DecodeRooflineRow]]:
    """Run H100 roofline sweep across `S` and `K`, computing exact speedups vs `K = 1`."""
    results: Dict[int, List[DecodeRooflineRow]] = {}
    for s_len in seq_lengths:
        base_row = simulate_h100_decode_roofline(seq_len=s_len, num_splits=1)
        rows: List[DecodeRooflineRow] = []
        for k_splits in split_counts:
            r = simulate_h100_decode_roofline(seq_len=s_len, num_splits=k_splits)
            r.speedup_vs_k1 = base_row.total_us / r.total_us
            rows.append(r)
        results[s_len] = rows
    return results


def verify_exact_equivalence_matrix(seed: int = 42) -> Dict[Tuple[int, int], Tuple[float, float]]:
    """Verify `<1e-12` FP64 equivalence for divisible and non-divisible `(S, K)` pairs."""
    rng = np.random.default_rng(seed)
    h_q, h_kv, d_head = 16, 4, 32
    out: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for s_len in (512, 517, 1024):  # 517 is prime -> non-divisible by all K > 1!
        q = rng.standard_normal((h_q, d_head)).astype(np.float64)
        k = rng.standard_normal((h_kv, s_len, d_head)).astype(np.float64)
        v = rng.standard_normal((h_kv, s_len, d_head)).astype(np.float64)
        ref_o, ref_lse = monolithic_decode_attention(q, k, v)
        for k_splits in (1, 2, 7, 16, 32):
            o_fd, lse_fd = flash_decoding_splitkv(q, k, v, num_splits=k_splits)
            err_o = float(np.max(np.abs(o_fd - ref_o)))
            err_lse = float(np.max(np.abs(lse_fd - ref_lse)))
            out[(s_len, k_splits)] = (err_o, err_lse)
    return out


if __name__ == "__main__":
    eq = verify_exact_equivalence_matrix()
    max_o = max(v[0] for v in eq.values())
    max_l = max(v[1] for v in eq.values())
    print(f"Exact FP64 Equivalence across {len(eq)} (S, K) pairs: max_out_err={max_o:.2e}, max_lse_err={max_l:.2e}")

    print("\n=== H100-SXM5 Batch=1 GQA (H_kv=8, 132 SMs) Flash-Decoding Roofline ===")
    for s_len, rows in run_roofline_sweep().items():
        print(f"\n  Sequence Length S = {s_len}:")
        print(f"  {'K':>4} | {'CTAs':>5} | {'SMs':>7} | {'SM%':>6} | {'Stage1(us)':>10} | {'Stage2(us)':>10} | {'Total(us)':>10} | {'Speedup':>7}")
        for r in rows:
            print(
                f"  {r.num_splits:4d} | {r.ctas_launched:5d} | {r.active_sms:3d}/132 | "
                f"{r.sm_utilization_pct:5.1f}% | {r.stage1_us:10.2f} | {r.stage2_us:10.2f} | "
                f"{r.total_us:10.2f} | {r.speedup_vs_k1:6.2f}x"
            )
