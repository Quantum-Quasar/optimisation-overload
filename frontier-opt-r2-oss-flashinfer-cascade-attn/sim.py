"""Cascade Attention (Multi-Level Shared-Prefix LSE-Merging Attention) Simulator.

Extracted from `flashinfer-ai/flashinfer` (commit `a0c02d1`):
  - `flashinfer/cascade.py`: `merge_state`, `merge_state_in_place`, `MultiLevelCascadeAttentionWrapper`
  - `include/flashinfer/attention/cascade.cuh`: `MergeStateKernel` (base-2 LSE with max-shift & empty-state guard)

Implements:
  1. Exact FP64 standard per-query attention vs 2-level & 3-level Cascade Attention with LSE merging.
  2. Exact numerical equivalence verification (`max_abs_err < 1e-12` in FP64) + empty-state `-inf` NaN guard.
  3. Exact KV HBM traffic reduction & H100 SXM decode attention latency speedup across `B = 1..128`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Hardware & Llama-3-70B-class GQA decode attention parameters (H100 SXM)
HBM_BW_GBS = 3350.0          # H100 SXM peak HBM3 bandwidth (GB/s)
HBM_EFF = 0.85               # Effective attention kernel HBM utilization
N_Q_HEADS = 64
N_KV_HEADS = 8
HEAD_DIM = 128
KV_DTYPE_BYTES = 2           # FP16/BF16 KV cache (2 B/elem)
# Per-token KV bytes across all KV heads (K + V): 2 * n_kv_heads * head_dim * dtype_bytes
KV_BYTES_PER_TOKEN_PER_LAYER = 2 * N_KV_HEADS * HEAD_DIM * KV_DTYPE_BYTES  # 4096 B/tok/layer
MERGE_KERNEL_OVERHEAD_US = 12.0   # Extra kernel launch + (O, LSE) read/write per cascade merge level
BATCHED_GEMM_COMPUTE_TFLOPS = 989.0 * 0.65  # Effective FP16 Tensor Core TFLOPS on H100


def attention_segment_fp64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP64 scaled dot-product attention returning `(O, LSE_base2)`.

    Args:
        q: [B, H, D] float64
        k: [L, H, D] float64 (broadcast across B) OR [B, L, H, D] float64
        v: [L, H, D] float64 (broadcast across B) OR [B, L, H, D] float64
    Returns:
        out: [B, H, D] float64
        lse_base2: [B, H] float64 (base-2 logsumexp matching FlashInfer `cascade.cuh`)
    """
    b, h, d = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(float(d))

    if k.ndim == 3:
        seq_len = k.shape[0]
        if seq_len == 0:
            return np.zeros((b, h, d), dtype=np.float64), np.full((b, h), -np.inf, dtype=np.float64)
        # Batched GEMM over shared KV: [B, H, D] x [L, H, D] -> [B, H, L]
        scores = np.einsum("bhd,lhd->bhl", q, k, optimize=True) * scale
        m = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - m)
        denom = np.sum(exp_scores, axis=-1, keepdims=True)
        probs = exp_scores / denom
        out = np.einsum("bhl,lhd->bhd", probs, v, optimize=True)
        lse_e = np.squeeze(m, axis=-1) + np.log(np.squeeze(denom, axis=-1))
        return out, lse_e / math.log(2.0)

    if k.ndim == 4:
        seq_len = k.shape[1]
        if seq_len == 0:
            return np.zeros((b, h, d), dtype=np.float64), np.full((b, h), -np.inf, dtype=np.float64)
        scores = np.einsum("bhd,blhd->bhl", q, k, optimize=True) * scale
        m = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - m)
        denom = np.sum(exp_scores, axis=-1, keepdims=True)
        probs = exp_scores / denom
        out = np.einsum("bhl,blhd->bhd", probs, v, optimize=True)
        lse_e = np.squeeze(m, axis=-1) + np.log(np.squeeze(denom, axis=-1))
        return out, lse_e / math.log(2.0)

    raise ValueError(f"Unsupported k.ndim={k.ndim}")


def merge_state_fp64(
    v_a: np.ndarray,
    s_a: np.ndarray,
    v_b: np.ndarray,
    s_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FlashInfer `MergeStateKernel` associative LSE merge in FP64 (base-2 LSE).

    Handles empty segments (`s = -inf`) cleanly without NaN via the `s_max` shift and `d_sum > 0` guard.
    """
    s_max = np.maximum(s_a, s_b)
    with np.errstate(invalid="ignore", divide="ignore"):
        # Guard against (-inf) - (-inf) = NaN when both states are empty
        diff_a = np.where(np.isneginf(s_a), -np.inf, s_a - s_max)
        diff_b = np.where(np.isneginf(s_b), -np.inf, s_b - s_max)

        w_a = np.exp2(diff_a)
        w_b = np.exp2(diff_b)
        d_sum = w_a + w_b

        safe_d = np.where(d_sum > 0.0, d_sum, 1.0)
        a_scale = np.where(d_sum > 0.0, w_a / safe_d, 0.0)[..., None]
        b_scale = np.where(d_sum > 0.0, w_b / safe_d, 0.0)[..., None]

        v_merged = a_scale * v_a + b_scale * v_b
        s_merged = np.where(d_sum > 0.0, np.log2(safe_d) + s_max, -np.inf)
    return v_merged, s_merged


def cascade_2level_fp64(
    q: np.ndarray,
    k_shared: np.ndarray,
    v_shared: np.ndarray,
    k_unique: np.ndarray,
    v_unique: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """2-level Cascade Attention: batched shared-prefix GEMM + per-query unique suffix + LSE merge."""
    o_shared, lse_shared = attention_segment_fp64(q, k_shared, v_shared)
    o_unique, lse_unique = attention_segment_fp64(q, k_unique, v_unique)
    return merge_state_fp64(o_shared, lse_shared, o_unique, lse_unique)


def cascade_3level_fp64(
    q: np.ndarray,
    k_sys: np.ndarray,
    v_sys: np.ndarray,
    k_doc_groups: np.ndarray,
    v_doc_groups: np.ndarray,
    group_ids: np.ndarray,
    k_unique: np.ndarray,
    v_unique: np.ndarray,
    merge_order: str = "left",
) -> tuple[np.ndarray, np.ndarray]:
    """3-level Cascade Attention: Level 0 (global system) + Level 1 (G RAG doc groups) + Level 2 (unique)."""
    b, h, d = q.shape
    o_sys, lse_sys = attention_segment_fp64(q, k_sys, v_sys)

    o_doc = np.zeros((b, h, d), dtype=np.float64)
    lse_doc = np.full((b, h), -np.inf, dtype=np.float64)
    num_groups = k_doc_groups.shape[0]
    for g in range(num_groups):
        idx = np.where(group_ids == g)[0]
        if idx.size > 0:
            og, lg = attention_segment_fp64(q[idx], k_doc_groups[g], v_doc_groups[g])
            o_doc[idx] = og
            lse_doc[idx] = lg

    o_uniq, lse_uniq = attention_segment_fp64(q, k_unique, v_unique)

    if merge_order == "left":
        o_01, lse_01 = merge_state_fp64(o_sys, lse_sys, o_doc, lse_doc)
        return merge_state_fp64(o_01, lse_01, o_uniq, lse_uniq)
    o_12, lse_12 = merge_state_fp64(o_doc, lse_doc, o_uniq, lse_uniq)
    return merge_state_fp64(o_sys, lse_sys, o_12, lse_12)


def verify_numerical_equivalence(seed: int = 42) -> dict[str, float]:
    """Verify <1e-12 FP64 equivalence for 2-level, 3-level (both merge orders), and empty states."""
    rng = np.random.default_rng(seed)
    b, h, d = 8, 4, 32
    l_sys, l_doc, l_uniq = 64, 48, 24
    num_groups = 2

    q = rng.standard_normal((b, h, d))
    k_sys = rng.standard_normal((l_sys, h, d))
    v_sys = rng.standard_normal((l_sys, h, d))
    k_doc_groups = rng.standard_normal((num_groups, l_doc, h, d))
    v_doc_groups = rng.standard_normal((num_groups, l_doc, h, d))
    group_ids = np.array([i % num_groups for i in range(b)], dtype=np.int64)
    k_uniq = rng.standard_normal((b, l_uniq, h, d))
    v_uniq = rng.standard_normal((b, l_uniq, h, d))

    # 2-level reference vs cascade
    k_full_2 = np.concatenate([np.broadcast_to(k_sys[None], (b, l_sys, h, d)), k_uniq], axis=1)
    v_full_2 = np.concatenate([np.broadcast_to(v_sys[None], (b, l_sys, h, d)), v_uniq], axis=1)
    ref_o2, ref_lse2 = attention_segment_fp64(q, k_full_2, v_full_2)
    cas_o2, cas_lse2 = cascade_2level_fp64(q, k_sys, v_sys, k_uniq, v_uniq)
    err_2l_o = float(np.max(np.abs(ref_o2 - cas_o2)))
    err_2l_lse = float(np.max(np.abs(ref_lse2 - cas_lse2)))

    # 3-level reference vs cascade (left-associative & right-associative)
    k_doc_exp = k_doc_groups[group_ids]
    v_doc_exp = v_doc_groups[group_ids]
    k_full_3 = np.concatenate(
        [np.broadcast_to(k_sys[None], (b, l_sys, h, d)), k_doc_exp, k_uniq],
        axis=1,
    )
    v_full_3 = np.concatenate(
        [np.broadcast_to(v_sys[None], (b, l_sys, h, d)), v_doc_exp, v_uniq],
        axis=1,
    )
    ref_o3, ref_lse3 = attention_segment_fp64(q, k_full_3, v_full_3)
    cas_o3_l, cas_lse3_l = cascade_3level_fp64(
        q, k_sys, v_sys, k_doc_groups, v_doc_groups, group_ids, k_uniq, v_uniq, merge_order="left"
    )
    cas_o3_r, cas_lse3_r = cascade_3level_fp64(
        q, k_sys, v_sys, k_doc_groups, v_doc_groups, group_ids, k_uniq, v_uniq, merge_order="right"
    )
    err_3l_o = float(np.max(np.abs(ref_o3 - cas_o3_l)))
    err_3l_lse = float(np.max(np.abs(ref_lse3 - cas_lse3_l)))
    err_assoc = float(np.max(np.abs(cas_o3_l - cas_o3_r)))

    # Empty-state guard check (merging two empty states must return 0.0 and -inf, no NaN)
    z_v = np.zeros((2, h, d), dtype=np.float64)
    z_s = np.full((2, h), -np.inf, dtype=np.float64)
    m_v, m_s = merge_state_fp64(z_v, z_s, z_v, z_s)
    empty_guard_ok = float(not np.isnan(m_v).any() and np.all(m_v == 0.0) and np.all(np.isneginf(m_s)))

    return {
        "max_err_2level_out": err_2l_o,
        "max_err_2level_lse": err_2l_lse,
        "max_err_3level_out": err_3l_o,
        "max_err_3level_lse": err_3l_lse,
        "max_err_assoc_lr": err_assoc,
        "empty_guard_ok": empty_guard_ok,
    }


@dataclass(frozen=True)
class CascadePerfPoint:
    batch_size: int
    std_kv_tokens_read: int
    cas2_kv_tokens_read: int
    cas3_kv_tokens_read: int
    cas2_hbm_reduction_x: float
    cas3_hbm_reduction_x: float
    std_latency_us: float
    cas2_latency_us: float
    cas3_latency_us: float
    cas2_speedup_x: float
    cas3_speedup_x: float


def _attn_latency_us(kv_tokens_read: int, total_qk_tokens: int, num_merges: int) -> float:
    """Single-layer H100 SXM decode attention roofline latency (us)."""
    eff_bw_b_per_us = (HBM_BW_GBS * HBM_EFF) * 1e3  # GB/s -> B/us
    kv_bytes = float(kv_tokens_read * KV_BYTES_PER_TOKEN_PER_LAYER)
    t_mem_us = kv_bytes / eff_bw_b_per_us

    # Compute FLOPs: 4 * n_q_heads * head_dim * total_qk_tokens (QK^T + PV)
    flops = 4.0 * N_Q_HEADS * HEAD_DIM * float(total_qk_tokens)
    t_comp_us = flops / (BATCHED_GEMM_COMPUTE_TFLOPS * 1e6)  # TFLOP/s = 1e6 FLOP/us

    return max(t_mem_us, t_comp_us) + float(num_merges) * MERGE_KERNEL_OVERHEAD_US


def run_batch_sweep(
    l_shared_2l: int = 8192,
    l_sys_3l: int = 4096,
    l_doc_3l: int = 4096,
    num_doc_groups: int = 4,
    l_unique: int = 256,
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128),
) -> list[CascadePerfPoint]:
    """Sweep batch sizes B=1..128 comparing Standard vs 2-Level and 3-Level Cascade Attention."""
    assert l_sys_3l + l_doc_3l == l_shared_2l
    results: list[CascadePerfPoint] = []
    for b in batch_sizes:
        g_eff = min(num_doc_groups, b)
        std_tok = b * (l_shared_2l + l_unique)
        cas2_tok = l_shared_2l + b * l_unique
        cas3_tok = l_sys_3l + g_eff * l_doc_3l + b * l_unique

        t_std = _attn_latency_us(std_tok, std_tok, num_merges=0)
        t_cas2 = _attn_latency_us(cas2_tok, std_tok, num_merges=1)
        t_cas3 = _attn_latency_us(cas3_tok, std_tok, num_merges=2)

        results.append(
            CascadePerfPoint(
                batch_size=b,
                std_kv_tokens_read=std_tok,
                cas2_kv_tokens_read=cas2_tok,
                cas3_kv_tokens_read=cas3_tok,
                cas2_hbm_reduction_x=std_tok / cas2_tok,
                cas3_hbm_reduction_x=std_tok / cas3_tok,
                std_latency_us=t_std,
                cas2_latency_us=t_cas2,
                cas3_latency_us=t_cas3,
                cas2_speedup_x=t_std / t_cas2,
                cas3_speedup_x=t_std / t_cas3,
            )
        )
    return results


if __name__ == "__main__":
    eq = verify_numerical_equivalence()
    print(
        f"FP64 Numerical Equivalence: 2-level max err = {eq['max_err_2level_out']:.2e}, "
        f"3-level max err = {eq['max_err_3level_out']:.2e}, "
        f"L/R assoc err = {eq['max_err_assoc_lr']:.2e}, "
        f"empty_guard = {bool(eq['empty_guard_ok'])}"
    )
    print()
    hdr = (
        f"{'B':>4} | {'Std KV Tok':>10} | {'2L KV Tok':>9} ({'Red':>6}) | "
        f"{'3L KV Tok':>9} ({'Red':>6}) | {'Std us':>7} | {'2L us':>6} ({'Spd':>5}) | {'3L us':>6} ({'Spd':>5})"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in run_batch_sweep():
        print(
            f"{r.batch_size:>4d} | {r.std_kv_tokens_read:>10,d} | "
            f"{r.cas2_kv_tokens_read:>9,d} ({r.cas2_hbm_reduction_x:>5.2f}x) | "
            f"{r.cas3_kv_tokens_read:>9,d} ({r.cas3_hbm_reduction_x:>5.2f}x) | "
            f"{r.std_latency_us:>7.1f} | {r.cas2_latency_us:>6.1f} ({r.cas2_speedup_x:>4.2f}x) | "
            f"{r.cas3_latency_us:>6.1f} ({r.cas3_speedup_x:>4.2f}x)"
        )
