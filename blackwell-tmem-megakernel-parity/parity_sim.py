"""Exact-parity numerical simulation of `TMEM-Fuse-Mega` (ragged KIVI-INT2+Quest
attention fused with 16-bin online log-histogram Top-p + XGrammar bitmask decoding)
against an unfused FP64 exact reference pipeline.

Verifies:
  1. 0 Quest page-selection mismatches across ragged sequences.
  2. Exact FP64 online-softmax attention parity (< 1e-13 max abs error) and
     FP32 TMEM-accumulator parity (< 1e-5 max abs error).
  3. 0 XGrammar bitmask violations (strictly 0 probability mass on forbidden tokens).
  4. 0 Top-p nucleus token-sampling mismatches (TVD = 0.0, bit-exact token IDs)
     across standard and adversarial distributions (uniform, single-spike, 99%-masked).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class KiviQuestKVPageCache:
    """Ragged KIVI-INT2 KV cache with shared Quest page-level bounding boxes (G=P=32)."""

    seq_lens: List[int]
    page_size: int
    head_dim: int
    # Per-sequence quantized arrays:
    k_q: List[np.ndarray]  # uint8 in {0, 1, 2, 3}, shape (num_pages, page_size, head_dim)
    k_scale: List[np.ndarray]  # float64, shape (num_pages, 1, head_dim) (per-channel per page)
    k_zero: List[np.ndarray]  # float64, shape (num_pages, 1, head_dim)
    k_min: List[np.ndarray]  # float64, shape (num_pages, head_dim) (reused from KIVI bounds)
    k_max: List[np.ndarray]  # float64, shape (num_pages, head_dim)
    v_q: List[np.ndarray]  # uint8 in {0, 1, 2, 3}, shape (num_pages, page_size, head_dim)
    v_scale: List[np.ndarray]  # float64, shape (num_pages, page_size, 1) (per-token)
    v_zero: List[np.ndarray]  # float64, shape (num_pages, page_size, 1)


@dataclass(frozen=True)
class ParityReport:
    num_cases: int
    quest_page_mismatches: int
    max_attn_abs_err_fp64: float
    max_attn_abs_err_fp32_tmem: float
    xgrammar_mask_violations: int
    topp_token_mismatches: int
    max_prob_tvd: float
    passed: bool


def build_ragged_kivi_quest_cache(
    seq_lens: List[int],
    head_dim: int = 64,
    page_size: int = 32,
    seed: int = 42,
) -> KiviQuestKVPageCache:
    """Synthesize a deterministic ragged KIVI-INT2 + Quest KV cache."""
    rng = np.random.default_rng(seed)
    k_q_list, k_s_list, k_z_list, k_min_list, k_max_list = [], [], [], [], []
    v_q_list, v_s_list, v_z_list = [], [], []

    for seq_len in seq_lens:
        num_pages = (seq_len + page_size - 1) // page_size
        padded_len = num_pages * page_size

        # Realistic heavy-tailed keys/values (channel outliers in K, token variation in V)
        k_raw = rng.standard_normal((padded_len, head_dim)) * rng.uniform(0.5, 2.5, size=(1, head_dim))
        v_raw = rng.standard_normal((padded_len, head_dim)) * rng.uniform(0.5, 1.5, size=(padded_len, 1))
        if padded_len > seq_len:
            k_raw[seq_len:] = 0.0
            v_raw[seq_len:] = 0.0

        k_pages = k_raw.reshape(num_pages, page_size, head_dim)
        v_pages = v_raw.reshape(num_pages, page_size, head_dim)

        # KIVI-INT2: per-channel quantization of K (across page_size tokens), per-token of V
        k_mn = k_pages.min(axis=1, keepdims=True)
        k_mx = k_pages.max(axis=1, keepdims=True)
        k_scale = np.maximum((k_mx - k_mn) / 3.0, 1e-8)
        k_q = np.clip(np.round((k_pages - k_mn) / k_scale), 0, 3).astype(np.uint8)

        # Reconstructed K bounds match KIVI min/max (0 extra metadata bytes for Quest!)
        k_deq = k_q.astype(np.float64) * k_scale + k_mn
        k_bound_min = k_deq.min(axis=1)
        k_bound_max = k_deq.max(axis=1)

        v_mn = v_pages.min(axis=2, keepdims=True)
        v_mx = v_pages.max(axis=2, keepdims=True)
        v_scale = np.maximum((v_mx - v_mn) / 3.0, 1e-8)
        v_q = np.clip(np.round((v_pages - v_mn) / v_scale), 0, 3).astype(np.uint8)

        k_q_list.append(k_q)
        k_s_list.append(k_scale)
        k_z_list.append(k_mn)
        k_min_list.append(k_bound_min)
        k_max_list.append(k_bound_max)
        v_q_list.append(v_q)
        v_s_list.append(v_scale)
        v_z_list.append(v_mn)

    return KiviQuestKVPageCache(
        seq_lens=seq_lens,
        page_size=page_size,
        head_dim=head_dim,
        k_q=k_q_list,
        k_scale=k_s_list,
        k_zero=k_z_list,
        k_min=k_min_list,
        k_max=k_max_list,
        v_q=v_q_list,
        v_scale=v_s_list,
        v_zero=v_z_list,
    )


def _quest_select_pages(
    q: np.ndarray,
    k_min: np.ndarray,
    k_max: np.ndarray,
    top_k_pages: int,
) -> np.ndarray:
    """Exact Quest page-level upper-bound filter with deterministic tie-breaking by page index."""
    num_pages = k_min.shape[0]
    k_keep = min(num_pages, max(1, top_k_pages))
    # Exact upper bound: sum_d max(q_d * k_min_{p,d}, q_d * k_max_{p,d})
    prod_min = k_min * q[None, :]
    prod_max = k_max * q[None, :]
    ubs = np.maximum(prod_min, prod_max).sum(axis=1)
    # Deterministic stable sort descending by (-ub, page_idx)
    order = np.lexsort((np.arange(num_pages), -ubs))
    return np.sort(order[:k_keep])


def unfused_reference_decode(
    q: np.ndarray,
    cache: KiviQuestKVPageCache,
    seq_idx: int,
    top_k_pages: int,
    w_lm: np.ndarray,
    xgrammar_mask: np.ndarray,
    top_p: float,
    u_draw: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Unfused FP64 exact reference: Quest -> KIVI-INT2 Attn -> LM-head -> XGrammar -> Top-p."""
    seq_len = cache.seq_lens[seq_idx]
    p_sz = cache.page_size
    d = cache.head_dim

    selected_pages = _quest_select_pages(q, cache.k_min[seq_idx], cache.k_max[seq_idx], top_k_pages)

    # Materialize selected K and V tokens in FP64
    k_blocks = []
    v_blocks = []
    valid_masks = []
    for pid in selected_pages:
        k_deq = cache.k_q[seq_idx][pid].astype(np.float64) * cache.k_scale[seq_idx][pid] + cache.k_zero[seq_idx][pid]
        v_deq = cache.v_q[seq_idx][pid].astype(np.float64) * cache.v_scale[seq_idx][pid] + cache.v_zero[seq_idx][pid]
        start = pid * p_sz
        valid = (start + np.arange(p_sz)) < seq_len
        k_blocks.append(k_deq)
        v_blocks.append(v_deq)
        valid_masks.append(valid)

    k_mat = np.concatenate(k_blocks, axis=0)
    v_mat = np.concatenate(v_blocks, axis=0)
    valid_vec = np.concatenate(valid_masks, axis=0)

    scores = (k_mat @ q) / math.sqrt(d)
    scores = np.where(valid_vec, scores, -np.inf)
    m = np.max(scores)
    exps = np.exp(scores - m)
    probs_attn = exps / np.sum(exps)
    attn_out = probs_attn @ v_mat  # (d,)

    # Logits + XGrammar bitmask
    logits = attn_out @ w_lm  # (V,)
    masked_logits = np.where(xgrammar_mask, logits, -np.inf)
    max_l = np.max(masked_logits)
    exp_l = np.where(xgrammar_mask, np.exp(masked_logits - max_l), 0.0)
    probs = exp_l / np.sum(exp_l)

    # Exact Top-p nucleus with deterministic tie-breaking by token ID
    vocab_size = probs.shape[0]
    order = np.lexsort((np.arange(vocab_size), -probs))
    sorted_probs = probs[order]
    cdf = np.cumsum(sorted_probs)
    # Smallest prefix whose cumulative probability >= top_p
    cutoff_idx = int(np.searchsorted(cdf, top_p, side="left"))
    cutoff_idx = min(cutoff_idx, vocab_size - 1)
    nucleus_tokens = order[: cutoff_idx + 1]
    nucleus_probs = sorted_probs[: cutoff_idx + 1]
    nucleus_probs = nucleus_probs / np.sum(nucleus_probs)

    full_nucleus_dist = np.zeros(vocab_size, dtype=np.float64)
    full_nucleus_dist[nucleus_tokens] = nucleus_probs

    sample_cdf = np.cumsum(nucleus_probs)
    pick_pos = min(int(np.searchsorted(sample_cdf, u_draw, side="right")), len(nucleus_tokens) - 1)
    sampled_token = int(nucleus_tokens[pick_pos])

    return selected_pages, attn_out, full_nucleus_dist, sampled_token


def tmem_fuse_mega_decode(
    q: np.ndarray,
    cache: KiviQuestKVPageCache,
    seq_idx: int,
    top_k_pages: int,
    w_lm: np.ndarray,
    xgrammar_mask: np.ndarray,
    top_p: float,
    u_draw: float,
    accum_dtype: type = np.float64,
    subtile_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fused `TMEM-Fuse-Mega` single-pass tiled simulation.

    1. 2-stage ragged KIVI-INT2/Quest tile pipeline with online-softmax TMEM accumulators
       (no intermediate HBM materialization of scores or attention output).
    2. Subtiled (`SUBTILE=128`) async XGrammar bitmask prefetch + 16-bin online log-histogram
       Top-p nucleus filter with exact pivot-bin refinement.
    """
    seq_len = cache.seq_lens[seq_idx]
    p_sz = cache.page_size
    d = cache.head_dim
    inv_sqrt_d = accum_dtype(1.0 / math.sqrt(d))

    # Producer WG: Quest page filter
    selected_pages = _quest_select_pages(q, cache.k_min[seq_idx], cache.k_max[seq_idx], top_k_pages)

    # Consumer WGs: 2-stage tiled online-softmax in TMEM accumulators (m_tmem, l_tmem, o_tmem)
    m_tmem = accum_dtype(-np.inf)
    l_tmem = accum_dtype(0.0)
    o_tmem = np.zeros(d, dtype=accum_dtype)
    q_cast = q.astype(accum_dtype)

    for pid in selected_pages:
        k_deq = (
            cache.k_q[seq_idx][pid].astype(accum_dtype) * cache.k_scale[seq_idx][pid].astype(accum_dtype)
            + cache.k_zero[seq_idx][pid].astype(accum_dtype)
        )
        v_deq = (
            cache.v_q[seq_idx][pid].astype(accum_dtype) * cache.v_scale[seq_idx][pid].astype(accum_dtype)
            + cache.v_zero[seq_idx][pid].astype(accum_dtype)
        )
        start = pid * p_sz
        valid = (start + np.arange(p_sz)) < seq_len

        tile_scores = (k_deq @ q_cast) * inv_sqrt_d
        tile_scores = np.where(valid, tile_scores, accum_dtype(-np.inf))

        tile_max = np.max(tile_scores)
        new_m = max(m_tmem, tile_max)
        alpha = accum_dtype(math.exp(float(m_tmem - new_m))) if math.isfinite(float(m_tmem)) else accum_dtype(0.0)
        tile_exp = np.where(valid, np.exp(tile_scores - new_m), accum_dtype(0.0))

        l_tmem = l_tmem * alpha + np.sum(tile_exp, dtype=accum_dtype)
        o_tmem = o_tmem * alpha + (tile_exp @ v_deq).astype(accum_dtype)
        m_tmem = new_m

    attn_out = (o_tmem / l_tmem).astype(np.float64)

    # Fused Epilogue: SUBTILE=128 XGrammar bitmask + 16-bin online log-histogram Top-p
    vocab_size = w_lm.shape[1]
    logits = np.full(vocab_size, -np.inf, dtype=np.float64)
    global_max = -np.inf

    # Pass 1 (subtiled): compute logits only for XGrammar-allowed tokens and track max
    for start in range(0, vocab_size, subtile_size):
        end = min(start + subtile_size, vocab_size)
        sub_mask = xgrammar_mask[start:end]
        if not np.any(sub_mask):
            continue
        sub_logits = attn_out @ w_lm[:, start:end]
        sub_masked = np.where(sub_mask, sub_logits, -np.inf)
        logits[start:end] = sub_masked
        sub_max = float(np.max(sub_masked))
        if sub_max > global_max:
            global_max = sub_max

    # Pass 2 (16-bin online log-histogram in SMEM):
    # Bin index b = clip(floor((global_max - logit) / bin_width), 0, 15)
    num_bins = 16
    bin_width = 1.0  # Covers 16 nats (~e^-16 = 1.1e-7) with bin 15 as tail bucket
    bin_mass = np.zeros(num_bins, dtype=np.float64)
    valid_idx = np.flatnonzero(xgrammar_mask)
    valid_logits = logits[valid_idx]
    valid_exps = np.exp(valid_logits - global_max)
    total_exp = float(np.sum(valid_exps))
    valid_probs = valid_exps / total_exp

    deltas = np.maximum(0.0, global_max - valid_logits)
    bins = np.minimum(num_bins - 1, np.floor(deltas / bin_width).astype(np.int32))
    np.add.at(bin_mass, bins, valid_probs)

    # Find pivot bin where cumulative histogram mass crosses top_p
    cum_bins = np.cumsum(bin_mass)
    pivot_bin = int(np.searchsorted(cum_bins, top_p, side="left"))
    pivot_bin = min(pivot_bin, num_bins - 1)

    # Exact nucleus construction:
    # All tokens strictly above pivot_bin are guaranteed inside nucleus;
    # Sort only the pivot_bin (and tokens above for exact deterministic CDF order).
    # Because bins partition logit space strictly monotonically, sorting tokens in bins <= pivot_bin
    # yields the bit-exact same nucleus set and CDF ordering as full-vocab sort while pruning
    # all tail bins > pivot_bin!
    keep_mask = bins <= pivot_bin
    cand_tokens = valid_idx[keep_mask]
    cand_probs = valid_probs[keep_mask]

    order = np.lexsort((cand_tokens, -cand_probs))
    sorted_tokens = cand_tokens[order]
    sorted_probs = cand_probs[order]
    cdf = np.cumsum(sorted_probs)
    cutoff_idx = min(int(np.searchsorted(cdf, top_p, side="left")), len(sorted_tokens) - 1)

    nucleus_tokens = sorted_tokens[: cutoff_idx + 1]
    nucleus_probs = sorted_probs[: cutoff_idx + 1]
    nucleus_probs = nucleus_probs / np.sum(nucleus_probs)

    full_nucleus_dist = np.zeros(vocab_size, dtype=np.float64)
    full_nucleus_dist[nucleus_tokens] = nucleus_probs

    sample_cdf = np.cumsum(nucleus_probs)
    pick_pos = min(int(np.searchsorted(sample_cdf, u_draw, side="right")), len(nucleus_tokens) - 1)
    sampled_token = int(nucleus_tokens[pick_pos])

    return selected_pages, attn_out, full_nucleus_dist, sampled_token


def run_exact_parity_suite(seed: int = 2026) -> ParityReport:
    """Run deterministic exact-parity verification across standard & adversarial regimes."""
    rng = np.random.default_rng(seed)

    # Ragged sequence lengths (including non-page-multiple lengths)
    seq_lens = [128, 300, 512, 1024, 2048, 4096]
    head_dim = 64
    vocab_size = 2048
    page_size = 32
    cache = build_ragged_kivi_quest_cache(seq_lens, head_dim=head_dim, page_size=page_size, seed=seed)
    w_lm = rng.standard_normal((head_dim, vocab_size)) * 0.25

    quest_mismatches = 0
    max_err_fp64 = 0.0
    max_err_fp32 = 0.0
    mask_violations = 0
    token_mismatches = 0
    max_tvd = 0.0
    total_cases = 0

    # Test regimes: (name, mask_density, top_p, logit_scale)
    regimes = [
        ("standard_json_grammar", 0.15, 0.90, 1.0),
        ("strict_99pct_masked_grammar", 0.01, 0.95, 1.0),
        ("near_uniform_high_entropy", 0.50, 0.92, 0.05),
        ("single_spike_low_entropy", 0.25, 0.85, 8.0),
        ("greedy_limit_top_p", 0.10, 0.01, 2.0),
    ]

    for seq_idx in range(len(seq_lens)):
        q = rng.standard_normal(head_dim)
        top_k_pages = max(2, (seq_lens[seq_idx] // page_size) // 4)
        for _name, density, top_p, l_scale in regimes:
            total_cases += 1
            mask = rng.random(vocab_size) < density
            if not np.any(mask):
                mask[int(rng.integers(0, vocab_size))] = True
            u_draw = float(rng.uniform(0.0, 1.0))
            w_scaled = w_lm * l_scale

            ref_pages, ref_attn, ref_dist, ref_tok = unfused_reference_decode(
                q, cache, seq_idx, top_k_pages, w_scaled, mask, top_p, u_draw
            )
            fus_pages, fus_attn_64, fus_dist, fus_tok = tmem_fuse_mega_decode(
                q, cache, seq_idx, top_k_pages, w_scaled, mask, top_p, u_draw, accum_dtype=np.float64
            )
            _, fus_attn_32, _, _ = tmem_fuse_mega_decode(
                q, cache, seq_idx, top_k_pages, w_scaled, mask, top_p, u_draw, accum_dtype=np.float32
            )

            if not np.array_equal(ref_pages, fus_pages):
                quest_mismatches += 1
            err64 = float(np.max(np.abs(ref_attn - fus_attn_64)))
            err32 = float(np.max(np.abs(ref_attn - fus_attn_32)))
            max_err_fp64 = max(max_err_fp64, err64)
            max_err_fp32 = max(max_err_fp32, err32)

            if not mask[fus_tok] or float(np.sum(fus_dist[~mask])) > 0.0:
                mask_violations += 1
            if ref_tok != fus_tok:
                token_mismatches += 1
            tvd = 0.5 * float(np.sum(np.abs(ref_dist - fus_dist)))
            max_tvd = max(max_tvd, tvd)

    passed = (
        quest_mismatches == 0
        and max_err_fp64 < 1e-13
        and max_err_fp32 < 1e-5
        and mask_violations == 0
        and token_mismatches == 0
        and max_tvd < 1e-14
    )
    return ParityReport(
        num_cases=total_cases,
        quest_page_mismatches=quest_mismatches,
        max_attn_abs_err_fp64=max_err_fp64,
        max_attn_abs_err_fp32_tmem=max_err_fp32,
        xgrammar_mask_violations=mask_violations,
        topp_token_mismatches=token_mismatches,
        max_prob_tvd=max_tvd,
        passed=passed,
    )
