"""
Pathway B: Permanent KV Eviction (StreamingLLM, H2O, SnapKV) vs.
Recoverable Query-Aware Page Selection (Quest).

Quantifies exact needle/topic recall, attention-output L2 & cosine error,
passkey retrieval accuracy, HBM bandwidth saved, and HBM capacity saved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

from .harness import StressContext, cosine_sim, exact_attention, rel_l2_error, softmax


@dataclass
class EvictionResult:
    method: str
    regime: str
    seq_len: int
    budget: int
    rel_l2_error: float
    cosine_sim: float
    target_token_recall: float
    target_mass_captured: float
    passkey_hit: Optional[bool]
    hbm_capacity_saved_pct: float
    hbm_bandwidth_saved_pct: float
    extra_meta_bytes: int = 0


def _streaming_llm_indices(N: int, budget: int, n_sink: int) -> np.ndarray:
    """StreamingLLM: retain initial n_sink tokens + most recent (budget - n_sink) tokens."""
    budget = min(budget, N)
    sinks = np.arange(min(n_sink, budget), dtype=np.int64)
    rem = budget - len(sinks)
    if rem <= 0:
        return sinks
    recent = np.arange(max(len(sinks), N - rem), N, dtype=np.int64)
    return np.unique(np.concatenate([sinks, recent]))


def _h2o_indices(
    K: np.ndarray,
    turn1_queries: np.ndarray,
    budget: int,
    n_sink: int,
    recent_frac: float = 0.5,
) -> np.ndarray:
    """
    H2O (Heavy-Hitter Oracle): retain n_sink + recent window + top cumulative-attention
    tokens computed over prior decode history (`turn1_queries`).
    """
    N, d = K.shape
    budget = min(budget, N)
    sinks = np.arange(min(n_sink, budget), dtype=np.int64)
    rem = budget - len(sinks)
    n_recent = max(1, int(rem * recent_frac))
    n_hh = rem - n_recent

    recent_start = max(len(sinks), N - n_recent)
    recent = np.arange(recent_start, N, dtype=np.int64)

    if n_hh <= 0 or recent_start <= len(sinks):
        return np.unique(np.concatenate([sinks, recent]))

    # Cumulative attention mass across Turn-1 queries
    # logits: (T1, N)
    logits = (turn1_queries @ K.T) / np.sqrt(d)
    weights = softmax(logits, axis=-1)
    cum_scores = np.sum(weights, axis=0)

    # Mask out already-retained sinks and recent window
    cand_indices = np.arange(len(sinks), recent_start, dtype=np.int64)
    cand_scores = cum_scores[cand_indices]
    k_pick = min(n_hh, len(cand_indices))
    top_local = np.argpartition(cand_scores, -k_pick)[-k_pick:]
    hh = cand_indices[top_local]

    return np.sort(np.unique(np.concatenate([sinks, hh, recent])))


def _max_pool_1d(x: np.ndarray, kernel_size: int = 7) -> np.ndarray:
    """1D max pooling with same-length edge padding (as in SnapKV)."""
    pad = kernel_size // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    # Sliding window max using stride tricks
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel_size)
    return np.max(windows, axis=-1)


def _snapkv_indices(
    K: np.ndarray,
    obs_queries: np.ndarray,
    budget: int,
    n_sink: int,
    pool_kernel: int = 7,
) -> np.ndarray:
    """
    SnapKV: one-time post-prefill eviction using pooled attention scores
    from the observation window (`obs_queries`, last W prompt tokens).
    """
    N, d = K.shape
    budget = min(budget, N)
    obs_w = obs_queries.shape[0]
    sinks = np.arange(min(n_sink, budget), dtype=np.int64)
    obs_start = max(len(sinks), N - obs_w)
    obs_idx = np.arange(obs_start, N, dtype=np.int64)

    n_prefix = budget - len(sinks) - len(obs_idx)
    if n_prefix <= 0 or obs_start <= len(sinks):
        return np.sort(np.unique(np.concatenate([sinks, obs_idx])))

    prefix_K = K[len(sinks) : obs_start]
    logits = (obs_queries @ prefix_K.T) / np.sqrt(d)
    weights = softmax(logits, axis=-1)
    mean_scores = np.mean(weights, axis=0)
    pooled_scores = _max_pool_1d(mean_scores, kernel_size=pool_kernel)

    k_pick = min(n_prefix, len(pooled_scores))
    top_local = np.argpartition(pooled_scores, -k_pick)[-k_pick:]
    chosen_prefix = len(sinks) + top_local

    return np.sort(np.unique(np.concatenate([sinks, chosen_prefix, obs_idx])))


class QuestIndex:
    """
    Quest: Query-Aware Recoverable Page Selection.
    Retains full FP16 KV cache in memory + per-page element-wise min/max Key envelopes.
    """

    def __init__(self, K: np.ndarray, page_size: int = 16):
        self.N, self.d = K.shape
        self.page_size = page_size
        self.num_pages = (self.N + page_size - 1) // page_size

        self.k_min = np.empty((self.num_pages, self.d), dtype=np.float32)
        self.k_max = np.empty((self.num_pages, self.d), dtype=np.float32)
        for p in range(self.num_pages):
            s = p * page_size
            e = min(self.N, s + page_size)
            block = K[s:e]
            self.k_min[p] = np.min(block, axis=0)
            self.k_max[p] = np.max(block, axis=0)

    def upper_bound_scores(self, q: np.ndarray) -> np.ndarray:
        """
        Exact element-wise upper bound on max_{i in page p} (q^T k_i):
            score(p) = sum_j max(q_j * k_min[p, j], q_j * k_max[p, j])
        """
        prod_min = self.k_min * q[None, :]
        prod_max = self.k_max * q[None, :]
        return np.sum(np.maximum(prod_min, prod_max), axis=-1)

    def select_indices(self, q: np.ndarray, budget: int) -> Tuple[np.ndarray, int]:
        """Select top-K pages (always keeping sink page 0 and last local page)."""
        k_pages = max(2, min(self.num_pages, budget // self.page_size))
        scores = self.upper_bound_scores(q)

        # Force-include page 0 (sinks) and last page (most recent local tokens)
        must_keep = {0, self.num_pages - 1}
        rem_pages = k_pages - len(must_keep)
        if rem_pages > 0:
            masked_scores = scores.copy()
            for p in must_keep:
                masked_scores[p] = -np.inf
            top_extra = np.argpartition(masked_scores, -rem_pages)[-rem_pages:]
            selected_pages = np.sort(np.unique(np.concatenate([list(must_keep), top_extra])))
        else:
            selected_pages = np.array(sorted(must_keep), dtype=np.int64)

        idx_list = []
        for p in selected_pages:
            s = int(p) * self.page_size
            e = min(self.N, s + self.page_size)
            idx_list.append(np.arange(s, e, dtype=np.int64))
        return np.concatenate(idx_list), len(selected_pages)

    def memory_accounting(self, selected_tokens: int) -> Tuple[float, float, int]:
        """
        Returns:
            capacity_saved_pct: negative because Quest keeps FULL FP16 KV + FP16 min/max envelopes
            bandwidth_saved_pct: savings per decode step including reading all page envelopes
            extra_meta_bytes: bytes of FP16 (k_min, k_max) metadata
        """
        full_kv_bytes = 2 * self.N * self.d * 2  # K and V in FP16
        meta_bytes = 2 * self.num_pages * self.d * 2  # k_min and k_max in FP16
        total_cap_bytes = full_kv_bytes + meta_bytes
        cap_saved_pct = 100.0 * (1.0 - total_cap_bytes / full_kv_bytes)

        decode_read_bytes = meta_bytes + 2 * selected_tokens * self.d * 2
        bw_saved_pct = 100.0 * (1.0 - decode_read_bytes / full_kv_bytes)
        return cap_saved_pct, bw_saved_pct, meta_bytes


def evaluate_eviction_suite(
    ctx: StressContext,
    budget: int = 1024,
    quest_page_sizes: Tuple[int, ...] = (16, 32, 64),
) -> Dict[str, EvictionResult]:
    """
    Run StreamingLLM, H2O, SnapKV, and Quest across all 3 query regimes:
      (i) local_decay
      (ii) niah (buried needle)
      (iii) topic_shift (Turn-2 shift from Topic A to Topic B)
    """
    N, d = ctx.K.shape
    n_sink = ctx.config.n_sink

    # Precompute static evicted index sets
    idx_streaming = _streaming_llm_indices(N, budget, n_sink)
    idx_h2o = _h2o_indices(ctx.K, ctx.turn1_queries, budget, n_sink)
    idx_snapkv = _snapkv_indices(ctx.K, ctx.obs_queries, budget, n_sink)
    quest_indices = {p: QuestIndex(ctx.K, page_size=p) for p in quest_page_sizes}

    regimes = [
        ("local_decay", ctx.q_local, np.arange(N - ctx.config.local_window, N)),
        ("niah", ctx.q_niah, ctx.needle_indices),
        ("topic_shift", ctx.q_topic_shift, ctx.topic_b_indices),
    ]

    results: Dict[str, EvictionResult] = {}

    for regime_name, q, target_idx in regimes:
        exact_out, exact_w, _ = exact_attention(q, ctx.K, ctx.V)
        exact_target_mass = float(np.sum(exact_w[target_idx]))
        target_set = set(int(i) for i in target_idx)

        def _score(method_name: str, sel_idx: np.ndarray, cap_saved: float, bw_saved: float, meta_b: int):
            approx_out, _, _ = exact_attention(q, ctx.K, ctx.V, indices=sel_idx)
            kept_targets = [int(i) for i in sel_idx if int(i) in target_set]
            tok_recall = len(kept_targets) / max(len(target_set), 1)
            # Fraction of true target attention mass retained in sel_idx
            mass_captured = float(np.sum(exact_w[kept_targets])) / (exact_target_mass + 1e-12) if kept_targets else 0.0

            passkey_hit = None
            if regime_name == "niah":
                # Check if output aligns closer to true needle value than random baseline
                passkey_hit = cosine_sim(approx_out, ctx.needle_value_proto) > 0.65

            results[f"{method_name}|{regime_name}"] = EvictionResult(
                method=method_name,
                regime=regime_name,
                seq_len=N,
                budget=budget,
                rel_l2_error=rel_l2_error(approx_out, exact_out),
                cosine_sim=cosine_sim(approx_out, exact_out),
                target_token_recall=tok_recall,
                target_mass_captured=mass_captured,
                passkey_hit=passkey_hit,
                hbm_capacity_saved_pct=cap_saved,
                hbm_bandwidth_saved_pct=bw_saved,
                extra_meta_bytes=meta_b,
            )

        static_saved = 100.0 * (1.0 - budget / N)
        _score("StreamingLLM", idx_streaming, static_saved, static_saved, 0)
        _score("H2O", idx_h2o, static_saved, static_saved, 0)
        _score("SnapKV", idx_snapkv, static_saved, static_saved, 0)

        for p_size, q_idx in quest_indices.items():
            sel_idx, _ = q_idx.select_indices(q, budget)
            cap_saved, bw_saved, meta_b = q_idx.memory_accounting(len(sel_idx))
            _score(f"Quest(P={p_size})", sel_idx, cap_saved, bw_saved, meta_b)

    return results
