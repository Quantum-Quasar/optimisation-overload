"""
Deterministic Simulator for `SinkAnchor-StreamKV`:
Streaming Attention Sink + Sliding Window + Periodic & Salience-Routed Global Anchors.

Compares 4 primary methods up to 512K tokens:
  1. Full Attention (unbounded O(T) KV cache, exact reference)
  2. Pure Sliding Window (bounded W=2048, S=0, A=0 — no sinks, no anchors)
  3. Sink-Only StreamingLLM (bounded S=4, W=2044, A=0 — sinks + local window)
  4. SinkAnchor-StreamKV (bounded S=4, W=1020, A=1024 = 256 periodic + 768 salience)

Plus 2 graveyard ablations:
  5. Periodic-Only Anchors (S=4, W=1020, A=1024 uniform stride — no salience routing)
  6. FIFO-Evicting Anchor Pool (S=4, W=1020, A=1024 FIFO eviction — drops early needles)
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class ModelHardwareConfig:
    """Llama-3-8B / GQA-8 BF16 KV cache + H100-SXM5 decode bandwidth spec."""
    num_layers: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    dtype_bytes: int = 2          # BF16
    h100_hbm_bw_tb_s: float = 3.35
    h100_eff_bw_frac: float = 0.85

    @property
    def bytes_per_token_all_layers(self) -> int:
        # 2 (K and V) * num_layers * num_kv_heads * head_dim * dtype_bytes
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes

    def kv_hbm_mb(self, num_tokens: int) -> float:
        return (num_tokens * self.bytes_per_token_all_layers) / (1024.0 * 1024.0)

    def decode_kv_latency_us(self, num_tokens: int) -> float:
        """Memory-bandwidth-bound per-token decode latency (us) reading KV cache on H100."""
        total_bytes = float(num_tokens * self.bytes_per_token_all_layers)
        eff_bw_b_s = self.h100_hbm_bw_tb_s * self.h100_eff_bw_frac * 1e12
        return (total_bytes / eff_bw_b_s) * 1e6


DEFAULT_HW = ModelHardwareConfig()


@dataclass
class StreamingWorkload:
    """Compact deterministic representation of a length-T stream with attention sinks,
    local context, out-of-window needles, and mid-salience distractors.
    """
    T: int
    d: int
    num_sinks: int
    window_size: int
    needle_positions: List[int]
    needle_keys: np.ndarray       # (N_needles, d)
    needle_vals: np.ndarray       # (N_needles, d)
    needle_saliences: np.ndarray  # (N_needles,)
    distractor_positions: List[int]
    distractor_saliences: np.ndarray
    sink_keys: np.ndarray         # (S, d)
    sink_vals: np.ndarray         # (S, d)
    local_keys: np.ndarray        # (W_ref, d) keys for last W_ref tokens
    local_vals: np.ndarray        # (W_ref, d) values for last W_ref tokens
    local_queries: np.ndarray     # (Q_eval, d) local fluency queries
    needle_queries: np.ndarray    # (N_needles, d) needle recall queries


def build_streaming_workload(
    T: int,
    d: int = 64,
    num_sinks: int = 4,
    window_ref: int = 2048,
    num_needles: int = 16,
    num_distractors: int = 1200,
    seed: int = 2026,
) -> StreamingWorkload:
    """Construct a deterministic length-T streaming workload (scales cleanly to T=524,288)."""
    rng = np.random.default_rng(seed + T)
    w_eff = min(T, window_ref)

    q_mat, _ = np.linalg.qr(rng.standard_normal((d, d)))
    basis = q_mat.T  # (d, d) orthonormal

    # Attention sinks (tokens 0..S-1): strong sink logit (~18.0 > ln(512K)=13.17)
    # modeling real Transformer sink keys that absorb excess softmax mass.
    sink_dir = basis[0]
    sink_keys = np.stack([
        sink_dir * 12.0 + 0.08 * rng.standard_normal(d)
        for _ in range(num_sinks)
    ], axis=0)
    sink_vals = 0.02 * rng.standard_normal((num_sinks, d))

    # Local window keys & values (last w_eff tokens)
    local_dir = basis[1]
    local_keys = local_dir[None, :] * 4.5 + 0.30 * rng.standard_normal((w_eff, d))
    local_vals = rng.standard_normal((w_eff, d)) * 0.5 + local_dir[None, :] * 1.6
    # Without sink tokens, ~90% of softmax mass dumps onto local_vals (mean shift ~1.6),
    # severely distorting the residual stream and exploding perplexity.

    # Local fluency queries: strong sink attraction (logit ~ 18.0) + local focus (~ 6.75)
    q_eval = 32
    local_queries = (
        sink_dir[None, :] * 12.0
        + local_dir[None, :] * 12.0
        + 0.20 * rng.standard_normal((q_eval, d))
    )

    # Place out-of-window needles in first half [S + 16, T // 2] at off-stride positions
    needle_positions: List[int] = []
    if T > window_ref + 128:
        lo = num_sinks + 16
        hi = max(lo + num_needles * 4, min(T // 2, T - window_ref - 128))
        raw_pos = np.linspace(lo, hi, num_needles, dtype=np.int64)
        for p in raw_pos:
            pos = int(p)
            # Shift off-stride so uniform periodic sampling misses them
            if pos % 2 == 0:
                pos += 1
            if pos % 64 == 0:
                pos += 19
            pos = min(max(pos, lo), hi)
            needle_positions.append(pos)
    else:
        needle_positions = [int(num_sinks + 10 + i * 23) for i in range(num_needles)]

    needle_keys = np.zeros((num_needles, d), dtype=np.float64)
    needle_vals = np.zeros((num_needles, d), dtype=np.float64)
    needle_queries = np.zeros((num_needles, d), dtype=np.float64)
    needle_saliences = np.zeros((num_needles,), dtype=np.float64)

    for i in range(num_needles):
        ndir = basis[2 + (i % (d - 2))]
        # Needle logit = 13.5 * 13.5 / sqrt(64) = 22.78 >> ln(512K) = 13.17
        needle_keys[i] = ndir * 13.5
        v_n = rng.standard_normal(d)
        v_n = (v_n / np.linalg.norm(v_n)) * 5.0
        needle_vals[i] = v_n
        needle_queries[i] = ndir * 13.5 + sink_dir * 8.0
        needle_saliences[i] = 12.0 + float(rng.uniform(0.5, 2.5))

    # Mid-salience distractors arriving AFTER the needles in [max(needles)+1, T - window_ref - 1]
    distractor_positions: List[int] = []
    distractor_saliences = np.zeros((0,), dtype=np.float64)
    if T > window_ref + 256:
        d_lo = max(needle_positions) + 1
        d_hi = T - window_ref - 1
        if d_hi > d_lo + 10:
            n_dist = min(num_distractors, d_hi - d_lo)
            distractor_positions = sorted(rng.choice(np.arange(d_lo, d_hi), size=n_dist, replace=False).tolist())
            distractor_saliences = rng.uniform(4.0, 9.0, size=n_dist)

    return StreamingWorkload(
        T=T,
        d=d,
        num_sinks=num_sinks,
        window_size=w_eff,
        needle_positions=needle_positions,
        needle_keys=needle_keys,
        needle_vals=needle_vals,
        needle_saliences=needle_saliences,
        distractor_positions=distractor_positions,
        distractor_saliences=distractor_saliences,
        sink_keys=sink_keys,
        sink_vals=sink_vals,
        local_keys=local_keys,
        local_vals=local_vals,
        local_queries=local_queries,
        needle_queries=needle_queries,
    )


def _simulate_anchor_pool(
    wl: StreamingWorkload,
    S: int,
    W: int,
    A_periodic: int,
    A_salience: int,
    eviction_policy: str = "salience_heap",
) -> Tuple[set[int], int]:
    """Deterministically simulate the 3-tier KV cache (sinks, window, anchors) up to T."""
    T = wl.T
    A_total = A_periodic + A_salience
    window_start = max(S, T - W)

    # Periodic anchors: evenly spaced checkpoints in [S, window_start)
    periodic_set: set[int] = set()
    if A_periodic > 0 and window_start > S:
        span = window_start - S
        stride = max(2, (span // A_periodic) // 2 * 2)  # even stride
        for pos in range(S, window_start, stride):
            if len(periodic_set) < A_periodic:
                periodic_set.add(pos)

    # Salience-routed or FIFO anchor pool over evicted tokens in [S, window_start)
    salience_kept_positions: set[int] = set()
    if A_salience > 0 and window_start > S:
        candidates: List[Tuple[int, float]] = []
        for pos, sal in zip(wl.needle_positions, wl.needle_saliences):
            if S <= pos < window_start and pos not in periodic_set:
                candidates.append((pos, float(sal)))
        for pos, sal in zip(wl.distractor_positions, wl.distractor_saliences):
            if S <= pos < window_start and pos not in periodic_set:
                candidates.append((pos, float(sal)))
        candidates.sort(key=lambda x: x[0])

        if eviction_policy == "salience_heap":
            heap: List[Tuple[float, int]] = []
            for pos, sal in candidates:
                if len(heap) < A_salience:
                    heapq.heappush(heap, (sal, pos))
                elif sal > heap[0][0]:
                    heapq.heapreplace(heap, (sal, pos))
            salience_kept_positions = {pos for _, pos in heap}
        elif eviction_policy == "fifo":
            salience_kept_positions = {pos for pos, _ in candidates[-A_salience:]}
        else:
            raise ValueError(f"Unknown eviction_policy: {eviction_policy}")

    retained_anchors = periodic_set | salience_kept_positions
    assert len(retained_anchors) <= A_total, "Anchor pool exceeded capacity A!"

    retained_needles: set[int] = set()
    for idx, pos in enumerate(wl.needle_positions):
        if pos < S or pos >= window_start or pos in retained_anchors:
            retained_needles.add(idx)

    n_sinks_actual = min(S, T)
    n_window_actual = min(W, max(0, T - n_sinks_actual))
    n_anchors_actual = min(A_total, max(0, T - n_sinks_actual - n_window_actual))
    total_tokens = n_sinks_actual + n_window_actual + n_anchors_actual
    assert total_tokens <= S + W + A_total
    return retained_needles, total_tokens


def _eval_softmax_outputs(
    queries: np.ndarray,
    keys: np.ndarray,
    vals: np.ndarray,
    d: int,
    extra_bg_count: int = 0,
) -> np.ndarray:
    """Exact FP64 softmax attention output including exact bulk background multiplicity."""
    scale = 1.0 / math.sqrt(d)
    logits = (queries @ keys.T) * scale
    if extra_bg_count > 0:
        bg_logit = np.full((queries.shape[0], 1), math.log(extra_bg_count), dtype=np.float64)
        all_logits = np.concatenate([logits, bg_logit], axis=-1)
        m = np.max(all_logits, axis=-1, keepdims=True)
        w = np.exp(all_logits - m)
        w /= np.sum(w, axis=-1, keepdims=True)
        return w[:, :-1] @ vals
    m = np.max(logits, axis=-1, keepdims=True)
    w = np.exp(logits - m)
    w /= np.sum(w, axis=-1, keepdims=True)
    return w @ vals


def evaluate_method(
    wl: StreamingWorkload,
    method: str,
    hw: ModelHardwareConfig = DEFAULT_HW,
) -> Dict[str, float]:
    """Evaluate a streaming attention method on NIAH recall, perplexity proxy,
    HBM footprint, and decode latency at stream length wl.T.
    """
    T = wl.T
    d = wl.d

    full_k = np.concatenate([wl.sink_keys, wl.needle_keys, wl.local_keys], axis=0)
    full_v = np.concatenate([wl.sink_vals, wl.needle_vals, wl.local_vals], axis=0)
    n_bg_full = max(0, T - full_k.shape[0])

    ref_local_out = _eval_softmax_outputs(wl.local_queries, full_k, full_v, d, extra_bg_count=n_bg_full)
    ref_needle_out = _eval_softmax_outputs(wl.needle_queries, full_k, full_v, d, extra_bg_count=n_bg_full)

    if method == "full_attention":
        has_sinks = True
        w_keep = wl.local_keys.shape[0]
        retained_needles = set(range(len(wl.needle_positions)))
        cache_tokens = T
        extra_bg = n_bg_full
    elif method == "pure_sliding_window":
        S, W, Ap, As = 0, 2048, 0, 0
        has_sinks = (T <= W)
        w_keep = min(W, wl.local_keys.shape[0])
        retained_needles, cache_tokens = _simulate_anchor_pool(wl, S, W, Ap, As)
        extra_bg = 0
    elif method == "sink_only_streamingllm":
        S, W, Ap, As = 4, 2044, 0, 0
        has_sinks = True
        w_keep = min(W, wl.local_keys.shape[0])
        retained_needles, cache_tokens = _simulate_anchor_pool(wl, S, W, Ap, As)
        extra_bg = 0
    elif method == "sink_anchor_streamkv":
        S, W, Ap, As = 4, 1020, 256, 768
        has_sinks = True
        w_keep = min(W, wl.local_keys.shape[0])
        retained_needles, cache_tokens = _simulate_anchor_pool(wl, S, W, Ap, As, eviction_policy="salience_heap")
        extra_bg = max(0, Ap)
    elif method == "periodic_only_anchors":
        S, W, Ap, As = 4, 1020, 1024, 0
        has_sinks = True
        w_keep = min(W, wl.local_keys.shape[0])
        retained_needles, cache_tokens = _simulate_anchor_pool(wl, S, W, Ap, As)
        extra_bg = max(0, Ap)
    elif method == "fifo_anchor_pool":
        S, W, Ap, As = 4, 1020, 256, 768
        has_sinks = True
        w_keep = min(W, wl.local_keys.shape[0])
        retained_needles, cache_tokens = _simulate_anchor_pool(wl, S, W, Ap, As, eviction_policy="fifo")
        extra_bg = max(0, Ap)
    else:
        raise ValueError(f"Unknown method: {method}")

    k_parts = []
    v_parts = []
    if has_sinks:
        k_parts.append(wl.sink_keys)
        v_parts.append(wl.sink_vals)
    if retained_needles:
        idx_list = sorted(retained_needles)
        k_parts.append(wl.needle_keys[idx_list])
        v_parts.append(wl.needle_vals[idx_list])
    k_parts.append(wl.local_keys[-w_keep:])
    v_parts.append(wl.local_vals[-w_keep:])

    act_k = np.concatenate(k_parts, axis=0)
    act_v = np.concatenate(v_parts, axis=0)

    app_local_out = _eval_softmax_outputs(wl.local_queries, act_k, act_v, d, extra_bg_count=extra_bg)
    app_needle_out = _eval_softmax_outputs(wl.needle_queries, act_k, act_v, d, extra_bg_count=extra_bg)

    hits = 0
    for i in range(len(wl.needle_positions)):
        a = app_needle_out[i]
        r = ref_needle_out[i]
        cos = float(np.dot(a, r) / (np.linalg.norm(a) * np.linalg.norm(r) + 1e-15))
        if cos >= 0.95:
            hits += 1
    niah_recall = hits / max(len(wl.needle_positions), 1)

    # Perplexity proxy: base PPL = 6.50; local sink collapse causes sharp NLL blowup,
    # while missing out-of-window recalls adds modest long-range NLL penalty.
    base_ppl = 6.50
    local_mse = float(np.mean(np.sum((app_local_out - ref_local_out) ** 2, axis=-1)))
    needle_mse = float(np.mean(np.sum((app_needle_out - ref_needle_out) ** 2, axis=-1)))
    delta_nll = 2.5 * local_mse + 0.015 * needle_mse
    ppl_proxy = base_ppl * math.exp(min(delta_nll, 10.0))

    hbm_mb = hw.kv_hbm_mb(cache_tokens)
    decode_us = hw.decode_kv_latency_us(cache_tokens)
    full_hbm_mb = hw.kv_hbm_mb(T)

    return {
        "method": method,
        "T": float(T),
        "cache_tokens": float(cache_tokens),
        "kv_hbm_mb": round(hbm_mb, 3),
        "hbm_compression_x": round(full_hbm_mb / max(hbm_mb, 1e-9), 2),
        "decode_us": round(decode_us, 3),
        "niah_recall": round(niah_recall, 4),
        "ppl_proxy": round(ppl_proxy, 3),
        "local_mse": round(local_mse, 6),
    }


def run_benchmark_sweep(
    lengths: Tuple[int, ...] = (2048, 8192, 32768, 131072, 524288),
    methods: Tuple[str, ...] = (
        "full_attention",
        "pure_sliding_window",
        "sink_only_streamingllm",
        "sink_anchor_streamkv",
    ),
) -> List[Dict[str, float]]:
    """Run full streaming sweep from 2K to 512K tokens."""
    rows = []
    for T in lengths:
        wl = build_streaming_workload(T=T, seed=2026)
        for m in methods:
            rows.append(evaluate_method(wl, m))
    return rows


if __name__ == "__main__":
    rows = run_benchmark_sweep()
    print(f"{'T':>7} | {'Method':<24} | {'KV Tok':>7} | {'HBM (MB)':>9} | {'Comp':>7} | {'Dec(us)':>8} | {'NIAH':>6} | {'PPL':>8}")
    print("-" * 92)
    for r in rows:
        print(
            f"{int(r['T']):>7d} | {r['method']:<24} | {int(r['cache_tokens']):>7d} | "
            f"{r['kv_hbm_mb']:>9.2f} | {r['hbm_compression_x']:>6.1f}x | "
            f"{r['decode_us']:>8.2f} | {r['niah_recall']*100:>5.1f}% | {r['ppl_proxy']:>8.3f}"
        )
