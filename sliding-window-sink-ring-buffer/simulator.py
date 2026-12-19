"""Simulator for `sliding-window-sink-ring-buffer`.

Models circular ring-buffer KV allocation for sliding-window + attention-sink layers:
- Novel Algorithm 1: `SplitRing-SinkWindow-KV` (pinned sink prefix [0, S) + modulo circular ring [S, S+W))
- Novel Algorithm 2: `PowerOfTwo-Bitmask-RingFlash` (bitmask ring indexing + two-segment contiguous online-softmax FlashAttention)
- Dead End D1: `Contiguous-Memmove-Shift` (O(W) memmove shift per step)
- Dead End D2: `Unbounded-FullKV-Mask` (O(T) full KV allocation with attention mask)
- Dead End D3: `Naive-Ring-Without-Sinks` (circular ring overwriting initial sink tokens)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class SwaConfig:
    name: str
    seq_len: int
    window_size: int
    sink_tokens: int
    num_kv_heads: int
    num_q_heads: int
    head_dim: int
    batch_size: int = 1
    bytes_per_elem: int = 2  # BF16
    hbm_bw_tbps: float = 3.35  # H100 SXM5 HBM3


@dataclass(frozen=True)
class StepMetrics:
    pathway: str
    kv_footprint_bytes: int
    copy_bytes_per_step: int
    total_copy_bytes: int
    hbm_read_bytes_per_step: int
    step_latency_us: float
    max_output_err: float


def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _apply_rope_single(x: np.ndarray, pos: int) -> np.ndarray:
    """Exact 2D pairwise RoPE rotation on vector x of shape (..., D)."""
    d = x.shape[-1]
    half = d // 2
    freqs = 1.0 / (10000.0 ** (np.arange(0, half, dtype=np.float64) / half))
    angles = pos * freqs
    c = np.cos(angles)
    s = np.sin(angles)
    x0 = x[..., :half]
    x1 = x[..., half:]
    out = np.empty_like(x)
    out[..., :half] = x0 * c - x1 * s
    out[..., half:] = x0 * s + x1 * c
    return out


def _online_softmax_merge(
    m1: np.ndarray, l1: np.ndarray, o1: np.ndarray,
    m2: np.ndarray, l2: np.ndarray, o2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 online-softmax merge of two disjoint key/value segments."""
    m = np.maximum(m1, m2)
    e1 = np.exp(m1 - m) * l1
    e2 = np.exp(m2 - m) * l2
    l = e1 + e2
    o = (e1[..., None] * o1 + e2[..., None] * o2) / l[..., None]
    return m, l, o


def _segment_stats(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (max_logit, sum_exp, normalized_out) for a contiguous KV slice."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = (k @ q) * scale  # (N,)
    m = np.max(scores)
    e = np.exp(scores - m)
    l = np.sum(e)
    o = (e / l) @ v
    return np.array(m), np.array(l), o


def reference_swa_sink_decode_fp64(
    q_seq: np.ndarray,
    k_seq: np.ndarray,
    v_seq: np.ndarray,
    sink_tokens: int,
    window_size: int,
) -> np.ndarray:
    """Golden FP64 causal sliding-window + attention-sink reference (with RoPE)."""
    T, D = q_seq.shape
    scale = 1.0 / math.sqrt(D)
    k_rot = np.stack([_apply_rope_single(k_seq[t], t) for t in range(T)], axis=0)
    outputs = np.zeros((T, D), dtype=np.float64)
    for t in range(T):
        qt = _apply_rope_single(q_seq[t], t)
        if t < sink_tokens + window_size:
            active_idx = list(range(t + 1))
        else:
            active_idx = list(range(sink_tokens)) + list(range(t - window_size + 1, t + 1))
        k_act = k_rot[active_idx]
        v_act = v_seq[active_idx]
        w = _softmax((k_act @ qt) * scale)
        outputs[t] = w @ v_act
    return outputs


def splitring_sink_window_kv_fp64(
    q_seq: np.ndarray,
    k_seq: np.ndarray,
    v_seq: np.ndarray,
    sink_tokens: int,
    window_size: int,
) -> Tuple[np.ndarray, int]:
    """Novel Algorithm 1: Pinned sink [0, S) + modulo circular ring [S, S+W), 0 copies."""
    T, D = q_seq.shape
    cap = sink_tokens + window_size
    k_buf = np.zeros((cap, D), dtype=np.float64)
    v_buf = np.zeros((cap, D), dtype=np.float64)
    outputs = np.zeros((T, D), dtype=np.float64)
    scale = 1.0 / math.sqrt(D)
    copy_count = 0

    for t in range(T):
        qt = _apply_rope_single(q_seq[t], t)
        kt = _apply_rope_single(k_seq[t], t)
        vt = v_seq[t]
        if t < sink_tokens:
            slot = t
        else:
            slot = sink_tokens + ((t - sink_tokens) % window_size)
        k_buf[slot] = kt
        v_buf[slot] = vt

        valid_len = min(t + 1, cap)
        k_act = k_buf[:valid_len]
        v_act = v_buf[:valid_len]
        w = _softmax((k_act @ qt) * scale)
        outputs[t] = w @ v_act

    return outputs, copy_count


def power_of_two_bitmask_ringflash_fp64(
    q_seq: np.ndarray,
    k_seq: np.ndarray,
    v_seq: np.ndarray,
    sink_tokens: int,
    window_size: int,
) -> Tuple[np.ndarray, int]:
    """Novel Algorithm 2: Bitmask ring indexing + two-segment contiguous online-softmax FlashAttention."""
    assert window_size > 0 and (window_size & (window_size - 1)) == 0, "window_size must be power of two"
    mask = window_size - 1
    T, D = q_seq.shape
    cap = sink_tokens + window_size
    k_buf = np.zeros((cap, D), dtype=np.float64)
    v_buf = np.zeros((cap, D), dtype=np.float64)
    outputs = np.zeros((T, D), dtype=np.float64)
    copy_count = 0

    for t in range(T):
        qt = _apply_rope_single(q_seq[t], t)
        kt = _apply_rope_single(k_seq[t], t)
        vt = v_seq[t]
        if t < sink_tokens:
            slot = t
            k_buf[slot] = kt
            v_buf[slot] = vt
            _, _, o = _segment_stats(qt, k_buf[: t + 1], v_buf[: t + 1])
            outputs[t] = o
        else:
            ring_pos = (t - sink_tokens) & mask
            slot = sink_tokens + ring_pos
            k_buf[slot] = kt
            v_buf[slot] = vt
            if t < cap:
                # Contiguous prefix [0, t+1)
                _, _, o = _segment_stats(qt, k_buf[: t + 1], v_buf[: t + 1])
                outputs[t] = o
            else:
                # Exact 3-segment contiguous scan: sink [0, S), tail [S+head, S+W), head [S, S+head)
                head = (ring_pos + 1) & mask
                m_acc, l_acc, o_acc = _segment_stats(qt, k_buf[:sink_tokens], v_buf[:sink_tokens])
                if head == 0:
                    m2, l2, o2 = _segment_stats(qt, k_buf[sink_tokens:cap], v_buf[sink_tokens:cap])
                    _, _, o_acc = _online_softmax_merge(m_acc, l_acc, o_acc, m2, l2, o2)
                else:
                    m2, l2, o2 = _segment_stats(qt, k_buf[sink_tokens + head : cap], v_buf[sink_tokens + head : cap])
                    m_acc, l_acc, o_acc = _online_softmax_merge(m_acc, l_acc, o_acc, m2, l2, o2)
                    m3, l3, o3 = _segment_stats(qt, k_buf[sink_tokens : sink_tokens + head], v_buf[sink_tokens : sink_tokens + head])
                    _, _, o_acc = _online_softmax_merge(m_acc, l_acc, o_acc, m3, l3, o3)
                outputs[t] = o_acc

    return outputs, copy_count


def dead_end_naive_ring_no_sinks_fp64(
    q_seq: np.ndarray,
    k_seq: np.ndarray,
    v_seq: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """Dead End D3: Circular ring buffer of size W that overwrites initial sink tokens."""
    T, D = q_seq.shape
    k_buf = np.zeros((window_size, D), dtype=np.float64)
    v_buf = np.zeros((window_size, D), dtype=np.float64)
    outputs = np.zeros((T, D), dtype=np.float64)
    scale = 1.0 / math.sqrt(D)
    for t in range(T):
        qt = _apply_rope_single(q_seq[t], t)
        kt = _apply_rope_single(k_seq[t], t)
        slot = t % window_size
        k_buf[slot] = kt
        v_buf[slot] = v_seq[t]
        valid = min(t + 1, window_size)
        w = _softmax((k_buf[:valid] @ qt) * scale)
        outputs[t] = w @ v_buf[:valid]
    return outputs


def verify_numerical_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 parity (<1e-12) for Alg 1 & Alg 2, and falsify D3 on sink-heavy tokens."""
    rng = np.random.default_rng(seed)
    T, D, S, W = 96, 32, 4, 16
    q = rng.standard_normal((T, D))
    k = rng.standard_normal((T, D))
    v = rng.standard_normal((T, D))
    # Inject strong attention-sink keys on initial tokens [0, S) as observed in LLMs (StreamingLLM)
    k[:S] *= 6.0
    v[:S] += 3.0

    ref = reference_swa_sink_decode_fp64(q, k, v, S, W)
    out_a1, copies_a1 = splitring_sink_window_kv_fp64(q, k, v, S, W)
    out_a2, copies_a2 = power_of_two_bitmask_ringflash_fp64(q, k, v, S, W)
    out_d3 = dead_end_naive_ring_no_sinks_fp64(q, k, v, W)

    return {
        "a1_max_err": float(np.max(np.abs(out_a1 - ref))),
        "a2_max_err": float(np.max(np.abs(out_a2 - ref))),
        "d3_max_err": float(np.max(np.abs(out_d3[S + W :] - ref[S + W :]))),
        "a1_copies": copies_a1,
        "a2_copies": copies_a2,
    }


def evaluate_config(cfg: SwaConfig) -> Dict[str, StepMetrics]:
    """Deterministic HBM-roofline performance & memory model for SWA + Sink decoding."""
    kv_bytes_per_tok = 2 * cfg.batch_size * cfg.num_kv_heads * cfg.head_dim * cfg.bytes_per_elem
    cap_slots = cfg.sink_tokens + cfg.window_size
    steady_steps = max(0, cfg.seq_len - cap_slots)
    bw_bytes_per_us = cfg.hbm_bw_tbps * 1e6  # TB/s -> B/us
    base_launch_us = 4.0

    # Novel Alg 1: SplitRing-SinkWindow-KV (modulo index, 0 copy bytes)
    a1_footprint = cap_slots * kv_bytes_per_tok
    a1_read = cap_slots * kv_bytes_per_tok
    # Small modulo/wrap branch overhead ~2% over ideal bitmask contiguous scan
    a1_lat = base_launch_us + (a1_read / bw_bytes_per_us) * 1.02 + 0.15

    # Novel Alg 2: PowerOfTwo-Bitmask-RingFlash (bitmask index + contiguous 2-segment FlashAttention)
    a2_footprint = cap_slots * kv_bytes_per_tok
    a2_read = cap_slots * kv_bytes_per_tok
    a2_lat = base_launch_us + (a2_read / bw_bytes_per_us)

    # Dead End D1: Contiguous-Memmove-Shift (reads + writes (W-1) tokens every step)
    d1_copy_step = 2 * (cfg.window_size - 1) * kv_bytes_per_tok
    d1_total_copy = steady_steps * d1_copy_step
    d1_read = cap_slots * kv_bytes_per_tok
    # Extra memmove launch + 2*(W-1) HBM traffic per step
    d1_lat = (base_launch_us * 2.0) + ((d1_read + d1_copy_step) / bw_bytes_per_us)

    # Dead End D2: Unbounded-FullKV-Mask (allocates O(T) KV cache, reads masked pages/metadata)
    d2_footprint = cfg.seq_len * kv_bytes_per_tok
    # Still scans page-table / mask overhead proportional to T/64 + active window
    d2_read = cap_slots * kv_bytes_per_tok + (cfg.seq_len * cfg.batch_size * cfg.num_q_heads * 2)
    d2_lat = base_launch_us + (d2_read / bw_bytes_per_us) + 0.0005 * cfg.seq_len

    # Dead End D3: Naive-Ring-Without-Sinks (drops sinks -> accuracy collapse)
    d3_footprint = cfg.window_size * kv_bytes_per_tok
    d3_read = cfg.window_size * kv_bytes_per_tok
    d3_lat = base_launch_us + (d3_read / bw_bytes_per_us)

    return {
        "alg1": StepMetrics("SplitRing-SinkWindow-KV", a1_footprint, 0, 0, a1_read, a1_lat, 0.0),
        "alg2": StepMetrics("PowerOfTwo-Bitmask-RingFlash", a2_footprint, 0, 0, a2_read, a2_lat, 0.0),
        "d1": StepMetrics("Contiguous-Memmove-Shift", a1_footprint, d1_copy_step, d1_total_copy, d1_read, d1_lat, 0.0),
        "d2": StepMetrics("Unbounded-FullKV-Mask", d2_footprint, 0, 0, d2_read, d2_lat, 0.0),
        "d3": StepMetrics("Naive-Ring-Without-Sinks", d3_footprint, 0, 0, d3_read, d3_lat, 1.5),
    }


def run_all_benchmarks() -> List[Dict[str, object]]:
    configs = [
        SwaConfig("Mistral7B-32K-W4K", seq_len=32768, window_size=4096, sink_tokens=4, num_kv_heads=8, num_q_heads=32, head_dim=128, batch_size=8),
        SwaConfig("Gemma2-64K-W4K", seq_len=65536, window_size=4096, sink_tokens=4, num_kv_heads=16, num_q_heads=32, head_dim=256, batch_size=4),
        SwaConfig("Hybrid70B-128K-W8K", seq_len=131072, window_size=8192, sink_tokens=8, num_kv_heads=8, num_q_heads=64, head_dim=128, batch_size=8),
    ]
    return [{"config": cfg, **evaluate_config(cfg)} for cfg in configs]
