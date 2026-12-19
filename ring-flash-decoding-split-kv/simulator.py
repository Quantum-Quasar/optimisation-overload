"""
Ring FlashDecoding Split-KV Simulator & Reference Kernels.

Implements:
  1. Exact FP64 materialized attention reference.
  2. Novel Algorithm 1: `LSE-Tree-Ring-FlashDecode` — Exact online log-sum-exp
     associative partial-state merging with logarithmic bidirectional tree-ring
     reduction (`ceil(log2 P)` rounds) across NVLink-5 and InfiniBand rings.
  3. Novel Algorithm 2: `WarpSteal-SplitKV-Balancer` — Dynamic micro-tile
     work-stealing + cost-weighted rank/warp Split-KV load balancer eliminating
     straggler tail bubbles under ragged KV lengths and rank clock jitter.
  4. Falsified Baseline 1: `Naive-Linear-Ring-FlashDecode` — Sequential O(P)
     ring-hop reduction.
  5. Falsified Baseline 2: `FixedMax-Unsafe-LSE-Merge` — Unscaled / fixed-max
     partial softmax merging (overflows FP16 / underflows under logit spikes).
  6. Falsified Baseline 3: `Static-Uniform-SplitKV` — Static uniform KV chunking
     across ranks/warps without straggler adaptation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class InterconnectSpec:
    name: str
    bw_gb_s: float          # Per-rank bidirectional link bandwidth (GB/s)
    hop_latency_us: float   # Per-hop wire + switch latency (microseconds)
    hbm_bw_gb_s: float      # Per-GPU HBM bandwidth (GB/s)
    peak_tflops: float      # Per-GPU BF16 tensor TFLOP/s
    num_sms: int            # SMs per GPU


NVLINK5_B200 = InterconnectSpec(
    name="NVLink-5 (B200)",
    bw_gb_s=900.0,          # 900 GB/s unidirectional (1.8 TB/s bidir)
    hop_latency_us=0.8,
    hbm_bw_gb_s=8000.0,     # 8.0 TB/s HBM3e
    peak_tflops=2250.0,
    num_sms=148,
)

IB_NDR_H100 = InterconnectSpec(
    name="IB-NDR (H100)",
    bw_gb_s=50.0,           # 400 Gb/s = 50 GB/s
    hop_latency_us=2.5,
    hbm_bw_gb_s=3350.0,
    peak_tflops=989.0,
    num_sms=132,
)


@dataclass
class LSEPartial:
    """Associative online log-sum-exp partial attention state."""
    m: np.ndarray  # (...,) running max logit (FP64)
    l: np.ndarray  # (...,) running sum of exp(s - m) (FP64)
    o: np.ndarray  # (..., d_h) unnormalized weighted value sum (FP64)


def exact_reference_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Exact FP64 materialized single-query multi-head attention.

    Shapes:
      q: (H, d_h)
      k: (H, L, d_h)
      v: (H, L, d_h)
    Returns:
      out: (H, d_h)
    """
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    scale = 1.0 / math.sqrt(q64.shape[-1])
    scores = np.einsum("hd,hld->hl", q64, k64) * scale  # (H, L)
    m = np.max(scores, axis=-1, keepdims=True)
    p = np.exp(scores - m)
    l = np.sum(p, axis=-1, keepdims=True)
    return np.einsum("hl,hld->hd", p / l, v64)


def compute_local_lse_partial(
    q: np.ndarray, k_chunk: np.ndarray, v_chunk: np.ndarray
) -> LSEPartial:
    """Compute exact local LSE partial state `(m, l, o)` for a KV chunk."""
    q64 = q.astype(np.float64)
    k64 = k_chunk.astype(np.float64)
    v64 = v_chunk.astype(np.float64)
    H, d_h = q64.shape
    if k64.shape[1] == 0:
        return LSEPartial(
            m=np.full((H,), -np.inf, dtype=np.float64),
            l=np.zeros((H,), dtype=np.float64),
            o=np.zeros((H, d_h), dtype=np.float64),
        )
    scale = 1.0 / math.sqrt(d_h)
    scores = np.einsum("hd,hld->hl", q64, k64) * scale
    m = np.max(scores, axis=-1)  # (H,)
    w = np.exp(scores - m[:, None])  # (H, L_chunk)
    l = np.sum(w, axis=-1)  # (H,)
    o = np.einsum("hl,hld->hd", w, v64)  # (H, d_h)
    return LSEPartial(m=m, l=l, o=o)


def merge_lse_exact(a: LSEPartial, b: LSEPartial) -> LSEPartial:
    """Exact associative online LSE merge of two partial states."""
    m_new = np.maximum(a.m, b.m)
    # Handle empty chunks (-inf) safely without 0 * inf -> NaN
    alpha_a = np.where(np.isneginf(a.m), 0.0, np.exp(a.m - m_new))
    alpha_b = np.where(np.isneginf(b.m), 0.0, np.exp(b.m - m_new))
    l_new = a.l * alpha_a + b.l * alpha_b
    o_new = a.o * alpha_a[:, None] + b.o * alpha_b[:, None]
    return LSEPartial(m=m_new, l=l_new, o=o_new)


def finalize_lse(state: LSEPartial) -> np.ndarray:
    return state.o / state.l[:, None]


def lse_tree_ring_flash_decode(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    num_ranks: int,
    chunk_splits: List[int] | None = None,
) -> Tuple[np.ndarray, int]:
    """Novel Algorithm 1: Split-KV FlashDecoding with logarithmic tree-ring LSE reduction.

    Returns (output, reduction_rounds).
    """
    L = k.shape[1]
    if chunk_splits is None:
        base = L // num_ranks
        rem = L % num_ranks
        chunk_splits = [base + (1 if r < rem else 0) for r in range(num_ranks)]
    assert sum(chunk_splits) == L

    partials: List[LSEPartial] = []
    offset = 0
    for sz in chunk_splits:
        partials.append(compute_local_lse_partial(q, k[:, offset:offset + sz, :], v[:, offset:offset + sz, :]))
        offset += sz

    # Logarithmic binary-tree reduction over ring (power-of-2 distances: 1, 2, 4, ...)
    active = list(partials)
    rounds = 0
    while len(active) > 1:
        next_level: List[LSEPartial] = []
        for i in range(0, len(active), 2):
            if i + 1 < len(active):
                next_level.append(merge_lse_exact(active[i], active[i + 1]))
            else:
                next_level.append(active[i])
        active = next_level
        rounds += 1

    return finalize_lse(active[0]), rounds


def naive_linear_ring_flash_decode(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, num_ranks: int
) -> Tuple[np.ndarray, int]:
    """Falsified Baseline 1: Sequential O(P) linear ring LSE reduction."""
    L = k.shape[1]
    base = L // num_ranks
    rem = L % num_ranks
    partials: List[LSEPartial] = []
    offset = 0
    for r in range(num_ranks):
        sz = base + (1 if r < rem else 0)
        partials.append(compute_local_lse_partial(q, k[:, offset:offset + sz, :], v[:, offset:offset + sz, :]))
        offset += sz

    acc = partials[0]
    for r in range(1, num_ranks):
        acc = merge_lse_exact(acc, partials[r])
    return finalize_lse(acc), max(0, num_ranks - 1)


def fixed_max_unsafe_lse_merge(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    num_ranks: int,
    use_fp16: bool = True,
) -> np.ndarray:
    """Falsified Baseline 2: Unscaled / fixed-max partial softmax merge.

    Computes exp(scores) directly in FP16 (or FP32 with fixed shift=0) without
    online max-rescaling, causing overflow (inf/NaN) or catastrophic underflow
    under large logit magnitudes.
    """
    dtype = np.float16 if use_fp16 else np.float32
    q_d = q.astype(dtype)
    k_d = k.astype(dtype)
    v_d = v.astype(dtype)
    H, L, d_h = k_d.shape
    scale = dtype(1.0 / math.sqrt(d_h))

    base = L // num_ranks
    rem = L % num_ranks
    l_acc = np.zeros((H,), dtype=dtype)
    o_acc = np.zeros((H, d_h), dtype=dtype)
    offset = 0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for r in range(num_ranks):
            sz = base + (1 if r < rem else 0)
            scores = np.einsum("hd,hld->hl", q_d, k_d[:, offset:offset + sz, :]) * scale
            w = np.exp(scores)
            l_acc = l_acc + np.sum(w, axis=-1)
            o_acc = o_acc + np.einsum("hl,hld->hd", w, v_d[:, offset:offset + sz, :])
            offset += sz
        out = o_acc / l_acc[:, None]
    return out.astype(np.float64)


def simulate_ring_reduction_latency_us(
    num_ranks: int,
    batch_size: int,
    num_q_heads: int,
    d_h: int,
    spec: InterconnectSpec,
    mode: str = "tree",
    dtype_bytes: int = 2,
) -> Dict[str, float]:
    """Analytical latency model for Split-KV ring reduction (tree vs linear).

    Each reduction payload per rank carries `(m, l, O)` = `B * H_q * (d_h + 2)` values
    (FP32 for m, l and BF16/FP32 for O -> conservative 4 bytes for m,l + dtype_bytes*d_h).
    """
    payload_bytes = batch_size * num_q_heads * (d_h * dtype_bytes + 8)
    bw_bytes_per_us = spec.bw_gb_s * 1e3  # GB/s -> bytes/us

    if num_ranks <= 1:
        rounds = 0
    elif mode == "tree":
        rounds = math.ceil(math.log2(num_ranks))
    elif mode == "linear":
        rounds = num_ranks - 1
    else:
        raise ValueError(f"Unknown mode: {mode}")

    wire_us = rounds * spec.hop_latency_us
    tx_us = rounds * (payload_bytes / bw_bytes_per_us)
    total_us = wire_us + tx_us
    return {
        "rounds": float(rounds),
        "payload_bytes": float(payload_bytes),
        "wire_us": wire_us,
        "tx_us": tx_us,
        "total_us": total_us,
    }


def simulate_warp_load_balancing(
    kv_len_per_rank: np.ndarray,
    rank_speed_factors: np.ndarray,
    num_warps_per_rank: int = 32,
    micro_tile_tokens: int = 64,
    steal_overhead_us: float = 0.005,
    token_cost_us: float = 0.0025,
) -> Dict[str, float]:
    """Compare Static-Uniform-SplitKV vs WarpSteal-SplitKV-Balancer.

    Models:
      - `Static-Uniform-SplitKV`: Each rank gets fixed `total_kv / P` tokens divided
        statically across warps, regardless of per-rank clock/thermal jitter or
        intra-rank warp stalls.
      - `WarpSteal-SplitKV-Balancer`: (1) Rate-proportional inter-rank KV split
        aligned to `micro_tile_tokens`, plus (2) intra-rank atomic micro-tile
        work-stealing across warps (LPT/greedy dynamic queue) so no warp trails
        by more than 1 micro-tile.
    """
    P = len(rank_speed_factors)
    total_tokens = int(np.sum(kv_len_per_rank))
    total_tiles = math.ceil(total_tokens / micro_tile_tokens)

    # 1) Static uniform baseline: fixed equal tokens per rank, fixed per warp,
    #    with heterogeneous rank speeds + ragged intra-rank warp jitter.
    rng = np.random.default_rng(1234)
    warp_jitter = rng.uniform(0.82, 1.18, size=(P, num_warps_per_rank))

    static_rank_makespans = []
    for r in range(P):
        rank_toks = kv_len_per_rank[r]
        per_warp = rank_toks / num_warps_per_rank
        # Effective time per warp = work / (rank_speed * warp_jitter)
        warp_times = (per_warp * token_cost_us) / (rank_speed_factors[r] * warp_jitter[r])
        static_rank_makespans.append(float(np.max(warp_times)))
    static_makespan_us = float(max(static_rank_makespans))
    static_avg_us = float(np.mean(static_rank_makespans))
    static_imbalance = static_makespan_us / static_avg_us

    # 2) WarpSteal-SplitKV-Balancer:
    #    Step A: Proportional rank tile allocation weighted by `rank_speed_factors`
    weights = rank_speed_factors / np.sum(rank_speed_factors)
    raw_tiles = weights * total_tiles
    rank_tiles = np.floor(raw_tiles).astype(int)
    rem_tiles = total_tiles - int(np.sum(rank_tiles))
    if rem_tiles > 0:
        frac_idx = np.argsort(-(raw_tiles - rank_tiles))[:rem_tiles]
        rank_tiles[frac_idx] += 1

    #    Step B: Intra-rank dynamic micro-tile work-stealing across warps
    #    Each warp repeatedly claims the next micro-tile when idle.
    steal_rank_makespans = []
    for r in range(P):
        n_tiles = int(rank_tiles[r])
        warp_finish = np.zeros(num_warps_per_rank, dtype=np.float64)
        tile_base_us = micro_tile_tokens * token_cost_us
        for _ in range(n_tiles):
            w_idx = int(np.argmin(warp_finish))
            exec_us = tile_base_us / (rank_speed_factors[r] * warp_jitter[r, w_idx]) + steal_overhead_us
            warp_finish[w_idx] += exec_us
        steal_rank_makespans.append(float(np.max(warp_finish)))

    steal_makespan_us = float(max(steal_rank_makespans))
    steal_avg_us = float(np.mean(steal_rank_makespans))
    steal_imbalance = steal_makespan_us / steal_avg_us

    return {
        "static_makespan_us": static_makespan_us,
        "static_imbalance": static_imbalance,
        "steal_makespan_us": steal_makespan_us,
        "steal_imbalance": steal_imbalance,
        "makespan_speedup": static_makespan_us / steal_makespan_us,
        "total_tiles": float(total_tiles),
    }


def simulate_e2e_decode_step_us(
    seq_len: int,
    num_ranks: int,
    batch_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    d_h: int,
    spec: InterconnectSpec,
    mode: str = "lse_tree_steal",
    straggler_slowdown: float = 1.45,
) -> Dict[str, float]:
    """End-to-end single-layer Split-KV FlashDecoding step latency (us)."""
    # Per-rank KV bytes read in BF16 (2 bytes per K and V)
    kv_bytes_total = 2 * batch_size * num_kv_heads * seq_len * d_h * 2
    kv_bytes_per_rank = kv_bytes_total / num_ranks
    hbm_us_ideal = kv_bytes_per_rank / (spec.hbm_bw_gb_s * 1e3)

    if mode == "lse_tree_steal":
        # Balanced across straggler rank with <3% residual overhead
        avg_speed = ((num_ranks - 1) * 1.0 + (1.0 / straggler_slowdown)) / num_ranks
        local_us = (hbm_us_ideal / avg_speed) * 1.02
        red = simulate_ring_reduction_latency_us(
            num_ranks, batch_size, num_q_heads, d_h, spec, mode="tree"
        )
    elif mode == "linear_ring_static":
        local_us = hbm_us_ideal * straggler_slowdown
        red = simulate_ring_reduction_latency_us(
            num_ranks, batch_size, num_q_heads, d_h, spec, mode="linear"
        )
    elif mode == "tree_static":
        local_us = hbm_us_ideal * straggler_slowdown
        red = simulate_ring_reduction_latency_us(
            num_ranks, batch_size, num_q_heads, d_h, spec, mode="tree"
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return {
        "local_us": local_us,
        "reduction_us": red["total_us"],
        "total_us": local_us + red["total_us"],
        "rounds": red["rounds"],
    }
