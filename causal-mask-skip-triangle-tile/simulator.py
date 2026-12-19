"""Upper-Triangular Causal-Mask Block Skipping & Dynamic SM Load-Balancing Simulator.

Compares triangular causal-skipping and SM scheduling strategies over T = N / B query/key
tiles across S GPU Streaming Multiprocessors (e.g., H100 S=132, B200 S=148):
- Novel Alg 1: `Symmetric-Pair-Folding-CausalSkip` (skips all j > i upper-triangular tiles,
  fast-paths unmasked j < i tiles, and folds row i with T - 1 - i for exact constant work T + 1)
- Novel Alg 2: `LPT-Diagonal-Aware-WorkSteal-Sched` (explicitly models diagonal mask overhead
  alpha_mask and schedules rows/sub-tasks via Longest-Processing-Time-first across S SMs,
  handling both uniform and ragged variable-length batches with <1.03x imbalance)
- Dead End D1: `Dense-Compute-Then-Mask` (computes all T^2 tiles and masks afterwards; wastes ~50% FLOPs)
- Dead End D2: `Contiguous-Row-Block-CausalSkip` (skips upper triangle but assigns contiguous row
  chunks to SMs; last SM gets ~2x average work, erasing the 2x causal-skip speedup)
- Dead End D3: `Uniform-Mask-On-Lower-Tiles` (skips upper triangle and balances SMs, but runs
  element-wise causal mask predicates on all strictly lower-triangular tiles j < i; +15% ALU overhead)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import heapq
import math
import numpy as np


@dataclass(frozen=True)
class TileScheduleMetrics:
    strategy: str
    num_tiles_t: int
    num_sms: int
    active_tiles: int
    total_dense_tiles: int
    flop_savings_pct: float
    makespan_work_units: float
    mean_sm_work_units: float
    imbalance_ratio: float
    speedup_vs_dense: float


def _row_work(row_idx: int, alpha_mask: float, mask_lower: bool = False) -> float:
    """Compute work units for query tile row `row_idx` (0-indexed).

    Row `i` has `i` strictly lower-triangular tiles (j < i) and `1` diagonal tile (j == i).
    """
    n_lower = row_idx
    if mask_lower:
        return (n_lower + 1) * (1.0 + alpha_mask)
    return float(n_lower) + (1.0 + alpha_mask)


def _metrics_from_sm_loads(
    strategy: str,
    num_tiles_t: int,
    num_sms: int,
    active_tiles: int,
    sm_loads: Sequence[float],
    dense_makespan: float,
) -> TileScheduleMetrics:
    total_dense = num_tiles_t * num_tiles_t
    flop_savings = 100.0 * (total_dense - active_tiles) / max(total_dense, 1)
    makespan = max(sm_loads)
    mean_work = sum(sm_loads) / len(sm_loads)
    imbalance = makespan / max(mean_work, 1e-12)
    speedup = dense_makespan / max(makespan, 1e-12)
    return TileScheduleMetrics(
        strategy=strategy,
        num_tiles_t=num_tiles_t,
        num_sms=num_sms,
        active_tiles=active_tiles,
        total_dense_tiles=total_dense,
        flop_savings_pct=flop_savings,
        makespan_work_units=makespan,
        mean_sm_work_units=mean_work,
        imbalance_ratio=imbalance,
        speedup_vs_dense=speedup,
    )


def eval_dense_compute_then_mask(
    num_tiles_t: int,
    num_sms: int,
    alpha_mask: float = 0.15,
) -> TileScheduleMetrics:
    """Dead End D1: Compute all T^2 tiles with causal mask predicate everywhere."""
    sm_loads = [0.0] * num_sms
    row_cost = num_tiles_t * (1.0 + alpha_mask)
    for i in range(num_tiles_t):
        sm_loads[i % num_sms] += row_cost
    dense_makespan = max(sm_loads)
    return _metrics_from_sm_loads(
        "DeadEnd-D1-Dense-Compute-Then-Mask",
        num_tiles_t,
        num_sms,
        num_tiles_t * num_tiles_t,
        sm_loads,
        dense_makespan,
    )


def eval_symmetric_pair_folding(
    num_tiles_t: int,
    num_sms: int,
    alpha_mask: float = 0.15,
    dense_makespan: float | None = None,
) -> TileScheduleMetrics:
    """Novel Algorithm 1: `Symmetric-Pair-Folding-CausalSkip`.

    Skips all upper-triangular tiles (j > i), runs mask-free fast-path on j < i, and
    pairs complementary rows (i, T - 1 - i) onto the same SM so every pair has exact
    constant tile count (i + 1) + (T - i) = T + 1 and exact constant work (T + 1 + 2*alpha_mask).
    """
    if dense_makespan is None:
        dense_makespan = eval_dense_compute_then_mask(num_tiles_t, num_sms, alpha_mask).makespan_work_units

    sm_loads = [0.0] * num_sms
    n_pairs = num_tiles_t // 2
    for p in range(n_pairs):
        i = p
        j = num_tiles_t - 1 - p
        sm = p % num_sms
        sm_loads[sm] += _row_work(i, alpha_mask, mask_lower=False) + _row_work(j, alpha_mask, mask_lower=False)

    if num_tiles_t % 2 == 1:
        mid = num_tiles_t // 2
        sm_loads[n_pairs % num_sms] += _row_work(mid, alpha_mask, mask_lower=False)

    active = num_tiles_t * (num_tiles_t + 1) // 2
    return _metrics_from_sm_loads(
        "Symmetric-Pair-Folding-CausalSkip",
        num_tiles_t,
        num_sms,
        active,
        sm_loads,
        dense_makespan,
    )


def eval_lpt_diagonal_worksteal(
    row_tile_lengths: Sequence[int],
    num_sms: int,
    alpha_mask: float = 0.15,
    dense_makespan: float | None = None,
    num_tiles_t: int | None = None,
) -> TileScheduleMetrics:
    """Novel Algorithm 2: `LPT-Diagonal-Aware-WorkSteal-Sched`.

    Schedules each query row (with exact diagonal mask cost + lower-tile count) onto
    the least-loaded SM in Longest-Processing-Time-first (LPT) order. Works cleanly for
    both uniform causal matrices and ragged variable-length batches.
    """
    T = num_tiles_t if num_tiles_t is not None else len(row_tile_lengths)
    if dense_makespan is None:
        dense_makespan = eval_dense_compute_then_mask(T, num_sms, alpha_mask).makespan_work_units

    # Build exact work items (length = active KV tiles in that row, 1 of which is diagonal)
    tasks = [
        (float(active_kv - 1) + (1.0 + alpha_mask), active_kv)
        for active_kv in row_tile_lengths
        if active_kv > 0
    ]
    tasks.sort(key=lambda x: x[0], reverse=True)

    # Min-heap of (current_load, sm_id)
    heap: List[Tuple[float, int]] = [(0.0, sm) for sm in range(num_sms)]
    heapq.heapify(heap)
    for work, _ in tasks:
        load, sm = heapq.heappop(heap)
        heapq.heappush(heap, (load + work, sm))

    sm_loads = [load for load, _ in sorted(heap, key=lambda x: x[1])]
    active = sum(row_tile_lengths)
    return _metrics_from_sm_loads(
        "LPT-Diagonal-Aware-WorkSteal-Sched",
        T,
        num_sms,
        active,
        sm_loads,
        dense_makespan,
    )


def eval_dead_end_d2_contiguous_chunks(
    num_tiles_t: int,
    num_sms: int,
    alpha_mask: float = 0.15,
    dense_makespan: float | None = None,
) -> TileScheduleMetrics:
    """Dead End D2: Skips upper triangle, but assigns contiguous row chunks to SMs."""
    if dense_makespan is None:
        dense_makespan = eval_dense_compute_then_mask(num_tiles_t, num_sms, alpha_mask).makespan_work_units

    sm_loads = [0.0] * num_sms
    for i in range(num_tiles_t):
        sm = min(num_sms - 1, (i * num_sms) // num_tiles_t)
        sm_loads[sm] += _row_work(i, alpha_mask, mask_lower=False)

    active = num_tiles_t * (num_tiles_t + 1) // 2
    return _metrics_from_sm_loads(
        "DeadEnd-D2-Contiguous-Row-Chunks",
        num_tiles_t,
        num_sms,
        active,
        sm_loads,
        dense_makespan,
    )


def eval_dead_end_d3_uniform_mask_lower(
    num_tiles_t: int,
    num_sms: int,
    alpha_mask: float = 0.15,
    dense_makespan: float | None = None,
) -> TileScheduleMetrics:
    """Dead End D3: Skips upper triangle with pair folding, but runs causal mask predicate on all j < i tiles."""
    if dense_makespan is None:
        dense_makespan = eval_dense_compute_then_mask(num_tiles_t, num_sms, alpha_mask).makespan_work_units

    sm_loads = [0.0] * num_sms
    n_pairs = num_tiles_t // 2
    for p in range(n_pairs):
        i = p
        j = num_tiles_t - 1 - p
        sm = p % num_sms
        sm_loads[sm] += _row_work(i, alpha_mask, mask_lower=True) + _row_work(j, alpha_mask, mask_lower=True)

    if num_tiles_t % 2 == 1:
        mid = num_tiles_t // 2
        sm_loads[n_pairs % num_sms] += _row_work(mid, alpha_mask, mask_lower=True)

    active = num_tiles_t * (num_tiles_t + 1) // 2
    return _metrics_from_sm_loads(
        "DeadEnd-D3-Uniform-Mask-Lower-Tiles",
        num_tiles_t,
        num_sms,
        active,
        sm_loads,
        dense_makespan,
    )


def verify_exact_causal_tile_skip_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 attention parity between dense compute-then-mask and upper-triangular tile skip."""
    rng = np.random.default_rng(seed)
    N, B, d = 256, 32, 64
    T = N // B
    q = rng.standard_normal((N, d), dtype=np.float64)
    k = rng.standard_normal((N, d), dtype=np.float64)
    v = rng.standard_normal((N, d), dtype=np.float64)
    scale = 1.0 / math.sqrt(d)

    # Dense reference (compute all N x N then mask upper triangle)
    dense_scores = (q @ k.T) * scale
    causal_mask = np.triu(np.full((N, N), -np.inf, dtype=np.float64), k=1)
    dense_scores = dense_scores + causal_mask
    dense_scores = dense_scores - np.max(dense_scores, axis=-1, keepdims=True)
    dense_probs = np.exp(dense_scores)
    dense_probs = dense_probs / np.sum(dense_probs, axis=-1, keepdims=True)
    ref_out = dense_probs @ v

    # Block-wise causal skip (online softmax over j <= i ONLY; strictly lower j < i has ZERO mask)
    skip_out = np.zeros_like(ref_out)
    tiles_executed = 0
    for i in range(T):
        qi = q[i * B : (i + 1) * B]
        m = np.full((B, 1), -np.inf, dtype=np.float64)
        l_den = np.zeros((B, 1), dtype=np.float64)
        acc = np.zeros((B, d), dtype=np.float64)

        for j in range(i + 1):  # Skip all j > i!
            tiles_executed += 1
            kj = k[j * B : (j + 1) * B]
            vj = v[j * B : (j + 1) * B]
            sc = (qi @ kj.T) * scale
            if j == i:
                # Diagonal tile only: apply intra-tile causal mask
                diag_mask = np.triu(np.full((B, B), -np.inf, dtype=np.float64), k=1)
                sc = sc + diag_mask
            blk_max = np.max(sc, axis=-1, keepdims=True)
            m_new = np.maximum(m, blk_max)
            alpha = np.where(np.isneginf(m), 0.0, np.exp(m - m_new))
            ex = np.exp(sc - m_new)
            l_den = l_den * alpha + np.sum(ex, axis=-1, keepdims=True)
            acc = acc * alpha + ex @ vj
            m = m_new

        skip_out[i * B : (i + 1) * B] = acc / l_den

    return {
        "causal_skip_max_err": float(np.max(np.abs(skip_out - ref_out))),
        "tiles_executed": float(tiles_executed),
        "dense_tiles": float(T * T),
    }


def run_all_benchmarks() -> List[Dict[str, object]]:
    """Evaluate all 5 strategies across realistic Hopper/Blackwell SM counts and sequence lengths."""
    scenarios = [
        ("h100_132sm_64k_b64", 1024, 132),    # N=65536, B=64 => T=1024 tiles on H100 (132 SMs)
        ("b200_148sm_128k_b64", 2048, 148),   # N=131072, B=64 => T=2048 tiles on B200 (148 SMs)
        ("h100_132sm_32k_b128", 256, 132),    # N=32768, B=128 => T=256 tiles (T < 2*S edge regime!)
    ]
    rows: List[Dict[str, object]] = []
    for name, T, S in scenarios:
        d1 = eval_dense_compute_then_mask(T, S, alpha_mask=0.15)
        a1 = eval_symmetric_pair_folding(T, S, alpha_mask=0.15, dense_makespan=d1.makespan_work_units)
        a2 = eval_lpt_diagonal_worksteal(
            list(range(1, T + 1)), S, alpha_mask=0.15, dense_makespan=d1.makespan_work_units, num_tiles_t=T
        )
        d2 = eval_dead_end_d2_contiguous_chunks(T, S, alpha_mask=0.15, dense_makespan=d1.makespan_work_units)
        d3 = eval_dead_end_d3_uniform_mask_lower(T, S, alpha_mask=0.15, dense_makespan=d1.makespan_work_units)
        rows.append({"scenario": name, "T": T, "S": S, "alg1": a1, "alg2": a2, "d1": d1, "d2": d2, "d3": d3})
    return rows
