"""
Batcher Bitonic Branchless SIMD Sorting Network & Top-K MoE Router Simulator
(frontier-opt-r9-simd-bitonic-sorting-network)

Compares:
  1. Branching Quicksort (data-dependent branches -> severe GPU warp divergence)
  2. Naive O(N^2) Odd-Even / Bubble Sorting Network (branchless, O(N) depth)
  3. NumPy argsort (CPU reference)
  4. Vectorized Branchless Batcher Bitonic Sort (O(log^2 N) depth, 0% warp divergence)
  5. Vectorized Branchless Bitonic Top-K Merger (K << N for MoE routing)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Static Oblivious Batcher Bitonic Network Schedule
# ---------------------------------------------------------------------------

def bitonic_sort_stages(N: int, descending: bool = False) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Precomputes the fixed, data-independent comparator stages for Batcher Bitonic Sort
    on N = 2^k wires. Each stage is (lo_idx, hi_idx, swap_dir_asc) with N/2 parallel
    disjoint compare-and-swap wires.
    """
    assert N >= 2 and (N & (N - 1)) == 0, "N must be a power of 2 >= 2"
    stages: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    k_size = 2
    while k_size <= N:
        j = k_size // 2
        while j >= 1:
            idx = np.arange(N, dtype=np.int64)
            partner = idx ^ j
            mask = idx < partner
            lo = idx[mask]
            hi = partner[mask]
            # Direction alternates per k_size block; final merge follows `descending`
            asc = ((lo & k_size) == 0)
            if descending:
                asc = ~asc
            stages.append((lo, hi, asc))
            j //= 2
        k_size *= 2
    return stages


def bitonic_sort_network(
    values: np.ndarray,
    descending: bool = False,
    return_indices: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None, int, int]:
    """
    Branchless vectorized Batcher Bitonic Sort across batch dim B on shape (B, N).
    Returns (sorted_vals, sorted_indices_or_None, stage_depth, total_comparators).
    """
    x = np.array(values, copy=True)
    squeeze = False
    if x.ndim == 1:
        x = x[None, :]
        squeeze = True
    B, N = x.shape
    stages = bitonic_sort_stages(N, descending=descending)
    ids = np.broadcast_to(np.arange(N, dtype=np.int64)[None, :], (B, N)).copy() if return_indices else None

    total_comps = 0
    for lo, hi, asc in stages:
        a = x[:, lo]
        b = x[:, hi]
        # Branchless compare-and-swap predicate (maps to SIMD min/max / cmov)
        if return_indices and ids is not None:
            ia = ids[:, lo]
            ib = ids[:, hi]
            # Tie-break deterministically by smaller expert index when values are equal
            gt = (a > b) | ((a == b) & (ia > ib))
            lt = (a < b) | ((a == b) & (ia > ib))
            do_swap = np.where(asc[None, :], gt, lt)
            x[:, lo] = np.where(do_swap, b, a)
            x[:, hi] = np.where(do_swap, a, b)
            ids[:, lo] = np.where(do_swap, ib, ia)
            ids[:, hi] = np.where(do_swap, ia, ib)
        else:
            lo_val = np.minimum(a, b)
            hi_val = np.maximum(a, b)
            x[:, lo] = np.where(asc[None, :], lo_val, hi_val)
            x[:, hi] = np.where(asc[None, :], hi_val, lo_val)
        total_comps += len(lo)

    if squeeze:
        return x[0], (ids[0] if ids is not None else None), len(stages), total_comps
    return x, ids, len(stages), total_comps


# ---------------------------------------------------------------------------
# 2. Branchless Bitonic Top-K Merger for MoE Routing (K = 2^m << N = 2^k)
# ---------------------------------------------------------------------------

def _bitonic_merge_block(
    vals: np.ndarray,
    ids: np.ndarray,
    asc_per_block: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Branchless bitonic merge on shape (B, M_blocks, K) where each K-element slice
    is already a bitonic sequence. Returns (vals, ids, stages_used, comps_per_token).
    """
    _, M_blocks, K = vals.shape
    j = K // 2
    stages = 0
    comps = 0
    while j >= 1:
        idx = np.arange(K, dtype=np.int64)
        partner = idx ^ j
        mask = idx < partner
        lo = idx[mask]
        hi = partner[mask]

        a = vals[:, :, lo]
        b = vals[:, :, hi]
        ia = ids[:, :, lo]
        ib = ids[:, :, hi]
        gt = (a > b) | ((a == b) & (ia > ib))
        lt = (a < b) | ((a == b) & (ia > ib))
        do_swap = np.where(asc_per_block[None, :, None], gt, lt)

        vals[:, :, lo] = np.where(do_swap, b, a)
        vals[:, :, hi] = np.where(do_swap, a, b)
        ids[:, :, lo] = np.where(do_swap, ib, ia)
        ids[:, :, hi] = np.where(do_swap, ia, ib)
        stages += 1
        comps += M_blocks * len(lo)
        j //= 2
    return vals, ids, stages, comps


def bitonic_topk_network(
    values: np.ndarray,
    K: int,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Branchless Bitonic Top-K Merger selecting the largest K experts out of N (K = 2^m < N = 2^k)
    in descending order.
    Stage depth = m(m+1)/2 + (k - m)*(m + 1), strictly shallower than full bitonic sort!
    Returns (topk_vals, topk_ids, stage_depth, total_comparators_per_token).
    """
    x = np.array(values, copy=True)
    B, N = x.shape
    assert (N & (N - 1)) == 0 and (K & (K - 1)) == 0 and 1 <= K <= N
    if K == N:
        sv, si, st, cp = bitonic_sort_network(x, descending=True, return_indices=True)
        assert si is not None
        return sv, si, st, cp

    M = N // K
    vals = x.reshape(B, M, K)
    ids = np.broadcast_to(np.arange(N, dtype=np.int64)[None, :], (B, N)).copy().reshape(B, M, K)

    total_stages = 0
    total_comps = 0

    # Step 1: Sort each K-element block in alternating descending/ascending order
    # so adjacent pairs (2*r, 2*r+1) form a 2K-element bitonic sequence.
    if K >= 2:
        k_size = 2
        while k_size <= K:
            j = k_size // 2
            while j >= 1:
                idx = np.arange(K, dtype=np.int64)
                partner = idx ^ j
                mask = idx < partner
                lo = idx[mask]
                hi = partner[mask]
                base_asc = ((lo & k_size) == 0)[None, :]  # (1, K/2)
                # Even blocks sort descending (flip base_asc), odd blocks sort ascending
                block_is_odd = (np.arange(M) % 2 == 1)[:, None]  # (M, 1)
                asc_mask = np.where(block_is_odd, base_asc, ~base_asc)  # (M, K/2)

                a = vals[:, :, lo]
                b = vals[:, :, hi]
                ia = ids[:, :, lo]
                ib = ids[:, :, hi]
                gt = (a > b) | ((a == b) & (ia > ib))
                lt = (a < b) | ((a == b) & (ia > ib))
                do_swap = np.where(asc_mask[None, :, :], gt, lt)

                vals[:, :, lo] = np.where(do_swap, b, a)
                vals[:, :, hi] = np.where(do_swap, a, b)
                ids[:, :, lo] = np.where(do_swap, ib, ia)
                ids[:, :, hi] = np.where(do_swap, ia, ib)
                total_stages += 1
                total_comps += M * len(lo)
                j //= 2
            k_size *= 2

    # Step 2: Tree-reduce M blocks down to 1 block of size K
    while M > 1:
        half_M = M // 2
        # Pair even block (desc) with odd block (asc) -> 2K bitonic sequence
        left_v = vals[:, 0::2, :]   # (B, half_M, K)
        right_v = vals[:, 1::2, :]  # (B, half_M, K)
        left_i = ids[:, 0::2, :]
        right_i = ids[:, 1::2, :]

        # One max-halving comparator stage (stride K) keeps the K largest elements!
        take_right = (right_v > left_v) | ((right_v == left_v) & (right_i < left_i))
        vals = np.where(take_right, right_v, left_v)
        ids = np.where(take_right, right_i, left_i)
        total_stages += 1
        total_comps += half_M * K
        M = half_M

        # Bitonic merge the surviving K-element bitonic sequences:
        # Final block (M==1) sorts descending; intermediate blocks alternate desc/asc.
        if K >= 2:
            if M == 1:
                asc_blocks = np.array([False])
            else:
                asc_blocks = (np.arange(M) % 2 == 1)
            vals, ids, st, cp = _bitonic_merge_block(vals, ids, asc_blocks)
            total_stages += st
            total_comps += cp

    return vals[:, 0, :], ids[:, 0, :], total_stages, total_comps


# ---------------------------------------------------------------------------
# 3. Exhaustive Zero-One Principle Verification (N = 8 -> 256, N = 16 -> 65,536)
# ---------------------------------------------------------------------------

def verify_zero_one_exhaustive(N: int) -> Tuple[bool, int]:
    """Tests ALL 2^N binary inputs simultaneously via vectorized Batcher Bitonic Sort."""
    num_inputs = 1 << N
    ints = np.arange(num_inputs, dtype=np.uint32)[:, None]
    bits = ((ints >> np.arange(N, dtype=np.uint32)[None, :]) & 1).astype(np.int8)
    sorted_bits, _, _, _ = bitonic_sort_network(bits, descending=False, return_indices=False)

    is_sorted = bool(np.all(sorted_bits[:, :-1] <= sorted_bits[:, 1:]))
    pop_ok = bool(np.all(np.sum(sorted_bits, axis=1) == np.sum(bits, axis=1)))
    return (is_sorted and pop_ok), num_inputs


# ---------------------------------------------------------------------------
# 4. Scalar Branching Quicksort + GPU Warp-Divergence Simulator
# ---------------------------------------------------------------------------

def quicksort_with_trace(arr: List[float]) -> Tuple[List[float], List[int]]:
    """Standard iterative Lomuto quicksort recording every data-dependent branch bit."""
    a = list(arr)
    trace: List[int] = []
    stack: List[Tuple[int, int]] = [(0, len(a) - 1)]
    while stack:
        lo, hi = stack.pop()
        if lo >= hi:
            trace.append(0)
            continue
        trace.append(1)
        pivot = a[hi]
        i = lo
        for j in range(lo, hi):
            if a[j] <= pivot:
                trace.append(1)
                a[i], a[j] = a[j], a[i]
                i += 1
            else:
                trace.append(0)
        a[i], a[hi] = a[hi], a[i]
        stack.append((lo, i - 1))
        stack.append((i + 1, hi))
    return a, trace


@dataclass
class WarpSimResult:
    N: int
    qsort_divergent_branch_pct: float
    qsort_simt_efficiency_pct: float
    qsort_serialized_steps: int
    bubble_depth: int
    bitonic_depth: int
    bitonic_top2_depth: int
    bitonic_branch_div_pct: float
    bitonic_simt_efficiency_pct: float


def simulate_warp_divergence(N: int, warp_size: int = 32, seed: int = 20261219) -> WarpSimResult:
    """
    Simulates a 32-lane GPU warp sorting N expert logits per token:
      - In SIMT lockstep, if any two active lanes disagree on a branch bit at step t,
        the warp diverges and serializes both paths (2 cycles instead of 1).
      - Oblivious Bitonic Network has ZERO data-dependent branches (100% SIMT efficiency).
    """
    rng = np.random.default_rng(seed + N)
    logits = rng.standard_normal((warp_size, N))

    traces: List[List[int]] = []
    for lane in range(warp_size):
        _, tr = quicksort_with_trace(logits[lane].tolist())
        traces.append(tr)

    max_len = max(len(t) for t in traces)
    divergent_steps = 0
    total_active_lane_ops = 0
    serialized_warp_cycles = 0

    for step in range(max_len):
        bits = [t[step] for t in traces if step < len(t)]
        total_active_lane_ops += len(bits)
        has_0 = any(b == 0 for b in bits)
        has_1 = any(b == 1 for b in bits)
        if has_0 and has_1:
            divergent_steps += 1
            serialized_warp_cycles += 2  # Both taken & untaken paths serialized!
        else:
            serialized_warp_cycles += 1

    div_pct = 100.0 * divergent_steps / max(max_len, 1)
    simt_eff = 100.0 * total_active_lane_ops / max(serialized_warp_cycles * warp_size, 1)

    k = int(np.log2(N))
    return WarpSimResult(
        N=N,
        qsort_divergent_branch_pct=div_pct,
        qsort_simt_efficiency_pct=simt_eff,
        qsort_serialized_steps=serialized_warp_cycles,
        bubble_depth=N - 1,
        bitonic_depth=k * (k + 1) // 2,
        bitonic_top2_depth=1 + (k - 1) * 2 if k >= 2 else 1,
        bitonic_branch_div_pct=0.0,
        bitonic_simt_efficiency_pct=100.0,
    )


# ---------------------------------------------------------------------------
# 5. MoE Top-K Routing Benchmark & Non-Power-of-2 Padding Pitfall Probe
# ---------------------------------------------------------------------------

@dataclass
class MoeBenchRow:
    N: int
    K: int
    tokens: int
    exact_match: bool
    full_stages: int
    topk_stages: int
    full_comps: int
    topk_comps: int
    comp_saving_x: float
    qsort_ms: float
    argsort_ms: float
    bitonic_full_ms: float
    bitonic_topk_ms: float


def run_moe_benchmarks(
    configs: Tuple[Tuple[int, int], ...] = ((8, 2), (16, 2), (32, 2), (64, 2), (64, 8), (128, 2), (128, 8)),
    tokens: int = 4096,
    seed: int = 20261219,
) -> List[MoeBenchRow]:
    rng = np.random.default_rng(seed)
    rows: List[MoeBenchRow] = []
    for N, K in configs:
        logits = rng.standard_normal((tokens, N)).astype(np.float64)

        # Reference exact Top-K via NumPy argsort (descending, stable tie-break)
        t0 = time.perf_counter()
        ref_idx = np.argsort(-logits, axis=1, kind="stable")[:, :K]
        ref_vals = np.take_along_axis(logits, ref_idx, axis=1)
        argsort_ms = (time.perf_counter() - t0) * 1e3

        # Scalar branching quicksort (timed on 128 tokens and scaled to 4096 to keep CPU <2s)
        sample_b = 128
        t0 = time.perf_counter()
        for i in range(sample_b):
            quicksort_with_trace(logits[i].tolist())
        qsort_ms = (time.perf_counter() - t0) * 1e3 * (tokens / sample_b)

        # Full branchless Batcher Bitonic Sort
        t0 = time.perf_counter()
        fv, fi, full_st, full_cp = bitonic_sort_network(logits, descending=True, return_indices=True)
        bitonic_full_ms = (time.perf_counter() - t0) * 1e3
        assert fi is not None

        # Branchless Bitonic Top-K Merger
        t0 = time.perf_counter()
        tv, ti, topk_st, topk_cp = bitonic_topk_network(logits, K=K)
        bitonic_topk_ms = (time.perf_counter() - t0) * 1e3

        exact_ok = (
            bool(np.array_equal(fv[:, :K], ref_vals))
            and bool(np.array_equal(fi[:, :K], ref_idx))
            and bool(np.array_equal(tv, ref_vals))
            and bool(np.array_equal(ti, ref_idx))
        )

        rows.append(
            MoeBenchRow(
                N=N,
                K=K,
                tokens=tokens,
                exact_match=exact_ok,
                full_stages=full_st,
                topk_stages=topk_st,
                full_comps=full_cp,
                topk_comps=topk_cp,
                comp_saving_x=full_cp / max(topk_cp, 1),
                qsort_ms=qsort_ms,
                argsort_ms=argsort_ms,
                bitonic_full_ms=bitonic_full_ms,
                bitonic_topk_ms=bitonic_topk_ms,
            )
        )
    return rows


def probe_non_pow2_padding_pitfall() -> Tuple[bool, bool]:
    """
    Demonstrates the non-power-of-2 padding pitfall (e.g. N=10 experts padded to 16):
      - Zero-padding (`0.0`) corrupts Top-2 whenever real logits are negative!
      - `-inf` padding preserves 100% exact Top-2 routing.
    Returns (zero_pad_corrupted, neg_inf_pad_exact).
    """
    rng = np.random.default_rng(7)
    real_logits = rng.standard_normal((64, 10)) - 2.0  # Negative logits (common pre-softmax)
    ref_idx = np.argsort(-real_logits, axis=1, kind="stable")[:, :2]

    # Buggy 0.0 padding to N=16
    zero_padded = np.pad(real_logits, ((0, 0), (0, 6)), constant_values=0.0)
    _, zero_top2, _, _ = bitonic_topk_network(zero_padded, K=2)
    zero_pad_corrupted = not bool(np.array_equal(zero_top2, ref_idx))

    # Correct -inf padding to N=16
    ninf_padded = np.pad(real_logits, ((0, 0), (0, 6)), constant_values=-np.inf)
    _, ninf_top2, _, _ = bitonic_topk_network(ninf_padded, K=2)
    neg_inf_pad_exact = bool(np.array_equal(ninf_top2, ref_idx))
    return zero_pad_corrupted, neg_inf_pad_exact


def print_report(warp_rows: List[WarpSimResult], moe_rows: List[MoeBenchRow]) -> None:
    print("GPU 32-Lane Warp Divergence & Parallel Depth Simulation:")
    print(
        f"{'N':>4} | {'QSort_Div%':>10} {'QSort_Eff%':>10} {'QSort_Cyc':>9} | "
        f"{'Bubble_D':>8} {'Biton_D':>7} {'Top2_D':>6} | {'Biton_Div%':>10} {'Biton_Eff%':>10}"
    )
    print("-" * 92)
    for w in warp_rows:
        print(
            f"{w.N:>4} | {w.qsort_divergent_branch_pct:>9.1f}% {w.qsort_simt_efficiency_pct:>9.1f}% "
            f"{w.qsort_serialized_steps:>9} | {w.bubble_depth:>8} {w.bitonic_depth:>7} "
            f"{w.bitonic_top2_depth:>6} | {w.bitonic_branch_div_pct:>9.1f}% {w.bitonic_simt_efficiency_pct:>9.1f}%"
        )

    print("\nMoE Top-K Routing Benchmark (4,096 Tokens, FP64):")
    print(
        f"{'N':>4} {'K':>2} | {'Exact':>5} | {'FullSt':>6} {'TopKSt':>6} | "
        f"{'FullCmp':>7} {'TopKCmp':>7} {'CmpSav':>7} | {'QSort_ms':>9} {'TopK_ms':>8} {'QSort/TopK':>10}"
    )
    print("-" * 94)
    for r in moe_rows:
        print(
            f"{r.N:>4} {r.K:>2} | {'PASS' if r.exact_match else 'FAIL':>5} | "
            f"{r.full_stages:>6} {r.topk_stages:>6} | {r.full_comps:>7} {r.topk_comps:>7} "
            f"{r.comp_saving_x:>6.2f}x | {r.qsort_ms:>8.1f}ms {r.bitonic_topk_ms:>7.2f}ms "
            f"{r.qsort_ms / max(r.bitonic_topk_ms, 1e-6):>9.1f}x"
        )


if __name__ == "__main__":
    ok8, c8 = verify_zero_one_exhaustive(8)
    ok16, c16 = verify_zero_one_exhaustive(16)
    print(f"Zero-One Exhaustive Check: N=8 ({c8:,} inputs)={'PASS' if ok8 else 'FAIL'}, "
          f"N=16 ({c16:,} inputs)={'PASS' if ok16 else 'FAIL'}\n")
    warps = [simulate_warp_divergence(n) for n in (8, 16, 32, 64, 128)]
    moe = run_moe_benchmarks()
    print_report(warps, moe)
    zp, ni = probe_non_pow2_padding_pitfall()
    print(f"\nNon-Pow2 Padding Pitfall (N=10->16): zero_pad_corrupted={zp}, neg_inf_pad_exact={ni}")
