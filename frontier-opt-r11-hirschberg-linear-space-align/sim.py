"""
frontier-opt-r11-hirschberg-linear-space-align/sim.py

Hirschberg's Divide-and-Conquer Linear-Space Sequence Alignment:
  - Standard O(N M) Needleman-Wunsch / Levenshtein traceback DP
  - Hirschberg O(min(N, M)) divide-and-conquer exact global alignment
  - Vectorized exact prefix-min DP row kernel (bit-identical to scalar recurrence)
  - Exact edit-script replay & cost verification, peak DP memory accounting,
    and geometric-series cell/time ratio benchmarking across N = 512, 1024, 2048.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Edit operation: (op_type, src_tok, tgt_tok)
#   "M": match (a, a), cost 0
#   "S": substitution (a, b), cost sub_cost
#   "D": deletion (a, None), cost del_cost
#   "I": insertion (None, b), cost ins_cost
EditOp = Tuple[str, Optional[int], Optional[int]]


@dataclass(frozen=True)
class AlignResult:
    cost: int
    ops: List[EditOp]
    peak_dp_bytes: int
    cells_evaluated: int
    elapsed_s: float


@dataclass(frozen=True)
class BenchmarkRow:
    n: int
    m: int
    std_cost: int
    hirsch_cost: int
    replay_valid: bool
    std_dp_bytes: int
    hirsch_dp_bytes: int
    mem_reduction_x: float
    std_cells: int
    hirsch_cells: int
    cell_ratio: float
    std_time_s: float
    hirsch_time_s: float
    time_ratio: float


def replay_alignment(
    ops: Sequence[EditOp],
    sub_cost: int = 1,
    del_cost: int = 1,
    ins_cost: int = 1,
) -> Tuple[List[int], List[int], int]:
    """Reconstruct source sequence, target sequence, and exact cost from an edit script."""
    src: List[int] = []
    tgt: List[int] = []
    cost = 0
    for kind, a, b in ops:
        if kind == "M":
            assert a is not None and b is not None and a == b
            src.append(a)
            tgt.append(b)
        elif kind == "S":
            assert a is not None and b is not None
            src.append(a)
            tgt.append(b)
            cost += sub_cost
        elif kind == "D":
            assert a is not None and b is None
            src.append(a)
            cost += del_cost
        elif kind == "I":
            assert a is None and b is not None
            tgt.append(b)
            cost += ins_cost
        else:
            raise ValueError(f"Unknown edit op: {kind}")
    return src, tgt, cost


def _dp_row_step_into(
    prev: np.ndarray,
    out: np.ndarray,
    a_val: int,
    b_arr: np.ndarray,
    offsets: np.ndarray,
    sub_cost: int,
    del_cost: int,
) -> None:
    """
    Exact vectorized Needleman-Wunsch / Levenshtein single-row recurrence into `out`:
      base[0] = prev[0] + del_cost
      base[j] = min(prev[j] + del_cost, prev[j-1] + (0 if a_val == b[j-1] else sub_cost))
      curr[j] = min(base[j], curr[j-1] + ins_cost)
              = min_{k <= j}(base[k] - k * ins_cost) + j * ins_cost
    Bit-identical to the scalar left-to-right recurrence for all non-negative costs.
    """
    out[0] = prev[0] + del_cost
    diag_cost = np.where(b_arr == a_val, 0, sub_cost)
    np.minimum(prev[1:] + del_cost, prev[:-1] + diag_cost, out=out[1:])
    np.subtract(out, offsets, out=out)
    np.minimum.accumulate(out, out=out)
    np.add(out, offsets, out=out)


def _nw_last_row(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    sub_cost: int,
    del_cost: int,
    ins_cost: int,
) -> Tuple[np.ndarray, int]:
    """
    Compute ONLY the last row of the DP table between a_arr and b_arr in O(len(b_arr)) space
    using two alternating pre-allocated int32 buffers (`prev`, `curr`).
    """
    n = len(a_arr)
    m = len(b_arr)
    offsets = np.arange(m + 1, dtype=np.int32) * ins_cost
    prev = offsets.copy()
    curr = np.empty(m + 1, dtype=np.int32)
    for i in range(n):
        _dp_row_step_into(prev, curr, int(a_arr[i]), b_arr, offsets, sub_cost, del_cost)
        prev, curr = curr, prev
    return prev, n * m


def _nw_table_traceback(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    sub_cost: int,
    del_cost: int,
    ins_cost: int,
) -> Tuple[int, List[EditOp], int]:
    """Full (N+1) x (M+1) DP table + traceback. Used for standard NW and tiny O(1) Hirschberg leaves."""
    n, m = len(a_arr), len(b_arr)
    dp = np.empty((n + 1, m + 1), dtype=np.int32)
    offsets = np.arange(m + 1, dtype=np.int32) * ins_cost
    dp[0] = offsets
    for i in range(n):
        _dp_row_step_into(dp[i], dp[i + 1], int(a_arr[i]), b_arr, offsets, sub_cost, del_cost)

    ops: List[EditOp] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            ai, bj = int(a_arr[i - 1]), int(b_arr[j - 1])
            step_c = 0 if ai == bj else sub_cost
            if dp[i, j] == dp[i - 1, j - 1] + step_c:
                ops.append(("M" if ai == bj else "S", ai, bj))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i, j] == dp[i - 1, j] + del_cost:
            ops.append(("D", int(a_arr[i - 1]), None))
            i -= 1
        else:
            ops.append(("I", None, int(b_arr[j - 1])))
            j -= 1
    ops.reverse()
    return int(dp[n, m]), ops, int(dp.nbytes)


def standard_nw_align(
    a: Sequence[int],
    b: Sequence[int],
    sub_cost: int = 1,
    del_cost: int = 1,
    ins_cost: int = 1,
) -> AlignResult:
    """
    Standard O(N M) Needleman-Wunsch / Levenshtein alignment with full (N+1) x (M+1) DP table
    and exact traceback.
    """
    t0 = time.perf_counter()
    a_arr = np.asarray(a, dtype=np.int32)
    b_arr = np.asarray(b, dtype=np.int32)
    cost, ops, peak_dp_bytes = _nw_table_traceback(a_arr, b_arr, sub_cost, del_cost, ins_cost)
    elapsed = time.perf_counter() - t0
    return AlignResult(
        cost=cost,
        ops=ops,
        peak_dp_bytes=peak_dp_bytes,
        cells_evaluated=len(a_arr) * len(b_arr),
        elapsed_s=elapsed,
    )


def _align_single_row(
    a_val: int,
    b_arr: np.ndarray,
    sub_cost: int,
    del_cost: int,
    ins_cost: int,
) -> List[EditOp]:
    """Exact optimal alignment of a 1-element sequence [a_val] to b_arr in O(|b|) time & space."""
    m = len(b_arr)
    if m == 0:
        return [("D", a_val, None)]

    best_cost = del_cost + m * ins_cost
    best_j = -1
    base_ins = (m - 1) * ins_cost
    for j in range(m):
        c = base_ins + (0 if int(b_arr[j]) == a_val else sub_cost)
        if c < best_cost:
            best_cost = c
            best_j = j

    if best_j == -1:
        ops: List[EditOp] = [("D", a_val, None)]
        ops.extend(("I", None, int(x)) for x in b_arr)
        return ops

    ops = [("I", None, int(x)) for x in b_arr[:best_j]]
    bj = int(b_arr[best_j])
    ops.append(("M" if a_val == bj else "S", a_val, bj))
    ops.extend(("I", None, int(x)) for x in b_arr[best_j + 1 :])
    return ops


def hirschberg_align(
    a: Sequence[int],
    b: Sequence[int],
    sub_cost: int = 1,
    del_cost: int = 1,
    ins_cost: int = 1,
    leaf_tile: int = 24,
) -> AlignResult:
    """
    Hirschberg's Divide-and-Conquer Exact Global Sequence Alignment in O(min(N, M)) space
    and O(N M) time (<= 2x work vs full DP table).

    Automatically orients the shorter sequence along the inner rolling DP buffer to guarantee
    strict O(min(N, M)) peak memory even for highly asymmetric lengths (N << M or N >> M).
    Constant-size leaf tiles (n_s <= leaf_tile and m_s <= leaf_tile, O(1) <= 2.5 KB) eliminate
    Python recursion overhead at tiny subproblems while preserving exact O(min(N, M)) scaling.
    """
    t0 = time.perf_counter()
    swapped = False
    if len(a) < len(b):
        swapped = True
        a, b = b, a
        del_cost, ins_cost = ins_cost, del_cost

    a_arr = np.asarray(a, dtype=np.int32)
    b_arr = np.asarray(b, dtype=np.int32)

    total_cells = 0
    # Peak live DP array bytes: 2 rolling rows (prev, curr) + 1 saved midpoint vector = 3 * (M+1) * 4
    # Freed before recursion so call stack never holds O(log N) copies of M-length rows.
    peak_dp_bytes = 3 * (len(b_arr) + 1) * 4
    # Only use leaf tile if it strictly fits inside the linear-space budget (never inflates O(min(N,M)))
    eff_tile = leaf_tile if (leaf_tile + 1) * (leaf_tile + 1) * 4 <= peak_dp_bytes else 1

    def _recurse(a_sub: np.ndarray, b_sub: np.ndarray) -> List[EditOp]:
        nonlocal total_cells, peak_dp_bytes
        n_s = len(a_sub)
        m_s = len(b_sub)

        if n_s == 0:
            return [("I", None, int(x)) for x in b_sub]
        if m_s == 0:
            return [("D", int(x), None) for x in a_sub]
        if n_s == 1:
            total_cells += m_s
            return _align_single_row(int(a_sub[0]), b_sub, sub_cost, del_cost, ins_cost)
        if n_s <= eff_tile and m_s <= eff_tile:
            total_cells += n_s * m_s
            _, leaf_ops, leaf_bytes = _nw_table_traceback(a_sub, b_sub, sub_cost, del_cost, ins_cost)
            if leaf_bytes > peak_dp_bytes:
                peak_dp_bytes = leaf_bytes
            return leaf_ops

        mid = n_s // 2
        a_top = a_sub[:mid]
        a_bot = a_sub[mid:]

        # Forward pass on top half, backward pass on reversed bottom half
        fwd, c_fwd = _nw_last_row(a_top, b_sub, sub_cost, del_cost, ins_cost)
        bwd, c_bwd = _nw_last_row(a_bot[::-1], b_sub[::-1], sub_cost, del_cost, ins_cost)
        total_cells += c_fwd + c_bwd

        # Optimal split column j* minimizing fwd[j] + bwd[m_s - j]
        split_j = int(np.argmin(fwd + bwd[::-1]))

        # Explicitly release midpoint score buffers before recursing -> O(min(N, M)) peak RAM
        del fwd, bwd

        left_ops = _recurse(a_top, b_sub[:split_j])
        right_ops = _recurse(a_bot, b_sub[split_j:])
        return left_ops + right_ops

    ops = _recurse(a_arr, b_arr)

    if swapped:
        unswapped: List[EditOp] = []
        for kind, x, y in ops:
            if kind == "M":
                unswapped.append(("M", y, x))
            elif kind == "S":
                unswapped.append(("S", y, x))
            elif kind == "D":
                unswapped.append(("I", None, x))
            elif kind == "I":
                unswapped.append(("D", y, None))
        ops = unswapped
        del_cost, ins_cost = ins_cost, del_cost

    _, _, cost = replay_alignment(ops, sub_cost=sub_cost, del_cost=del_cost, ins_cost=ins_cost)
    elapsed = time.perf_counter() - t0
    return AlignResult(
        cost=cost,
        ops=ops,
        peak_dp_bytes=peak_dp_bytes,
        cells_evaluated=total_cells,
        elapsed_s=elapsed,
    )


def generate_mutated_pair(
    length: int,
    vocab: int = 4,
    mutation_rate: float = 0.12,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Deterministic generator for realistic DNA/token sequence pairs with subs, dels, and ins."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, vocab, size=length, dtype=np.int32).tolist()
    b: List[int] = []
    for tok in a:
        r = rng.random()
        if r < mutation_rate / 3.0:
            continue
        elif r < 2.0 * mutation_rate / 3.0:
            b.append(int((tok + rng.integers(1, vocab)) % vocab))
        elif r < mutation_rate:
            b.append(int(rng.integers(0, vocab)))
            b.append(tok)
        else:
            b.append(tok)
    while len(b) < length:
        b.append(int(rng.integers(0, vocab)))
    b = b[:length]
    return a, b


def run_benchmark(
    lengths: Sequence[int] = (512, 1024, 2048),
    seed: int = 42,
) -> List[BenchmarkRow]:
    """Compare Standard O(N M) DP vs Hirschberg O(min(N, M)) across sequence lengths."""
    rows: List[BenchmarkRow] = []
    for idx, length in enumerate(lengths):
        a, b = generate_mutated_pair(length, vocab=4, mutation_rate=0.15, seed=seed + idx)
        res_std = standard_nw_align(a, b)
        res_hirsch = hirschberg_align(a, b)

        src_r, tgt_r, cost_r = replay_alignment(res_hirsch.ops)
        replay_ok = (src_r == a) and (tgt_r == b) and (cost_r == res_hirsch.cost == res_std.cost)

        mem_x = res_std.peak_dp_bytes / max(res_hirsch.peak_dp_bytes, 1)
        cell_ratio = res_hirsch.cells_evaluated / max(res_std.cells_evaluated, 1)
        time_ratio = res_hirsch.elapsed_s / max(res_std.elapsed_s, 1e-9)

        rows.append(
            BenchmarkRow(
                n=len(a),
                m=len(b),
                std_cost=res_std.cost,
                hirsch_cost=res_hirsch.cost,
                replay_valid=replay_ok,
                std_dp_bytes=res_std.peak_dp_bytes,
                hirsch_dp_bytes=res_hirsch.peak_dp_bytes,
                mem_reduction_x=mem_x,
                std_cells=res_std.cells_evaluated,
                hirsch_cells=res_hirsch.cells_evaluated,
                cell_ratio=cell_ratio,
                std_time_s=res_std.elapsed_s,
                hirsch_time_s=res_hirsch.elapsed_s,
                time_ratio=time_ratio,
            )
        )
    return rows


if __name__ == "__main__":
    results = run_benchmark((512, 1024, 2048), seed=42)
    print("Hirschberg Linear-Space Sequence Alignment Benchmark (Standard O(N M) vs Hirschberg O(min(N, M)))")
    print(f"{'N=M':>6} | {'Cost':>6} | {'Diff':>4} | {'Std DP RAM':>11} | {'Hirsch RAM':>10} | {'Mem Save':>9} | {'Cell Ratio':>10} | {'Time Ratio':>10}")
    print("-" * 88)
    for r in results:
        diff = abs(r.std_cost - r.hirsch_cost)
        print(
            f"{r.n:6d} | {r.hirsch_cost:6d} | {diff:4d} | "
            f"{r.std_dp_bytes / 1024:8.1f} KB | {r.hirsch_dp_bytes / 1024:7.1f} KB | "
            f"{r.mem_reduction_x:8.1f}x | {r.cell_ratio:9.4f}x | {r.time_ratio:9.2f}x"
        )
    n_big = 100_000
    std_big_gb = ((n_big + 1) * (n_big + 1) * 4) / (1024**3)
    hirsch_big_mb = (3 * (n_big + 1) * 4) / (1024**2)
    print(f"\n100k x 100k Projection: Standard DP = {std_big_gb:.2f} GB (OOM) vs Hirschberg = {hirsch_big_mb:.2f} MB ({std_big_gb * 1024 / hirsch_big_mb:,.0f}x lower RAM)")
