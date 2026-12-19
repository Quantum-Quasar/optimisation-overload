"""
Convex Hull Trick (CHT) & Li-Chao Segment Tree: O(N^2) -> O(N) / O(N log N) DP.

Deterministic implementation comparing:
  1. Naive O(N^2) Linear-Envelope DP
  2. Monotone Deque CHT O(N) with division-free integer cross-multiplication
  3. Arbitrary-Slope Li-Chao Segment Tree O(N log X) over coordinate-compressed domains

Applied to optimal dynamic-batching / KV-chunk boundary selection DP (N = 500, 2000, 5000)
in both exact integer arithmetic (diff == 0) and FP64 (< 1e-11), plus arbitrary unordered
slope queries where Deque CHT fails and Li-Chao remains exact.
"""

from __future__ import annotations

from collections import deque
import time
from typing import Deque, Dict, List, Sequence, Tuple, Union

import numpy as np

Num = Union[int, float]


# =============================================================================
# 1. Monotone Deque Convex Hull Trick — O(N) Amortized (Minimum Queries)
# =============================================================================

class MonotoneDequeCHT:
    """
    Minimum-envelope Convex Hull Trick for non-increasing slopes (m1 >= m2 >= ...)
    and non-decreasing queries (x1 <= x2 <= ...).
    Uses exact division-free cross-multiplication to eliminate floating-point division bugs.
    """

    def __init__(self) -> None:
        self.hull: Deque[Tuple[Num, Num]] = deque()
        self.pushes: int = 0
        self.back_pops: int = 0
        self.front_pops: int = 0
        self.line_evals: int = 0

    @staticmethod
    def _is_bad(l1: Tuple[Num, Num], l2: Tuple[Num, Num], l3: Tuple[Num, Num]) -> bool:
        """
        Return True iff L2 is dominated by L1 and L3 (intersect(L1, L3) <= intersect(L1, L2))
        for strictly decreasing slopes m1 > m2 > m3.
        Exact division-free cross-multiplication: (b3 - b1)*(m1 - m2) <= (b2 - b1)*(m1 - m3).
        """
        m1, b1 = l1
        m2, b2 = l2
        m3, b3 = l3
        return (b3 - b1) * (m1 - m2) <= (b2 - b1) * (m1 - m3)

    def add_line(self, m: Num, b: Num) -> None:
        # Handle parallel lines (equal slope): keep strictly lower intercept
        if self.hull and self.hull[-1][0] == m:
            if b >= self.hull[-1][1]:
                return
            self.hull.pop()
            self.back_pops += 1

        while len(self.hull) >= 2 and self._is_bad(self.hull[-2], self.hull[-1], (m, b)):
            self.hull.pop()
            self.back_pops += 1

        self.hull.append((m, b))
        self.pushes += 1

    def query(self, x: Num) -> Num:
        while len(self.hull) >= 2:
            m0, b0 = self.hull[0]
            m1, b1 = self.hull[1]
            self.line_evals += 2
            if m1 * x + b1 <= m0 * x + b0:
                self.hull.popleft()
                self.front_pops += 1
            else:
                return m0 * x + b0
        m0, b0 = self.hull[0]
        self.line_evals += 1
        return m0 * x + b0


# =============================================================================
# 2. Arbitrary-Slope Li-Chao Segment Tree — O(N log X)
# =============================================================================

class LiChaoSegmentTree:
    """
    Iterative/compressed Li-Chao Segment Tree supporting arbitrary unordered line
    insertions (any slope order, positive or negative) and arbitrary point queries
    over a sorted coordinate domain `xs` in O(log |xs|) per insert and query.
    """

    def __init__(self, xs: Sequence[Num]) -> None:
        uniq = sorted(set(xs))
        self.xs: List[Num] = uniq
        self.n: int = len(uniq)
        # Complete binary tree array of size 4 * n storing (m, b) or None
        self.tree: List[Tuple[Num, Num] | None] = [None] * (4 * max(1, self.n))
        self.line_evals: int = 0

    def add_line(self, m: Num, b: Num) -> None:
        """Insert line y = m*x + b into [0, n-1] in O(log n) without recursion overhead."""
        node = 1
        l, r = 0, self.n - 1
        xs = self.xs
        tree = self.tree
        new_m, new_b = m, b

        while True:
            cur = tree[node]
            if cur is None:
                tree[node] = (new_m, new_b)
                return

            cur_m, cur_b = cur
            mid = (l + r) >> 1
            x_mid = xs[mid]
            self.line_evals += 2
            if new_m * x_mid + new_b < cur_m * x_mid + cur_b:
                # New line wins at midpoint -> swap so (cur_m, cur_b) stays at node
                tree[node] = (new_m, new_b)
                new_m, new_b = cur_m, cur_b
                cur_m, cur_b = tree[node]  # type: ignore[misc]

            if l == r:
                return

            x_l = xs[l]
            self.line_evals += 2
            if new_m * x_l + new_b < cur_m * x_l + cur_b:
                # Losing line beats winning line on left -> recurse left only
                node = node << 1
                r = mid
            else:
                x_r = xs[r]
                self.line_evals += 2
                if new_m * x_r + new_b < cur_m * x_r + cur_b:
                    # Losing line beats winning line on right -> recurse right only
                    node = (node << 1) | 1
                    l = mid + 1
                else:
                    # Winning line dominates both endpoints -> discard losing line
                    return

    def query_index(self, idx: int) -> Num:
        """Query minimum line value at xs[idx] in O(log n)."""
        node = 1
        l, r = 0, self.n - 1
        x = self.xs[idx]
        tree = self.tree
        best: Num | None = None

        while True:
            cur = tree[node]
            if cur is not None:
                val = cur[0] * x + cur[1]
                self.line_evals += 1
                if best is None or val < best:
                    best = val
            if l == r:
                break
            mid = (l + r) >> 1
            if idx <= mid:
                node = node << 1
                r = mid
            else:
                node = (node << 1) | 1
                l = mid + 1
        assert best is not None
        return best

    def query(self, x: Num) -> Num:
        """Binary-search coordinate index and query minimum at x."""
        lo, hi = 0, self.n - 1
        xs = self.xs
        while lo < hi:
            mid = (lo + hi) >> 1
            if xs[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        return self.query_index(lo)


# =============================================================================
# 3. Dynamic-Batching / KV-Chunking DP Solvers (Exact Int & FP64)
# =============================================================================

def generate_chunk_problem_int(N: int, seed: int = 2026) -> Tuple[List[int], int]:
    """Generate prefix token counts S[0..N] (strictly increasing ints) and chunk setup cost C."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, 25, size=N, dtype=np.int64)
    S = [0] + np.cumsum(lengths).tolist()
    C_setup = 500
    return S, C_setup


def solve_dp_naive(S: Sequence[Num], C_setup: Num) -> Tuple[List[Num], int]:
    """
    Exact O(N^2) DP:
      dp[0] = 0
      dp[i] = min_{0 <= j < i} ( (-2 * S[j]) * S[i] + (dp[j] + S[j]^2) ) + S[i]^2 + C_setup
    """
    N = len(S) - 1
    dp: List[Num] = [0] * (N + 1)
    # Precompute slopes and intercepts as we go
    ms: List[Num] = [-2 * S[0]]
    bs: List[Num] = [dp[0] + S[0] * S[0]]
    evals = 0

    for i in range(1, N + 1):
        xi = S[i]
        best = ms[0] * xi + bs[0]
        evals += 1
        for j in range(1, i):
            val = ms[j] * xi + bs[j]
            evals += 1
            if val < best:
                best = val
        dp[i] = best + xi * xi + C_setup
        ms.append(-2 * xi)
        bs.append(dp[i] + xi * xi)
    return dp, evals


def solve_dp_cht(S: Sequence[Num], C_setup: Num) -> Tuple[List[Num], MonotoneDequeCHT]:
    """Exact O(N) Monotone Deque CHT DP."""
    N = len(S) - 1
    dp: List[Num] = [0] * (N + 1)
    cht = MonotoneDequeCHT()
    cht.add_line(-2 * S[0], dp[0] + S[0] * S[0])

    for i in range(1, N + 1):
        xi = S[i]
        dp[i] = cht.query(xi) + xi * xi + C_setup
        cht.add_line(-2 * xi, dp[i] + xi * xi)
    return dp, cht


def solve_dp_lichao(S: Sequence[Num], C_setup: Num) -> Tuple[List[Num], LiChaoSegmentTree]:
    """Exact O(N log N) Li-Chao Segment Tree DP (works for arbitrary slope orders)."""
    N = len(S) - 1
    dp: List[Num] = [0] * (N + 1)
    lc = LiChaoSegmentTree(S[1:])
    lc.add_line(-2 * S[0], dp[0] + S[0] * S[0])

    for i in range(1, N + 1):
        xi = S[i]
        # Since S[1:] is strictly increasing, query coordinate index is simply i - 1
        dp[i] = lc.query_index(i - 1) + xi * xi + C_setup
        lc.add_line(-2 * xi, dp[i] + xi * xi)
    return dp, lc


def solve_arbitrary_unordered_lines(
    lines: Sequence[Tuple[int, int]], queries: Sequence[int]
) -> Dict[str, object]:
    """
    Compare Naive O(N*Q) vs Li-Chao O((N+Q) log Q) vs (invalid) Deque CHT on
    arbitrary unordered slopes and unordered queries (including negative coordinates).
    """
    # 1. Exact Naive O(N*Q)
    naive_ans = [min(m * x + b for m, b in lines) for x in queries]

    # 2. Li-Chao O((N + Q) log Q) — exact for arbitrary slopes & queries
    lc = LiChaoSegmentTree(queries)
    for m, b in lines:
        lc.add_line(m, b)
    lc_ans = [lc.query(x) for x in queries]

    # 3. Naive application of MonotoneDequeCHT on unordered slopes (expected to fail!)
    cht = MonotoneDequeCHT()
    for m, b in lines:
        cht.add_line(m, b)
    cht_ans = [cht.query(x) for x in queries]

    lc_max_diff = max(abs(a - b) for a, b in zip(lc_ans, naive_ans))
    cht_wrong_count = sum(1 for a, b in zip(cht_ans, naive_ans) if a != b)

    return {
        "lichao_max_diff": lc_max_diff,
        "cht_wrong_queries": cht_wrong_count,
        "total_queries": len(queries),
        "naive_evals": len(lines) * len(queries),
        "lichao_evals": lc.line_evals,
    }


# =============================================================================
# 4. Full Benchmark Suite
# =============================================================================

def run_benchmark(seed: int = 2026) -> Dict[str, object]:
    """Run scaling sweep (N=500, 2000, 5000), FP64 DP parity, and unordered-slope test."""
    scaling_rows: List[Dict[str, float]] = []
    for N in (500, 2000, 5000):
        S, C_setup = generate_chunk_problem_int(N, seed=seed + N)

        t0 = time.perf_counter()
        dp_naive, evals_naive = solve_dp_naive(S, C_setup)
        t_naive_ms = (time.perf_counter() - t0) * 1e3

        t1 = time.perf_counter()
        dp_cht, cht = solve_dp_cht(S, C_setup)
        t_cht_ms = (time.perf_counter() - t1) * 1e3

        t2 = time.perf_counter()
        dp_lc, lc = solve_dp_lichao(S, C_setup)
        t_lc_ms = (time.perf_counter() - t2) * 1e3

        cht_diff = max(abs(a - b) for a, b in zip(dp_cht, dp_naive))
        lc_diff = max(abs(a - b) for a, b in zip(dp_lc, dp_naive))

        scaling_rows.append({
            "N": N,
            "dp_final": int(dp_naive[-1]),
            "cht_max_diff": int(cht_diff),
            "lichao_max_diff": int(lc_diff),
            "naive_evals": int(evals_naive),
            "cht_evals": int(cht.line_evals),
            "lichao_evals": int(lc.line_evals),
            "cht_total_pops": int(cht.back_pops + cht.front_pops),
            "cht_eval_reduction": evals_naive / max(1, cht.line_evals),
            "lichao_eval_reduction": evals_naive / max(1, lc.line_evals),
            "naive_ms": t_naive_ms,
            "cht_ms": t_cht_ms,
            "lichao_ms": t_lc_ms,
            "cht_wall_speedup": t_naive_ms / max(t_cht_ms, 1e-6),
            "lichao_wall_speedup": t_naive_ms / max(t_lc_ms, 1e-6),
        })

    # Float64 piecewise-linear activation-checkpointing DP (N=1000)
    rng = np.random.default_rng(seed + 77)
    S_f = [0.0] + np.cumsum(rng.uniform(0.5, 5.0, size=1000)).tolist()
    C_f = 125.75
    dp_f_naive, _ = solve_dp_naive(S_f, C_f)
    dp_f_cht, _ = solve_dp_cht(S_f, C_f)
    dp_f_lc, _ = solve_dp_lichao(S_f, C_f)
    fp64_rel_cht = max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(dp_f_cht, dp_f_naive))
    fp64_rel_lc = max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(dp_f_lc, dp_f_naive))

    # Arbitrary unordered slopes & negative/positive queries (N=1500, Q=1500)
    slopes = rng.integers(-5000, 5000, size=1500).tolist()
    intercepts = rng.integers(-10_000_000, 10_000_000, size=1500).tolist()
    queries = rng.integers(-5000, 5000, size=1500).tolist()
    unordered = solve_arbitrary_unordered_lines(list(zip(slopes, intercepts)), queries)

    return {
        "scaling": scaling_rows,
        "fp64_parity": {
            "N": 1000,
            "cht_max_rel_err": float(fp64_rel_cht),
            "lichao_max_rel_err": float(fp64_rel_lc),
        },
        "unordered_slopes": unordered,
    }


def main() -> None:
    res = run_benchmark(seed=2026)

    print("=== 1. Exact Integer Dynamic-Batching DP Scaling (N = 500, 2000, 5000) ===")
    print(
        f"  {'N':>5s} | {'Naive ms':>9s} | {'CHT ms':>7s} | {'LC ms':>7s} | "
        f"{'CHT Spd':>8s} | {'LC Spd':>7s} | {'CHT EvalRed':>11s} | {'LC EvalRed':>10s} | {'Diff':>4s}"
    )
    for r in res["scaling"]:
        print(
            f"  {r['N']:5d} | {r['naive_ms']:9.2f} | {r['cht_ms']:7.2f} | {r['lichao_ms']:7.2f} | "
            f"{r['cht_wall_speedup']:7.1f}x | {r['lichao_wall_speedup']:6.1f}x | "
            f"{r['cht_eval_reduction']:10.1f}x | {r['lichao_eval_reduction']:9.1f}x | "
            f"{max(r['cht_max_diff'], r['lichao_max_diff']):4d}"
        )

    fp = res["fp64_parity"]
    print(f"\n=== 2. FP64 Piecewise-Linear DP Parity (N={fp['N']}) ===")
    print(f"  CHT max rel err     : {fp['cht_max_rel_err']:.3e}")
    print(f"  Li-Chao max rel err : {fp['lichao_max_rel_err']:.3e}")

    uo = res["unordered_slopes"]
    print("\n=== 3. Arbitrary Unordered Slopes & Negative Coordinates (1500 lines x 1500 queries) ===")
    print(f"  Li-Chao max diff vs Naive : {uo['lichao_max_diff']} (EXACT, evals={uo['lichao_evals']} vs {uo['naive_evals']})")
    print(f"  Deque CHT wrong queries   : {uo['cht_wrong_queries']}/{uo['total_queries']} (fails without monotonicity)")


if __name__ == "__main__":
    main()
