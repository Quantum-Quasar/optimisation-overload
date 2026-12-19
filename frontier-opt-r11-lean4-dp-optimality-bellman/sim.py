"""Python Bellman Dual-Potential & Quadrangle Total-Monotonicity Certificate Auditor.

Mirrors the Lean 4 formal proofs in `proofs.lean`:
1. Shortest-Path Dual-Potential Auditor:
   - Runs Dijkstra (non-negative graph) and Bellman-Ford (signed graph with negative edges)
   - Audits 100% of edges for dual feasibility `d[v] <= d[u] + w(u, v)` and 100% of predecessor
     edges for primal-dual tightness `d[v] == d[u] + w(u, v)` (Lean Theorem 10)
   - Detects negative cycles via dual infeasibility (Lean Theorem 11)
2. Quadrangle-Inequality / Total-Monotonicity & SMAWK / Divide-and-Conquer Row-Minima Auditor:
   - Verifies Monge property `F(i1,j1) + F(i2,j2) <= F(i1,j2) + F(i2,j1)` on `N = 256, 512`
   - Runs O(N) SMAWK and O(N log N) Divide-and-Conquer Monotone-Optima, verifying 100% exact
     match against O(N^2) brute force and reporting exact evaluation collapse!
3. Memoization Collapse Auditor:
   - Verifies exact equality and >86,000x call-count collapse at N = 30.
4. Graveyard Diagnostics:
   - Dijkstra failure on negative edge weights (dual violation!), unmemoized recursion blowup,
     and greedy failure when optimal substructure is misapplied (`coins=[1,3,4], target=6`).
"""

from dataclasses import dataclass, asdict
import heapq
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# 1. Shortest-Path Algorithms & Dual-Potential Certificate Auditor
# ---------------------------------------------------------------------------

Edge = Tuple[int, int, int]  # (u, v, weight)


def dijkstra(num_v: int, edges: Sequence[Edge], src: int) -> Tuple[List[float], List[Optional[int]]]:
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(num_v)]
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = [math.inf] * num_v
    pred: List[Optional[int]] = [None] * num_v
    dist[src] = 0.0
    pq: List[Tuple[float, int]] = [(0.0, src)]
    visited = [False] * num_v
    while pq:
        du, u = heapq.heappop(pq)
        if visited[u]:
            continue
        visited[u] = True
        for v, w in adj[u]:
            if du + w < dist[v]:
                dist[v] = du + w
                pred[v] = u
                heapq.heappush(pq, (dist[v], v))
    return dist, pred


def bellman_ford(
    num_v: int, edges: Sequence[Edge], src: int
) -> Tuple[List[float], List[Optional[int]], bool]:
    """Returns (dist, pred, has_negative_cycle)."""
    dist = [math.inf] * num_v
    pred: List[Optional[int]] = [None] * num_v
    dist[src] = 0.0
    for _ in range(num_v - 1):
        changed = False
        for u, v, w in edges:
            if dist[u] < math.inf and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                pred[v] = u
                changed = True
        if not changed:
            break
    # Check for negative-weight cycle
    for u, v, w in edges:
        if dist[u] < math.inf and dist[u] + w < dist[v]:
            return dist, pred, True
    return dist, pred, False


def audit_shortest_path_certificate(
    num_v: int, edges: Sequence[Edge], src: int, dist: Sequence[float], pred: Sequence[Optional[int]]
) -> Dict[str, Any]:
    """Verify Bellman primal-dual optimality certificate (Lean Theorems 9 & 10)."""
    edge_lookup: Dict[Tuple[int, int], int] = {}
    for u, v, w in edges:
        if (u, v) not in edge_lookup or w < edge_lookup[(u, v)]:
            edge_lookup[(u, v)] = w

    dual_violations = 0
    for u, v, w in edges:
        if dist[u] < math.inf and dist[v] > dist[u] + w:
            dual_violations += 1

    tight_violations = 0
    reachable = 0
    for v in range(num_v):
        if dist[v] < math.inf:
            reachable += 1
            if v == src:
                if dist[v] != 0:
                    tight_violations += 1
            else:
                p = pred[v]
                if p is None or (p, v) not in edge_lookup or dist[v] != dist[p] + edge_lookup[(p, v)]:
                    tight_violations += 1

    return {
        "reachable": reachable,
        "dual_violations": dual_violations,
        "tight_violations": tight_violations,
        "certified_optimal": (dual_violations == 0 and tight_violations == 0),
    }


def make_random_graph(
    num_v: int, num_e: int, allow_negative: bool, seed: int
) -> List[Edge]:
    rng = np.random.default_rng(seed)
    edges: List[Edge] = []
    # Backbone DAG ensures full reachability and zero negative cycles
    for i in range(num_v - 1):
        w = int(rng.integers(1, 20))
        edges.append((i, i + 1, w))
    while len(edges) < num_e:
        u = int(rng.integers(0, num_v))
        v = int(rng.integers(0, num_v))
        if u == v:
            continue
        if allow_negative:
            # Forward edges may be negative (DAG guarantees no negative cycles)
            if u < v:
                w = int(rng.integers(-15, 25))
            else:
                continue
        else:
            w = int(rng.integers(1, 50))
        edges.append((u, v, w))
    return edges


# ---------------------------------------------------------------------------
# 2. Quadrangle / Monge Matrix, Divide-and-Conquer DP & SMAWK O(N) Auditor
# ---------------------------------------------------------------------------


class MongeOracle:
    """1D/1D convex quadratic Monge matrix F(i, j) = dp[j] + (x[i] - y[j])^2 with evaluation counter."""

    def __init__(self, n: int, seed: int = 303) -> None:
        rng = np.random.default_rng(seed)
        self.n = n
        self.x = np.cumsum(rng.integers(1, 5, size=n)).astype(np.int64)
        self.y = np.cumsum(rng.integers(1, 5, size=n)).astype(np.int64)
        self.dp = rng.integers(0, 500, size=n).astype(np.int64)
        self.evals = 0

    def reset_counter(self) -> None:
        self.evals = 0

    def __call__(self, i: int, j: int) -> int:
        self.evals += 1
        d = int(self.x[i] - self.y[j])
        return int(self.dp[j]) + d * d


def verify_monge_property(oracle: MongeOracle, samples: int = 5000, seed: int = 11) -> bool:
    """Verify Quadrangle inequality F(i1, j1) + F(i2, j2) <= F(i1, j2) + F(i2, j1) on random 2x2 minors."""
    rng = np.random.default_rng(seed)
    n = oracle.n
    for _ in range(samples):
        i1, i2 = sorted(rng.choice(n, size=2, replace=False).tolist())
        j1, j2 = sorted(rng.choice(n, size=2, replace=False).tolist())
        lhs = oracle(i1, j1) + oracle(i2, j2)
        rhs = oracle(i1, j2) + oracle(i2, j1)
        if lhs > rhs:
            return False
    return True


def brute_force_row_minima(oracle: MongeOracle) -> Tuple[List[int], List[int], int]:
    oracle.reset_counter()
    n = oracle.n
    argmins: List[int] = []
    mins: List[int] = []
    for i in range(n):
        best_j = 0
        best_val = oracle(i, 0)
        for j in range(1, n):
            val = oracle(i, j)
            if val < best_val:
                best_val = val
                best_j = j
        argmins.append(best_j)
        mins.append(best_val)
    return argmins, mins, oracle.evals


def divide_and_conquer_row_minima(oracle: MongeOracle) -> Tuple[List[int], List[int], int]:
    """O(N log N) Divide-and-Conquer Monotone-Optima row-minima solver (Lean Theorem 12)."""
    oracle.reset_counter()
    n = oracle.n
    argmins = [0] * n
    mins = [0] * n

    def solve(row_lo: int, row_hi: int, col_lo: int, col_hi: int) -> None:
        if row_lo > row_hi:
            return
        mid = (row_lo + row_hi) // 2
        best_j = col_lo
        best_val = oracle(mid, col_lo)
        for j in range(col_lo + 1, col_hi + 1):
            val = oracle(mid, j)
            if val < best_val:
                best_val = val
                best_j = j
        argmins[mid] = best_j
        mins[mid] = best_val
        solve(row_lo, mid - 1, col_lo, best_j)
        solve(mid + 1, row_hi, best_j, col_hi)

    solve(0, n - 1, 0, n - 1)
    return argmins, mins, oracle.evals


def smawk_row_minima(oracle: MongeOracle) -> Tuple[List[int], List[int], int]:
    """O(N) SMAWK algorithm for totally monotone matrices (Aggarwal et al. 1987)."""
    oracle.reset_counter()
    n = oracle.n
    argmins = [0] * n
    mins = [0] * n

    def smawk_rec(rows: List[int], cols: List[int]) -> None:
        if not rows:
            return
        # REDUCE: prune columns down to at most len(rows)
        stack: List[int] = []
        for c in cols:
            while stack:
                r = rows[len(stack) - 1]
                if oracle(r, c) < oracle(r, stack[-1]):
                    stack.pop()
                else:
                    break
            if len(stack) < len(rows):
                stack.append(c)
        reduced_cols = stack

        if len(rows) == 1:
            r = rows[0]
            argmins[r] = reduced_cols[0]
            mins[r] = oracle(r, reduced_cols[0])
            return

        # Recurse on odd-indexed rows
        odd_rows = rows[1::2]
        smawk_rec(odd_rows, reduced_cols)

        # Interpolate even-indexed rows between neighboring odd-row argmins
        col_to_pos = {c: idx for idx, c in enumerate(reduced_cols)}
        for idx in range(0, len(rows), 2):
            r = rows[idx]
            lo_pos = 0 if idx == 0 else col_to_pos[argmins[rows[idx - 1]]]
            hi_pos = len(reduced_cols) - 1 if idx + 1 >= len(rows) else col_to_pos[argmins[rows[idx + 1]]]
            best_c = reduced_cols[lo_pos]
            best_v = oracle(r, best_c)
            for p in range(lo_pos + 1, hi_pos + 1):
                c = reduced_cols[p]
                v = oracle(r, c)
                if v < best_v:
                    best_v = v
                    best_c = c
            argmins[r] = best_c
            mins[r] = best_v

    smawk_rec(list(range(n)), list(range(n)))
    return argmins, mins, oracle.evals


# ---------------------------------------------------------------------------
# 3. Memoization Collapse & Graveyard Diagnostics
# ---------------------------------------------------------------------------


def fib_call_counts(n: int) -> Tuple[int, int, int, int]:
    """Returns (val_naive_or_formula, naive_calls, val_memo, memo_calls)."""
    # Exact recurrence matching Lean's `naiveRecCalls`: T(0)=1, T(1)=1, T(k+2)=1+T(k+1)+T(k)
    c0, c1 = 1, 1
    f0, f1 = 0, 1
    for _ in range(2, n + 1):
        c0, c1 = c1, 1 + c1 + c0
        f0, f1 = f1, f1 + f0
    naive_calls = c1 if n >= 1 else 1
    memo_calls = n + 1
    return f1, naive_calls, f1, memo_calls


def run_graveyard_diagnostics() -> Dict[str, Any]:
    """Quantify 3 rejected DP / shortest-path pitfalls documented in graveyard.md:
    1. Dijkstra on negative-edge graph -> fails dual certificate & returns wrong distance!
    2. Unmemoized recursion at N=30 -> 2,692,537 calls vs 31 memoized (86,856x blowup).
    3. Greedy coin change on [1, 3, 4], target=6 -> 3 coins vs DP optimal 2 coins (1.50x suboptimal).
    """
    # 1. Classic negative-edge counterexample where Dijkstra fails (settled v=3 before v=1 lowers it)
    neg_edges: List[Edge] = [(0, 1, 5), (0, 2, 2), (1, 3, -10), (2, 3, 2), (3, 4, 1)]
    d_dijk, p_dijk = dijkstra(5, neg_edges, src=0)
    d_bf, p_bf, neg_cyc = bellman_ford(5, neg_edges, src=0)
    audit_dijk = audit_shortest_path_certificate(5, neg_edges, 0, d_dijk, p_dijk)
    audit_bf = audit_shortest_path_certificate(5, neg_edges, 0, d_bf, p_bf)

    # 2. Negative-cycle detection test
    cyc_edges: List[Edge] = [(0, 1, 2), (1, 2, -4), (2, 0, 1)]
    _, _, detected_neg_cycle = bellman_ford(3, cyc_edges, src=0)

    # 3. Unmemoized call blowup at N=30
    _, naive_calls_30, _, memo_calls_30 = fib_call_counts(30)

    # 4. Greedy vs DP on coins=[1,3,4], target=6
    coins = [1, 3, 4]
    target = 6
    rem = target
    greedy_coins = 0
    for c in sorted(coins, reverse=True):
        while rem >= c:
            rem -= c
            greedy_coins += 1
    dp = [10**9] * (target + 1)
    dp[0] = 0
    for t in range(1, target + 1):
        for c in coins:
            if t >= c:
                dp[t] = min(dp[t], dp[t - c] + 1)
    dp_coins = dp[target]

    return {
        "dijkstra_neg_edge_certified": audit_dijk["certified_optimal"],
        "dijkstra_neg_edge_dist_v4": d_dijk[4],
        "bellman_ford_neg_edge_certified": audit_bf["certified_optimal"],
        "bellman_ford_neg_edge_dist_v4": d_bf[4],
        "negative_cycle_detected": detected_neg_cycle,
        "memo_collapse_n30_x": naive_calls_30 / memo_calls_30,
        "greedy_coin_suboptimality_x": greedy_coins / dp_coins,
    }


def run_all_audits() -> Dict[str, Any]:
    # 1. Shortest-path dual-potential audits
    g_pos = make_random_graph(128, 640, allow_negative=False, seed=401)
    d_pos, p_pos = dijkstra(128, g_pos, 0)
    sp_dijk = audit_shortest_path_certificate(128, g_pos, 0, d_pos, p_pos)

    g_neg = make_random_graph(64, 320, allow_negative=True, seed=402)
    d_neg, p_neg, has_cyc = bellman_ford(64, g_neg, 0)
    assert not has_cyc
    sp_bf = audit_shortest_path_certificate(64, g_neg, 0, d_neg, p_neg)

    # 2. Monge / SMAWK / Divide-and-Conquer audits on N = 256, 512
    monge_results: List[Dict[str, Any]] = []
    for n in (256, 512):
        oracle = MongeOracle(n, seed=500 + n)
        is_monge = verify_monge_property(oracle, samples=2000, seed=n)
        bf_arg, bf_min, bf_evals = brute_force_row_minima(oracle)
        dc_arg, dc_min, dc_evals = divide_and_conquer_row_minima(oracle)
        sm_arg, sm_min, sm_evals = smawk_row_minima(oracle)

        monotone_ok = all(bf_arg[i] <= bf_arg[i + 1] for i in range(n - 1))
        dc_exact = (dc_min == bf_min)
        sm_exact = (sm_min == bf_min)
        monge_results.append(
            {
                "N": n,
                "monge_verified": is_monge,
                "optima_monotone": monotone_ok,
                "brute_evals": bf_evals,
                "dc_evals": dc_evals,
                "smawk_evals": sm_evals,
                "dc_speedup_x": bf_evals / dc_evals,
                "smawk_speedup_x": bf_evals / sm_evals,
                "dc_exact": dc_exact,
                "smawk_exact": sm_exact,
            }
        )

    return {
        "shortest_path": {
            "dijkstra_128v": sp_dijk,
            "bellman_ford_signed_64v": sp_bf,
        },
        "monge_dp": monge_results,
        "diagnostics": run_graveyard_diagnostics(),
    }


if __name__ == "__main__":
    data = run_all_audits()
    print("=== Bellman Shortest-Path Dual-Potential Audits ===")
    for name, res in data["shortest_path"].items():
        print(f"  {name:<26}: {res}")
    print("\n=== Quadrangle Monotone-Optima (Divide-and-Conquer & SMAWK) ===")
    print(
        f"{'N':>5} {'Brute':>8} {'DC_O(NlgN)':>11} {'SMAWK_O(N)':>11} "
        f"{'DC_Cut':>8} {'SMAWK_Cut':>10} {'Exact':>6}"
    )
    for m in data["monge_dp"]:
        print(
            f"{m['N']:>5} {m['brute_evals']:>8} {m['dc_evals']:>11} {m['smawk_evals']:>11} "
            f"{m['dc_speedup_x']:>7.2f}x {m['smawk_speedup_x']:>9.2f}x "
            f"{str(m['dc_exact'] and m['smawk_exact']):>6}"
        )
    print("\n=== Graveyard Diagnostics ===")
    for k, v in data["diagnostics"].items():
        print(f"  {k}: {v}")
