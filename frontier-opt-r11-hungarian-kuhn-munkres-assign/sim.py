"""Kuhn-Munkres (Hungarian) O(N^3) Optimal Bipartite Assignment Simulator (Round 11, Agent 5).

Applies shortest-augmenting-path primal-dual assignment (Jonker-Volgenant / Kuhn-Munkres)
to MoE Expert-to-GPU placement and channel permutation, returning BOTH the optimal matching
and dual potentials (u, v) as an independent strong LP duality optimality certificate:
  - Dual feasibility:        u_i + v_j <= c_{i, j}  for all (i, j)
  - Complementary slackness: u_i + v_{pi(i)} == c_{i, pi(i)}  for all i
  - Zero duality gap:        sum_i u_i + sum_j v_j == sum_i c_{i, pi(i)}

Compares against:
  (a) Brute-Force O(N!) enumeration (for N <= 9)
  (b) Greedy edge-sorted matching
  (c) SciPy `linear_sum_assignment` reference
  (d) Naive O(N^4) Hungarian without `minv` slack caching (for graveyard.md)
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class HungarianResult:
    """Optimal bipartite assignment with independent primal-dual optimality certificate."""

    row_ind: np.ndarray
    col_ind: np.ndarray
    cost: float
    u: np.ndarray
    v: np.ndarray
    dual_obj: float
    duality_gap: float
    max_feas_violation: float
    max_slack_violation: float
    maximize: bool = False


@dataclass(frozen=True)
class MoEBenchRow:
    """Benchmark metrics for one MoE Expert-to-GPU assignment size N."""

    n: int
    bruteforce_ms: Optional[float]
    bruteforce_cost: Optional[float]
    greedy_ms: float
    greedy_cost: float
    hungarian_ms: float
    hungarian_cost: float
    scipy_ms: float
    scipy_cost: float
    duality_gap: float
    max_feas_violation: float
    greedy_gap_pct: float


def verify_dual_certificate(
    cost_matrix: np.ndarray,
    row_ind: np.ndarray,
    col_ind: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    maximize: bool = False,
) -> Tuple[float, float, float]:
    """Independently verify LP dual feasibility, complementary slackness, and duality gap.

    Returns (duality_gap, max_feas_violation, max_slack_violation).
    """
    C = np.asarray(cost_matrix, dtype=np.float64)
    primal = float(np.sum(C[row_ind, col_ind]))
    dual_obj = float(np.sum(u) + np.sum(v))
    duality_gap = abs(primal - dual_obj)

    if not maximize:
        # u_i + v_j <= c_{i,j}  => violation = max(0, u_i + v_j - c_{i,j})
        feas_viol = float(np.max(np.maximum(0.0, u[:, None] + v[None, :] - C)))
    else:
        # u_i + v_j >= c_{i,j}  => violation = max(0, c_{i,j} - u_i - v_j)
        feas_viol = float(np.max(np.maximum(0.0, C - (u[:, None] + v[None, :]))))

    slack_viol = float(np.max(np.abs((u[row_ind] + v[col_ind]) - C[row_ind, col_ind])))
    return duality_gap, feas_viol, slack_viol


def hungarian_assign(cost_matrix: np.ndarray, maximize: bool = False) -> HungarianResult:
    """Shortest-Augmenting-Path O(N^3) Kuhn-Munkres (Hungarian) algorithm with dual potentials.

    Handles square and rectangular matrices (M x N), negative costs, ties, and maximize mode.
    Returns exact optimal assignment AND certified dual potentials (u, v).
    """
    C_orig = np.asarray(cost_matrix, dtype=np.float64)
    if C_orig.ndim != 2:
        raise ValueError("cost_matrix must be 2D")
    M, N = C_orig.shape
    if M == 0 or N == 0:
        empty = np.array([], dtype=np.int64)
        return HungarianResult(
            row_ind=empty,
            col_ind=empty,
            cost=0.0,
            u=np.zeros(M, dtype=np.float64),
            v=np.zeros(N, dtype=np.float64),
            dual_obj=0.0,
            duality_gap=0.0,
            max_feas_violation=0.0,
            max_slack_violation=0.0,
            maximize=maximize,
        )

    # Transpose if M > N so we always solve with rows <= cols
    transposed = M > N
    C = C_orig.T if transposed else C_orig
    if maximize:
        C = -C
    n_rows, n_cols = C.shape

    # 1-indexed arrays for classic shortest-augmenting-path O(n_rows^2 * n_cols) algorithm
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)  # p[j] = matched row for column j (0 if unmatched)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    inf = float("inf")
    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            # Vectorized slack update over all unused columns j in 1..n_cols
            unused_mask = ~used[1:]
            cur = C[i0 - 1] - u[i0] - v[1:]
            improve = unused_mask & (cur < minv[1:])
            if np.any(improve):
                idx = np.nonzero(improve)[0] + 1
                minv[idx] = cur[improve]
                way[idx] = j0

            # Find minimum slack among unused columns
            unused_minv = np.where(unused_mask, minv[1:], inf)
            j1 = int(np.argmin(unused_minv)) + 1
            delta = float(minv[j1])

            # Primal-dual potential update: preserves u_i + v_j <= c_{ij} everywhere
            used_cols = np.nonzero(used)[0]
            u[p[used_cols]] += delta
            v[used_cols] -= delta
            minv[1:][unused_mask] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        # Augment matching along shortest alternating path
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    # Extract 0-indexed matching
    col_for_row = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            col_for_row[p[j] - 1] = j - 1

    u_out = u[1:].copy()
    v_out = v[1:].copy()

    # For rectangular n_rows < n_cols, unmatched columns have v_j = 0; dual feasibility holds
    # for all (i, j) since u_i + v_j <= c_{ij} throughout.
    if maximize:
        u_out = -u_out
        v_out = -v_out

    if transposed:
        # Rows and columns were swapped
        row_ind = col_for_row
        col_ind = np.arange(n_rows, dtype=np.int64)
        order = np.argsort(row_ind)
        row_ind = row_ind[order]
        col_ind = col_ind[order]
        u_final, v_final = v_out, u_out
    else:
        row_ind = np.arange(n_rows, dtype=np.int64)
        col_ind = col_for_row
        u_final, v_final = u_out, v_out

    primal_cost = float(np.sum(C_orig[row_ind, col_ind]))
    dual_obj = float(np.sum(u_final) + np.sum(v_final))
    duality_gap, feas_viol, slack_viol = verify_dual_certificate(
        C_orig, row_ind, col_ind, u_final, v_final, maximize=maximize
    )

    return HungarianResult(
        row_ind=row_ind,
        col_ind=col_ind,
        cost=primal_cost,
        u=u_final,
        v=v_final,
        dual_obj=dual_obj,
        duality_gap=duality_gap,
        max_feas_violation=feas_viol,
        max_slack_violation=slack_viol,
        maximize=maximize,
    )


def assign_bruteforce(cost_matrix: np.ndarray, maximize: bool = False) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact O(N!) brute-force enumeration over all permutations (for small N <= 9)."""
    C = np.asarray(cost_matrix, dtype=np.float64)
    M, N = C.shape
    if min(M, N) > 9:
        raise ValueError("Brute-force O(N!) is restricted to min(M, N) <= 9")
    transposed = M > N
    W = C.T if transposed else C
    r, c = W.shape
    best_cost = -float("inf") if maximize else float("inf")
    best_perm: Tuple[int, ...] = ()
    rows = range(r)
    for perm in itertools.permutations(range(c), r):
        val = sum(float(W[i, perm[i]]) for i in rows)
        if (maximize and val > best_cost) or (not maximize and val < best_cost):
            best_cost = val
            best_perm = perm
    if transposed:
        row_ind = np.array(best_perm, dtype=np.int64)
        col_ind = np.arange(r, dtype=np.int64)
        order = np.argsort(row_ind)
        return row_ind[order], col_ind[order], best_cost
    return np.arange(r, dtype=np.int64), np.array(best_perm, dtype=np.int64), best_cost


def assign_greedy(cost_matrix: np.ndarray, maximize: bool = False) -> Tuple[np.ndarray, np.ndarray, float]:
    """Global-edge-sorted greedy bipartite matching baseline (suboptimal local minimum)."""
    C = np.asarray(cost_matrix, dtype=np.float64)
    M, N = C.shape
    k = min(M, N)
    flat_order = np.argsort(-C.ravel() if maximize else C.ravel(), kind="mergesort")
    used_r = np.zeros(M, dtype=bool)
    used_c = np.zeros(N, dtype=bool)
    rows: List[int] = []
    cols: List[int] = []
    for idx in flat_order:
        r = int(idx // N)
        c = int(idx % N)
        if not used_r[r] and not used_c[c]:
            used_r[r] = True
            used_c[c] = True
            rows.append(r)
            cols.append(c)
            if len(rows) == k:
                break
    row_ind = np.array(rows, dtype=np.int64)
    col_ind = np.array(cols, dtype=np.int64)
    order = np.argsort(row_ind)
    row_ind = row_ind[order]
    col_ind = col_ind[order]
    return row_ind, col_ind, float(np.sum(C[row_ind, col_ind]))


def hungarian_naive_n4(cost_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Naive O(N^4) Kuhn-Munkres WITHOUT `minv` slack caching (for graveyard.md comparison).

    Re-scans the full S x (V \\ T) submatrix on every dual update step instead of maintaining
    the O(N) `minv` slack array, blowing up runtime from O(N^3) to O(N^4).
    """
    C = np.asarray(cost_matrix, dtype=np.float64)
    N = C.shape[0]
    assert C.shape == (N, N)
    u = np.min(C, axis=1).astype(np.float64)
    v = np.zeros(N, dtype=np.float64)
    match_r = np.full(N, -1, dtype=np.int64)
    match_c = np.full(N, -1, dtype=np.int64)
    eps = 1e-11

    for start in range(N):
        while match_r[start] == -1:
            # BFS on equality subgraph to find alternating tree (S, T)
            S = np.zeros(N, dtype=bool)
            T = np.zeros(N, dtype=bool)
            parent_c = np.full(N, -1, dtype=np.int64)
            queue = [start]
            S[start] = True
            aug_col = -1
            while queue and aug_col == -1:
                i = queue.pop(0)
                for j in range(N):
                    if not T[j] and abs((C[i, j] - u[i] - v[j])) <= eps:
                        T[j] = True
                        parent_c[j] = i
                        if match_c[j] == -1:
                            aug_col = j
                            break
                        nxt = int(match_c[j])
                        if not S[nxt]:
                            S[nxt] = True
                            queue.append(nxt)
            if aug_col != -1:
                # Augment along path
                j = aug_col
                while j != -1:
                    i = int(parent_c[j])
                    prev_j = int(match_r[i])
                    match_r[i] = j
                    match_c[j] = i
                    j = prev_j
            else:
                # O(N^2) full-matrix rescan for delta (no minv caching -> O(N^4) overall!)
                delta = float("inf")
                for i in range(N):
                    if S[i]:
                        for j in range(N):
                            if not T[j]:
                                slack = C[i, j] - u[i] - v[j]
                                if slack < delta:
                                    delta = slack
                u[S] += delta
                v[T] -= delta

    row_ind = np.arange(N, dtype=np.int64)
    return row_ind, match_r, float(np.sum(C[row_ind, match_r]))


def generate_moe_placement_cost(n: int, seed: int = 42) -> np.ndarray:
    """Generate realistic MoE Expert-to-GPU communication & load-balance placement cost matrix.

    Models a cluster with hierarchical NVLink (8 GPUs/node) + cross-node InfiniBand RDMA:
      - Experts have latent affinity coordinates & hot-token routing demand.
      - GPUs have node topology coordinates & thermal/bandwidth headroom.
      - Cost C[i, j] combines cross-node All-to-All communication penalty + bandwidth contention.
    """
    rng = np.random.default_rng(seed + n)
    gpus_per_node = min(8, n)
    n_nodes = max(1, (n + gpus_per_node - 1) // gpus_per_node)

    # Latent expert affinity to nodes + fine-grained per-GPU communication cost
    expert_node_traffic = rng.exponential(scale=10.0, size=(n, n_nodes))
    # Make each expert prefer 1-2 specific nodes strongly (realistic skewed MoE routing)
    hot_node = rng.integers(0, n_nodes, size=n)
    for i in range(n):
        expert_node_traffic[i, hot_node[i]] *= 3.5

    gpu_node = np.arange(n) // gpus_per_node
    # Cross-node RDMA penalty: traffic to all nodes other than gpu_node[j]
    total_traffic = np.sum(expert_node_traffic, axis=1, keepdims=True)
    local_traffic = expert_node_traffic[:, gpu_node]  # (n, n)
    rdma_cost = 4.0 * (total_traffic - local_traffic) + 0.5 * local_traffic

    # Add per-pair channel interference / memory-bank contention cost
    channel_cost = rng.uniform(0.0, 25.0, size=(n, n))
    # Round to integer microsecond-scaled costs so both exact integer & float parity are crisp
    return np.round(rdma_cost + channel_cost, 3)


def run_benchmarks(sizes: Tuple[int, ...] = (8, 32, 128, 256), seed: int = 42) -> List[MoEBenchRow]:
    """Benchmark Brute-Force, Greedy, Hungarian O(N^3), and SciPy on MoE Expert-to-GPU placement."""
    rows: List[MoEBenchRow] = []
    for n in sizes:
        C = generate_moe_placement_cost(n, seed=seed)

        bf_ms: Optional[float] = None
        bf_cost: Optional[float] = None
        if n <= 8:
            t0 = time.perf_counter()
            _, _, bf_cost = assign_bruteforce(C)
            bf_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _, _, greedy_cost = assign_greedy(C)
        greedy_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        h_res = hungarian_assign(C)
        hungarian_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        sr, sc = linear_sum_assignment(C)
        scipy_cost = float(np.sum(C[sr, sc]))
        scipy_ms = (time.perf_counter() - t0) * 1000.0

        gap_pct = ((greedy_cost - h_res.cost) / abs(h_res.cost)) * 100.0 if h_res.cost != 0 else 0.0
        rows.append(
            MoEBenchRow(
                n=n,
                bruteforce_ms=bf_ms,
                bruteforce_cost=bf_cost,
                greedy_ms=greedy_ms,
                greedy_cost=greedy_cost,
                hungarian_ms=hungarian_ms,
                hungarian_cost=h_res.cost,
                scipy_ms=scipy_ms,
                scipy_cost=scipy_cost,
                duality_gap=h_res.duality_gap,
                max_feas_violation=h_res.max_feas_violation,
                greedy_gap_pct=gap_pct,
            )
        )
    return rows


def main() -> None:
    print("=== MoE Expert-to-GPU Placement: Kuhn-Munkres O(N^3) vs Greedy vs Brute-Force ===")
    rows = run_benchmarks(sizes=(8, 32, 128, 256), seed=42)
    for r in rows:
        bf_str = f"BF={r.bruteforce_ms:.2f}ms (cost={r.bruteforce_cost:.3f}) | " if r.bruteforce_ms is not None else ""
        print(
            f"N={r.n:3d} | {bf_str}"
            f"Greedy={r.greedy_ms:.2f}ms (cost={r.greedy_cost:.3f}, +{r.greedy_gap_pct:.2f}% subopt) | "
            f"Hungarian={r.hungarian_ms:.2f}ms (cost={r.hungarian_cost:.3f}) | "
            f"SciPy={r.scipy_ms:.2f}ms (diff={abs(r.hungarian_cost - r.scipy_cost):.1e}) | "
            f"dual_gap={r.duality_gap:.1e}, feas_viol={r.max_feas_violation:.1e}"
        )

    # Naive O(N^4) without minv slack caching comparison at N=64 (for graveyard.md)
    C64 = generate_moe_placement_cost(64, seed=42)
    t0 = time.perf_counter()
    h64 = hungarian_assign(C64)
    t_n3 = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    _, _, c_n4 = hungarian_naive_n4(C64)
    t_n4 = (time.perf_counter() - t0) * 1000.0
    print(
        f"\nNaive O(N^4) vs O(N^3) minv-cached Hungarian (N=64): "
        f"O(N^4)={t_n4:.2f}ms vs O(N^3)={t_n3:.2f}ms ({t_n4/t_n3:.2f}x speedup, cost_diff={abs(c_n4 - h64.cost):.1e})"
    )

    # Adversarial greedy trap demonstration (arbitrarily bad local minimum)
    M_trap = 1000.0
    C_trap = np.array([[1.0, 2.0], [2.0, M_trap]], dtype=np.float64)
    _, _, g_trap = assign_greedy(C_trap)
    h_trap = hungarian_assign(C_trap)
    print(
        f"Adversarial 2x2 Greedy Trap (M={M_trap:.0f}): "
        f"Greedy={g_trap:.1f} vs Hungarian={h_trap.cost:.1f} ({g_trap / h_trap.cost:.1f}x worse!)"
    )


if __name__ == "__main__":
    main()
