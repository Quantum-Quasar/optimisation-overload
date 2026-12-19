"""
Tarjan O(V + E) SCC Condensation & Peak-Memory-Minimizing DAG Execution Scheduler
(frontier-opt-r11-tarjan-scc-topo-schedule)

Implements:
  1. Iterative Tarjan O(V + E) Strongly Connected Components (immune to Python RecursionError)
  2. Iterative Kosaraju O(V + E) Reference SCC (for 100% partition cross-verification)
  3. Exact SCC Condensation into an acyclic supernode DAG
  4. Naive BFS (FIFO Kahn) Topological Scheduler
  5. Sethi-Ullman / Min-Peak-Memory Topological Scheduler + Live-Tensor Buffer Allocator
  6. Exact Numerical Execution Equivalence Verifier across realistic DAGs (V = 128..2048)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import time
from typing import Dict, List, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Iterative Tarjan O(V + E) SCC & DAG Condensation
# ---------------------------------------------------------------------------

def tarjan_scc_iterative(n: int, adj: List[List[int]]) -> Tuple[List[List[int]], List[int]]:
    """
    Iterative single-pass Tarjan's O(V + E) SCC algorithm.
    Avoids Python recursion limit on deep graphs (e.g. V = 5,000 chains).
    Returns (sccs, comp_id) where `sccs` is a list of vertex lists and
    `comp_id[v]` is the SCC index of vertex v.
    """
    index_counter = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    tarjan_stack: List[int] = []
    sccs: List[List[int]] = []
    comp_id = [-1] * n

    # Explicit DFS call stack: (vertex, next_neighbor_idx)
    call_stack: List[Tuple[int, int]] = []

    for start in range(n):
        if indices[start] != -1:
            continue
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = True
        call_stack.append((start, 0))

        while call_stack:
            v, ni = call_stack[-1]
            nbrs = adj[v]
            if ni < len(nbrs):
                call_stack[-1] = (v, ni + 1)
                w = nbrs[ni]
                if indices[w] == -1:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    cid = len(sccs)
                    comp: List[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        comp_id[w] = cid
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)

    return sccs, comp_id


def kosaraju_scc_iterative(n: int, adj: List[List[int]]) -> List[Set[int]]:
    """Reference iterative Kosaraju O(V + E) SCC algorithm for exact cross-verification."""
    visited = [False] * n
    finish_order: List[int] = []

    for start in range(n):
        if visited[start]:
            continue
        stack: List[Tuple[int, int]] = [(start, 0)]
        visited[start] = True
        while stack:
            v, ni = stack[-1]
            if ni < len(adj[v]):
                stack[-1] = (v, ni + 1)
                w = adj[v][ni]
                if not visited[w]:
                    visited[w] = True
                    stack.append((w, 0))
            else:
                stack.pop()
                finish_order.append(v)

    rev_adj: List[List[int]] = [[] for _ in range(n)]
    for u in range(n):
        for v in adj[u]:
            rev_adj[v].append(u)

    visited = [False] * n
    sccs: List[Set[int]] = []
    for start in reversed(finish_order):
        if visited[start]:
            continue
        comp: Set[int] = set()
        dfs = [start]
        visited[start] = True
        while dfs:
            v = dfs.pop()
            comp.add(v)
            for w in rev_adj[v]:
                if not visited[w]:
                    visited[w] = True
                    dfs.append(w)
        sccs.append(comp)
    return sccs


def condense_dag(n: int, adj: List[List[int]], sccs: List[List[int]], comp_id: List[int]) -> List[List[int]]:
    """Contracts each SCC into a single supernode, returning an acyclic condensation DAG."""
    num_c = len(sccs)
    seen_edges: List[Set[int]] = [set() for _ in range(num_c)]
    for u in range(n):
        cu = comp_id[u]
        for v in adj[u]:
            cv = comp_id[v]
            if cu != cv:
                seen_edges[cu].add(cv)
    return [sorted(s) for s in seen_edges]


def is_valid_topo_order(n: int, adj: List[List[int]], order: List[int]) -> bool:
    """Checks 100% dependency legality: every edge u -> v satisfies pos[u] < pos[v]."""
    if len(order) != n or len(set(order)) != n:
        return False
    pos = [0] * n
    for idx, u in enumerate(order):
        pos[u] = idx
    for u in range(n):
        for v in adj[u]:
            if pos[u] >= pos[v]:
                return False
    return True


# ---------------------------------------------------------------------------
# 2. Naive BFS vs Sethi-Ullman / Min-Peak-Memory Topological Schedulers
# ---------------------------------------------------------------------------

def _build_preds(n: int, adj: List[List[int]]) -> List[List[int]]:
    preds: List[List[int]] = [[] for _ in range(n)]
    for u in range(n):
        for v in adj[u]:
            preds[v].append(u)
    return preds


def schedule_bfs(n: int, adj: List[List[int]]) -> List[int]:
    """Naive FIFO Kahn (Breadth-First) topological schedule."""
    indeg = [0] * n
    for u in range(n):
        for v in adj[u]:
            indeg[v] += 1
    q: deque[int] = deque(u for u in range(n) if indeg[u] == 0)
    order: List[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order


def _compute_sethi_ullman_labels(
    n: int, adj: List[List[int]], preds: List[List[int]], sizes: List[float]
) -> List[float]:
    """
    Computes bottom-up Ershov / Sethi-Ullman register/memory requirement labels
    in topological order:
      - Leaf (no preds): su[u] = sizes[u]
      - Internal node with predecessors p_1..p_k sorted by descending su[p]:
        su[u] = max(sizes[u], max_i (su[p_i] + sum_{j < i} sizes[p_j]))
    Exact optimal peak memory on trees, and strong memory-pressure heuristic on general DAGs.
    """
    topo = schedule_bfs(n, adj)
    su = [0.0] * n
    for u in topo:
        ps = preds[u]
        if not ps:
            su[u] = sizes[u]
        else:
            ps_sorted = sorted(ps, key=lambda p: (-su[p], -sizes[p]))
            held = 0.0
            peak = sizes[u]
            for p in ps_sorted:
                need = held + su[p]
                if need > peak:
                    peak = need
                held += sizes[p]
            # At evaluation of u, all preds + u's output are simultaneously live
            if held + sizes[u] > peak:
                peak = held + sizes[u]
            su[u] = peak
    return su


def schedule_sethi_ullman_tree(
    n: int, adj: List[List[int]], sizes: List[float]
) -> List[int]:
    """
    Exact Sethi-Ullman recursive-order (iterative) schedule for expression trees
    (every non-root node has out-degree 1): evaluates heavier subtree first!
    """
    preds = _build_preds(n, adj)
    su = _compute_sethi_ullman_labels(n, adj, preds, sizes)
    roots = [u for u in range(n) if len(adj[u]) == 0]
    order: List[int] = []
    visited = [False] * n

    for root in sorted(roots, key=lambda r: -su[r]):
        # Iterative post-order traversal visiting heavier child first
        stack: List[Tuple[int, bool]] = [(root, False)]
        while stack:
            u, expanded = stack.pop()
            if visited[u]:
                continue
            if expanded:
                visited[u] = True
                order.append(u)
            else:
                stack.append((u, True))
                # Push children in ASCENDING su order so DESCENDING (heavier) pops first!
                children = sorted(preds[u], key=lambda p: (su[p], sizes[p]))
                for c in children:
                    if not visited[c]:
                        stack.append((c, False))
    return order


def schedule_min_peak_memory(
    n: int, adj: List[List[int]], sizes: List[float]
) -> List[int]:
    """
    Peak-Memory-Minimizing DAG Topological Scheduler:
      - If the DAG is a forest/tree (every node has out-degree <= 1), runs exact
        Sethi-Ullman heavier-subtree-first scheduling.
      - On general multi-branch / skip-connection DAGs, runs a greedy min-peak-memory
        priority scheduler: among all currently ready nodes, selects the node that
        maximizes immediate freed memory (finishing already-open branches first before
        opening new source branches), tie-broken by depth-first recency & Sethi-Ullman weight.
    """
    if all(len(adj[u]) <= 1 for u in range(n)):
        return schedule_sethi_ullman_tree(n, adj, sizes)

    preds = _build_preds(n, adj)
    su = _compute_sethi_ullman_labels(n, adj, preds, sizes)
    indeg = [len(preds[u]) for u in range(n)]
    rem_consumers = [len(adj[u]) for u in range(n)]

    ready: List[int] = [u for u in range(n) if indeg[u] == 0]
    ready_set: Set[int] = set(ready)
    # Assign DFS post-order rank to keep execution tightly localized inside one branch
    order: List[int] = []
    step_ready = [0] * n
    tick = 0

    while ready_set:
        # Score each ready node:
        #   net_delta = sizes[u] - sum(sizes[p] for p in preds[u] if rem_consumers[p] == 1)
        # Prefer:
        #   1. Non-leaf nodes that free live memory (negative net_delta)
        #   2. Most recently unblocked node (LIFO / depth-first locality)
        #   3. Heavier Sethi-Ullman subtree when opening a fresh branch
        best_u = -1
        best_key = (1e18, 1, 1, 1e18)
        for u in ready_set:
            freed = 0.0
            for p in preds[u]:
                if rem_consumers[p] == 1:
                    freed += sizes[p]
            net_delta = sizes[u] - freed
            is_leaf = 1 if len(preds[u]) == 0 else 0
            # Strongly prefer freeing/consuming active tensors over opening new leaves
            key = (is_leaf, net_delta, -step_ready[u], -su[u])
            if best_u == -1 or key < best_key:
                best_key = key
                best_u = u

        ready_set.remove(best_u)
        order.append(best_u)
        tick += 1

        # Update consumer counts of predecessors
        for p in preds[best_u]:
            rem_consumers[p] -= 1

        # Unblock newly ready successors
        for v in adj[best_u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                step_ready[v] = tick
                ready_set.add(v)

    return order


# ---------------------------------------------------------------------------
# 3. Live-Tensor Buffer Allocator & Numerical Execution Equivalence
# ---------------------------------------------------------------------------

def simulate_peak_memory(
    n: int, adj: List[List[int]], sizes: List[float], order: List[int]
) -> Tuple[float, float]:
    """
    Simulates live activation RAM under exact eager freeing:
      - Before executing op u, allocates sizes[u] for its output tensor.
      - After u finishes, decrements remaining consumer count of each predecessor p;
        frees sizes[p] immediately when remaining_consumers[p] == 0.
    Returns (peak_memory, final_live_memory).
    """
    assert is_valid_topo_order(n, adj, order), "Schedule violates DAG dependencies!"
    preds = _build_preds(n, adj)
    rem_consumers = [len(adj[u]) for u in range(n)]

    live = 0.0
    peak = 0.0
    for u in order:
        live += sizes[u]
        if live > peak:
            peak = live
        for p in preds[u]:
            rem_consumers[p] -= 1
            if rem_consumers[p] == 0:
                live -= sizes[p]
    return peak, live


def execute_dag_numerically(
    n: int, adj: List[List[int]], order: List[int], seed: int = 20261219
) -> np.ndarray:
    """Executes deterministic nonlinear tensor ops along `order` to verify numerical equivalence."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(n)
    preds = _build_preds(n, adj)
    vals = np.zeros(n, dtype=np.float64)
    for u in order:
        acc = base[u]
        for p in preds[u]:
            acc += 0.35 * vals[p]
        vals[u] = float(np.tanh(acc))
    return vals


# ---------------------------------------------------------------------------
# 4. Realistic Computation DAG & Cyclic Graph Generators
# ---------------------------------------------------------------------------

def make_binary_expression_tree(height: int) -> Tuple[int, List[List[int]], List[float]]:
    """Complete binary expression tree of height `height`: 2^(h+1) - 1 ops, 2^h leaves."""
    n = (1 << (height + 1)) - 1
    adj: List[List[int]] = [[] for _ in range(n)]
    # Root is node 0; children of i are 2*i+1 and 2*i+2, edges point child -> parent
    for i in range(n):
        left = 2 * i + 1
        right = 2 * i + 2
        if left < n:
            adj[left].append(i)
        if right < n:
            adj[right].append(i)
    sizes = [1.0] * n
    return n, adj, sizes


def make_multibranch_transformer_dag(
    num_stages: int, branches: int = 8, branch_depth: int = 4
) -> Tuple[int, List[List[int]], List[float]]:
    """
    Multi-branch parallel Transformer / MoE computation DAG:
    Each stage fans out into `branches` parallel expert/head chains of length `branch_depth`
    and reduces them into a merge/LayerNorm node, with residual skip connections.
    """
    adj: List[List[int]] = []
    sizes: List[float] = []

    def add_node(sz: float) -> int:
        idx = len(adj)
        adj.append([])
        sizes.append(sz)
        return idx

    prev_merge = add_node(4.0)
    for _ in range(num_stages):
        branch_ends: List[int] = []
        for b in range(branches):
            cur = prev_merge
            for d in range(branch_depth):
                # Realistic 4x FFN / attention-score expansion inside each branch (24 MB -> 2 MB proj)
                if d == 1:
                    sz = 24.0
                elif d == branch_depth - 1:
                    sz = 2.0
                else:
                    sz = 12.0
                nxt = add_node(sz)
                adj[cur].append(nxt)
                cur = nxt
            branch_ends.append(cur)
        merge = add_node(4.0)
        adj[prev_merge].append(merge)  # Residual skip
        for end in branch_ends:
            adj[end].append(merge)
        prev_merge = merge

    return len(adj), adj, sizes


def make_unet_multiscale_dag(
    num_blocks: int = 16, branches: int = 4
) -> Tuple[int, List[List[int]], List[float]]:
    """
    Multi-scale U-Net / Inception-style DAG with parallel multi-kernel conv branches
    and encoder-decoder skip connections.
    """
    adj: List[List[int]] = []
    sizes: List[float] = []

    def add_node(sz: float) -> int:
        idx = len(adj)
        adj.append([])
        sizes.append(sz)
        return idx

    # Encoder with multi-branch inception blocks
    skips: List[int] = []
    cur = add_node(4.0)
    half = num_blocks // 2
    for stage in range(half):
        scale_sz = 16.0 / (2 ** min(stage, 3))
        ends: List[int] = []
        for b in range(branches):
            p = cur
            # Inverted-bottleneck 4x expansion inside each Inception/ConvNeXt branch
            for step_sz in (scale_sz * 2.0, scale_sz * 4.0, scale_sz * 0.5):
                nd = add_node(step_sz)
                adj[p].append(nd)
                p = nd
            ends.append(p)
        join = add_node(scale_sz)
        for e in ends:
            adj[e].append(join)
        skips.append(join)
        cur = join

    # Decoder fusing skips in reverse order
    for stage in range(half - 1, -1, -1):
        scale_sz = 16.0 / (2 ** min(stage, 3))
        up = add_node(scale_sz)
        adj[cur].append(up)
        adj[skips[stage]].append(up)
        ends = []
        for b in range(branches):
            p = up
            for step_sz in (scale_sz * 3.0, scale_sz * 0.5):
                nd = add_node(step_sz)
                adj[p].append(nd)
                p = nd
            ends.append(p)
        join = add_node(scale_sz)
        for e in ends:
            adj[e].append(join)
        cur = join

    return len(adj), adj, sizes


def make_cyclic_test_graph(n: int = 200, seed: int = 20261219) -> List[List[int]]:
    """Directed graph with multiple fused loop-nest cycles, singletons, and DAG bridges."""
    rng = np.random.default_rng(seed)
    adj: List[List[int]] = [[] for _ in range(n)]
    # Plant 5 disjoint cycles of sizes 4, 7, 10, 15, 20
    cursor = 0
    for csize in (4, 7, 10, 15, 20):
        for i in range(csize):
            adj[cursor + i].append(cursor + ((i + 1) % csize))
        cursor += csize
    # Add forward DAG edges connecting components & singletons (preserving planted SCCs)
    for u in range(n - 1):
        if rng.random() < 0.35:
            v = int(rng.integers(u + 1, min(n, u + 15)))
            if v not in adj[u]:
                adj[u].append(v)
    return adj


# ---------------------------------------------------------------------------
# 5. Graveyard Probes & Benchmark Runner
# ---------------------------------------------------------------------------

def probe_deep_chain_iterative_vs_recursive(depth: int = 2500) -> Tuple[bool, bool]:
    """
    Demonstrates that recursive DFS hits Python's RecursionError on a deep linear chain
    of length 2500, while iterative Tarjan succeeds cleanly in O(V + E).
    """
    adj: List[List[int]] = [[i + 1] if i + 1 < depth else [] for i in range(depth)]
    sccs, _ = tarjan_scc_iterative(depth, adj)
    iter_ok = (len(sccs) == depth)

    def recursive_dfs(u: int, vis: List[bool]) -> None:
        vis[u] = True
        for w in adj[u]:
            if not vis[w]:
                recursive_dfs(w, vis)

    rec_failed = False
    try:
        recursive_dfs(0, [False] * depth)
    except RecursionError:
        rec_failed = True
    return iter_ok, rec_failed


@dataclass
class DagBenchRow:
    name: str
    V: int
    E: int
    topo_valid: bool
    num_equiv: bool
    bfs_peak: float
    opt_peak: float
    mem_reduction_x: float
    sched_ms: float


def run_benchmark_suite() -> List[DagBenchRow]:
    graphs = [
        ("BinaryExprTree_h7", *make_binary_expression_tree(7)),
        ("BinaryExprTree_h10", *make_binary_expression_tree(10)),
        ("TransformerMoE_128", *make_multibranch_transformer_dag(num_stages=4, branches=8, branch_depth=4)),
        ("TransformerMoE_512", *make_multibranch_transformer_dag(num_stages=16, branches=8, branch_depth=4)),
        ("TransformerMoE_2048", *make_multibranch_transformer_dag(num_stages=64, branches=8, branch_depth=4)),
        ("UNetMultiScale_512", *make_unet_multiscale_dag(num_blocks=36, branches=6)),
    ]
    rows: List[DagBenchRow] = []
    for name, n, adj, sizes in graphs:
        E = sum(len(x) for x in adj)
        bfs_ord = schedule_bfs(n, adj)
        t0 = time.perf_counter()
        opt_ord = schedule_min_peak_memory(n, adj, sizes)
        sched_ms = (time.perf_counter() - t0) * 1e3

        topo_ok = is_valid_topo_order(n, adj, bfs_ord) and is_valid_topo_order(n, adj, opt_ord)
        bfs_peak, _ = simulate_peak_memory(n, adj, sizes, bfs_ord)
        opt_peak, _ = simulate_peak_memory(n, adj, sizes, opt_ord)

        v_bfs = execute_dag_numerically(n, adj, bfs_ord)
        v_opt = execute_dag_numerically(n, adj, opt_ord)
        num_ok = float(np.max(np.abs(v_bfs - v_opt))) < 1e-12

        rows.append(
            DagBenchRow(
                name=name,
                V=n,
                E=E,
                topo_valid=topo_ok,
                num_equiv=num_ok,
                bfs_peak=bfs_peak,
                opt_peak=opt_peak,
                mem_reduction_x=bfs_peak / max(opt_peak, 1e-9),
                sched_ms=sched_ms,
            )
        )
    return rows


def print_report(rows: List[DagBenchRow]) -> None:
    hdr = (
        f"{'Graph':<22} | {'V':>5} {'E':>5} | {'Topo':>4} {'Num':>4} | "
        f"{'BFS_Peak':>9} {'Opt_Peak':>9} {'Mem_Save':>9} | {'Sched_ms':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r.name:<22} | {r.V:>5} {r.E:>5} | {'PASS' if r.topo_valid else 'FAIL':>4} "
            f"{'PASS' if r.num_equiv else 'FAIL':>4} | {r.bfs_peak:>9.1f} {r.opt_peak:>9.1f} "
            f"{r.mem_reduction_x:>8.2f}x | {r.sched_ms:>7.2f}ms"
        )


if __name__ == "__main__":
    # Verify Tarjan vs Kosaraju on cyclic graph
    g_cyc = make_cyclic_test_graph(200)
    sccs_t, cid = tarjan_scc_iterative(200, g_cyc)
    sccs_k = kosaraju_scc_iterative(200, g_cyc)
    match = ({frozenset(c) for c in sccs_t} == {frozenset(c) for c in sccs_k})
    cond = condense_dag(200, g_cyc, sccs_t, cid)
    cond_ord = schedule_bfs(len(sccs_t), cond)
    cond_acyclic = is_valid_topo_order(len(sccs_t), cond, cond_ord)
    print(f"Tarjan vs Kosaraju (V=200 cyclic): match={match}, SCCs={len(sccs_t)}, condensation_DAG_acyclic={cond_acyclic}\n")

    rows = run_benchmark_suite()
    print_report(rows)
    iter_ok, rec_fail = probe_deep_chain_iterative_vs_recursive(2500)
    print(f"\nDeep Chain (V=2500): iterative_tarjan_ok={iter_ok}, recursive_dfs_overflowed={rec_fail}")
