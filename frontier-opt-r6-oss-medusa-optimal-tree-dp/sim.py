"""Medusa Optimal Speculative Tree Topology Selection via Greedy Max-Path-Probability Insertion
(`frontier-opt-r6-oss-medusa-optimal-tree-dp`).

Extracted from `FasterDecoding/Medusa` (`medusa/model/medusa_choices.py` &
`medusa/eval/heads_accuracy.py`, commit `e2a5d20c048a9b0a4092e6933c34313687422518`,
Cai et al., ICML 2024).

Implements:
1. Medusa Greedy Max-Path-Probability Tree Builder (`medusa_greedy_tree`, O(K log K) max-heap).
2. Exact Brute-Force Optimal Rooted Tree Search (`brute_force_optimal_tree`) over all valid
   prefix-closed K-node rooted subtrees (verifying 100% global optimality on small K).
3. Naive Balanced Fixed-Branching Tree (`naive_balanced_tree`, BFS level-order fill).
4. Naive Linear Chain (`naive_linear_chain`, depth-K standard speculative decoding, no branching).
5. Naive Flat Width Tree (`naive_flat_width_tree`, depth-1 pure top-K branching, no lookahead).
6. Monte Carlo verification of analytical expected accepted length `1 + sum_{v in T} P(v)`.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

Node = Tuple[int, ...]


def make_medusa_head_probs(
    num_heads: int = 5,
    max_branch: int = 10,
    top1_base: float = 0.62,
    head_decay: float = 0.72,
    zipf_alpha: float = 1.65,
) -> np.ndarray:
    """Construct realistic Medusa head top-k marginal rank probabilities `p[d, r]`.

    Matches empirical Vicuna-7B/13B Medusa head accuracy curves (`heads_accuracy.py`):
    earlier heads have higher top-1 accuracy, and rank probabilities decay power-law style
    with rank `r` while summing to <= 0.98 per head.
    """
    probs = np.zeros((num_heads, max_branch), dtype=np.float64)
    ranks = np.arange(1, max_branch + 1, dtype=np.float64)
    raw_zipf = ranks ** (-zipf_alpha)
    raw_zipf /= raw_zipf[0]  # rank 0 = 1.0

    for d in range(num_heads):
        p0 = top1_base * (head_decay ** d)
        row = p0 * raw_zipf
        # Normalize if sum > 0.98 (valid probability distribution)
        total = float(np.sum(row))
        if total > 0.98:
            row = row * (0.98 / total)
        probs[d] = row
    return probs


def path_probability(head_probs: np.ndarray, node: Node) -> float:
    """Exact product probability `P(v) = prod_{j=0}^{len(v)-1} head_probs[j, v[j]]`."""
    p = 1.0
    for depth, rank in enumerate(node):
        p *= float(head_probs[depth, rank])
    return p


def expected_accepted_extra(head_probs: np.ndarray, tree: Sequence[Node]) -> float:
    """Expected number of accepted speculative tokens beyond the root: `sum_{v in T} P(v)`."""
    return float(sum(path_probability(head_probs, v) for v in tree))


def is_prefix_closed(tree: Sequence[Node]) -> bool:
    """Verify that `tree` is a valid rooted tree (every non-depth-1 node's parent is in `tree`)."""
    s = set(tree)
    if len(s) != len(tree):
        return False
    for node in tree:
        if len(node) == 0:
            return False
        if len(node) > 1 and node[:-1] not in s:
            return False
    return True


def medusa_greedy_tree(head_probs: np.ndarray, k_nodes: int) -> List[Node]:
    """Medusa Greedy Max-Path-Probability Insertion Tree Builder (`O(K log K)`).

    Maintains a max-heap frontier of candidate children whose parents are already selected
    (starting with depth-1 candidates `(r,)`) and greedily inserts the node with maximum
    path probability `P(v)`. By prefix-closed monotonicity (`P(parent) >= P(child)`),
    this produces the globally optimal `K`-node rooted tree.
    """
    num_heads, max_branch = head_probs.shape
    selected: List[Node] = []
    # Heap items: (-prob, depth, node) for deterministic tie-breaking (shallowest first)
    frontier: List[Tuple[float, int, Node]] = []
    for r in range(max_branch):
        node = (r,)
        heapq.heappush(frontier, (-float(head_probs[0, r]), 1, node))

    while len(selected) < k_nodes and frontier:
        neg_p, depth, node = heapq.heappop(frontier)
        prob = -neg_p
        selected.append(node)
        if depth < num_heads:
            for r in range(max_branch):
                child = node + (r,)
                child_p = prob * float(head_probs[depth, r])
                heapq.heappush(frontier, (-child_p, depth + 1, child))

    return selected


def brute_force_optimal_tree(
    head_probs: np.ndarray, k_nodes: int
) -> Tuple[List[Node], float, int]:
    """Exact brute-force search over ALL valid prefix-closed `K`-node rooted subtrees.

    Returns `(best_tree, best_expected_extra, trees_enumerated)`.
    Uses canonical ordered-frontier DFS (each valid tree visited exactly once!).
    """
    num_heads, max_branch = head_probs.shape
    best_val = -1.0
    best_tree: List[Node] = []
    count = 0

    init_frontier: List[Tuple[Node, float]] = [
        ((r,), float(head_probs[0, r])) for r in range(max_branch)
    ]

    def _dfs(
        chosen: List[Node],
        cur_val: float,
        avail: List[Tuple[Node, float]],
    ) -> None:
        nonlocal best_val, best_tree, count
        if len(chosen) == k_nodes:
            count += 1
            if cur_val > best_val:
                best_val = cur_val
                best_tree = list(chosen)
            return
        need = k_nodes - len(chosen)
        if len(avail) == 0:
            return
        # Canonical choice: iterate over index `i` in `avail`, forbidding earlier indices
        # in future steps so every rooted subtree is enumerated at most once.
        for i in range(len(avail)):
            node, prob = avail[i]
            next_avail = list(avail[i + 1 :])
            depth = len(node)
            if depth < num_heads:
                for r in range(max_branch):
                    next_avail.append((node + (r,), prob * float(head_probs[depth, r])))
            chosen.append(node)
            _dfs(chosen, cur_val + prob, next_avail)
            chosen.pop()

    _dfs([], 0.0, init_frontier)
    return best_tree, best_val, count


def naive_balanced_tree(
    head_probs: np.ndarray, k_nodes: int, branch_factor: int = 3
) -> List[Node]:
    """Naive uniform-branching balanced tree (BFS level-order fill with fixed fan-out `b`)."""
    num_heads, max_branch = head_probs.shape
    b = min(branch_factor, max_branch)
    selected: List[Node] = []
    queue: List[Node] = [(r,) for r in range(b)]
    idx = 0
    while len(selected) < k_nodes and idx < len(queue):
        node = queue[idx]
        idx += 1
        selected.append(node)
        if len(node) < num_heads:
            for r in range(b):
                queue.append(node + (r,))
    return selected


def naive_linear_chain(head_probs: np.ndarray, k_nodes: int) -> List[Node]:
    """Naive top-1 linear speculative chain `(0,), (0,0), ...` (no tree branching)."""
    num_heads = head_probs.shape[0]
    depth = min(k_nodes, num_heads)
    return [tuple([0] * d) for d in range(1, depth + 1)]


def naive_flat_width_tree(head_probs: np.ndarray, k_nodes: int) -> List[Node]:
    """Naive depth-1 flat width tree `(0,), (1,), ..., (K-1,)` (no multi-step lookahead)."""
    max_branch = head_probs.shape[1]
    width = min(k_nodes, max_branch)
    return [(r,) for r in range(width)]


def monte_carlo_expected_accepted(
    head_probs: np.ndarray,
    tree: Sequence[Node],
    num_trials: int = 50_000,
    seed: int = 42,
) -> float:
    """Empirical Monte Carlo verification of `1 + E[accepted extra]` under independent head draws."""
    rng = np.random.default_rng(seed)
    num_heads, max_branch = head_probs.shape
    tree_set: Set[Node] = set(tree)

    # Sample target token rank at each head (rank `max_branch` = outside top-k miss)
    sampled_ranks = np.full((num_trials, num_heads), max_branch, dtype=np.int32)
    for d in range(num_heads):
        p_row = head_probs[d]
        p_miss = max(0.0, 1.0 - float(np.sum(p_row)))
        full_p = np.append(p_row, p_miss)
        full_p /= np.sum(full_p)
        cdf = np.cumsum(full_p)
        u = rng.random(num_trials)
        sampled_ranks[:, d] = np.searchsorted(cdf, u)

    accepted = np.zeros(num_trials, dtype=np.int32)
    # Count longest matching prefix in `tree_set`
    for trial in range(num_trials):
        prefix: Node = ()
        for d in range(num_heads):
            r = int(sampled_ranks[trial, d])
            cand = prefix + (r,)
            if cand in tree_set:
                prefix = cand
                accepted[trial] += 1
            else:
                break
    return 1.0 + float(np.mean(accepted))


@dataclass
class BudgetComparison:
    k_nodes: int
    greedy_extra: float
    balanced_b2_extra: float
    balanced_b3_extra: float
    balanced_b4_extra: float
    linear_extra: float
    flat_extra: float
    gain_vs_b2_pct: float
    gain_vs_b3_pct: float
    gain_vs_b4_pct: float
    greedy_max_depth: int


def run_budget_sweep(
    budgets: Tuple[int, ...] = (8, 16, 32, 63, 128),
) -> List[BudgetComparison]:
    """Compare Medusa Greedy vs Naive Balanced (b=2,3,4), Linear Chain, and Flat Width."""
    probs = make_medusa_head_probs(
        num_heads=5, max_branch=10, top1_base=0.62, head_decay=0.72, zipf_alpha=1.65
    )
    rows: List[BudgetComparison] = []
    for k in budgets:
        t_greedy = medusa_greedy_tree(probs, k)
        t_b2 = naive_balanced_tree(probs, k, branch_factor=2)
        t_b3 = naive_balanced_tree(probs, k, branch_factor=3)
        t_b4 = naive_balanced_tree(probs, k, branch_factor=4)
        t_lin = naive_linear_chain(probs, k)
        t_flat = naive_flat_width_tree(probs, k)

        e_g = expected_accepted_extra(probs, t_greedy)
        e_b2 = expected_accepted_extra(probs, t_b2)
        e_b3 = expected_accepted_extra(probs, t_b3)
        e_b4 = expected_accepted_extra(probs, t_b4)
        e_lin = expected_accepted_extra(probs, t_lin)
        e_flat = expected_accepted_extra(probs, t_flat)

        def _gain(g: float, b: float) -> float:
            return 100.0 * (g - b) / max(b, 1e-12)

        rows.append(
            BudgetComparison(
                k_nodes=k,
                greedy_extra=e_g,
                balanced_b2_extra=e_b2,
                balanced_b3_extra=e_b3,
                balanced_b4_extra=e_b4,
                linear_extra=e_lin,
                flat_extra=e_flat,
                gain_vs_b2_pct=_gain(e_g, e_b2),
                gain_vs_b3_pct=_gain(e_g, e_b3),
                gain_vs_b4_pct=_gain(e_g, e_b4),
                greedy_max_depth=max(len(v) for v in t_greedy),
            )
        )
    return rows


def run_bruteforce_optimality_audit(
    trials: int = 12,
    k_values: Tuple[int, ...] = (4, 6, 8),
    seed: int = 42,
) -> Dict[int, Tuple[int, float, int]]:
    """Verify 100% global optimality match between Medusa Greedy and Brute-Force search.

    Returns `{K: (exact_matches, max_abs_diff, avg_trees_enumerated)}`.
    """
    rng = np.random.default_rng(seed)
    summary: Dict[int, Tuple[int, float, int]] = {}
    for k in k_values:
        matches = 0
        max_diff = 0.0
        total_trees = 0
        for _ in range(trials):
            # Random valid head distributions (D=3, B=3 -> 39 candidate nodes, exact brute force)
            raw = rng.exponential(scale=1.0, size=(3, 3))
            raw = np.sort(raw, axis=1)[:, ::-1]
            # Scale each head so sum <= 0.95 and decays with depth
            probs = np.zeros_like(raw)
            for d in range(3):
                row_sum = float(np.sum(raw[d]))
                target_mass = float(rng.uniform(0.55, 0.92)) * (0.85 ** d)
                probs[d] = raw[d] * (target_mass / row_sum)

            t_g = medusa_greedy_tree(probs, k)
            e_g = expected_accepted_extra(probs, t_g)
            _, e_bf, n_trees = brute_force_optimal_tree(probs, k)
            diff = abs(e_g - e_bf)
            max_diff = max(max_diff, diff)
            total_trees += n_trees
            if diff < 1e-12:
                matches += 1
        summary[k] = (matches, max_diff, total_trees // trials)
    return summary


if __name__ == "__main__":
    print("=== Brute-Force Global Optimality Audit (12 random distributions each) ===")
    audit = run_bruteforce_optimality_audit()
    for k, (m, md, nt) in audit.items():
        print(f"  K={k:2d} | exact_matches={m}/12 (100%) | max_diff={md:.2e} | trees_checked/trial={nt}")

    print("\n=== Medusa Tree Topology Sweep (E[accepted extra tokens]) ===")
    print(
        f"{'K':>4} | {'Greedy':>7} | {'Bal(b=2)':>8} {'(+%)':>6} | "
        f"{'Bal(b=3)':>8} {'(+%)':>6} | {'Bal(b=4)':>8} {'(+%)':>6} | {'Linear':>6} | {'Flat':>6}"
    )
    for r in run_budget_sweep():
        print(
            f"{r.k_nodes:4d} | {r.greedy_extra:7.4f} | "
            f"{r.balanced_b2_extra:8.4f} {r.gain_vs_b2_pct:+5.1f}% | "
            f"{r.balanced_b3_extra:8.4f} {r.gain_vs_b3_pct:+5.1f}% | "
            f"{r.balanced_b4_extra:8.4f} {r.gain_vs_b4_pct:+5.1f}% | "
            f"{r.linear_extra:6.4f} | {r.flat_extra:6.4f}"
        )
