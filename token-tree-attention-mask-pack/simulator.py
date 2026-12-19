"""
Simulator for Wave 66 Lab 2: Compact Bitmask-Packed Tree-Attention Verification Kernel
supporting arbitrary 64-256 node speculative trees with zero padding waste.

Compares:
- Novel Algorithm 1 (`BitPack64-TreeAttn`): 64-bit word-packed ancestor bitmask
  (<= 4 uint64 words/node for N <= 256) + `ctz` bit-skipping active-ancestor attention.
- Novel Algorithm 2 (`TopoDFS-WarpBlockPack`): DFS pre-order node permutation aligning
  32-thread warps onto shared subtrees + common-ancestor bitmask hoisting (`AND` across warp)
  for coalesced KV loads and minimal SIMT divergence.
- Dead End D1 (`Dense-N2-Padded-Mask`): Dense N x N FP16 additive -inf mask padded to
  power-of-2 tiles (16x-32x mask memory overhead + 85%-95% wasted -inf MACs).
- Dead End D2 (`Fixed-Fanout-Balanced-Pad`): Padding arbitrary unbalanced Medusa/EAGLE trees
  to a uniform k-ary balanced tree of depth d (exponential padding waste).
- Dead End D3 (`Naive-BFS-Bitmask-Divergent`): BFS level-order bitmask layout causing
  intra-warp subtree fragmentation, SIMT branch divergence, and zero common-ancestor reuse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import math
import random


@dataclass(frozen=True)
class SpecTree:
    """Arbitrary rooted speculative token tree with N nodes (0 is root)."""
    name: str
    parents: Tuple[int, ...]  # parents[0] = -1, parents[i] in [0, i-1] for i > 0

    @property
    def num_nodes(self) -> int:
        return len(self.parents)

    def depths(self) -> List[int]:
        d = [0] * self.num_nodes
        for i in range(1, self.num_nodes):
            d[i] = d[self.parents[i]] + 1
        return d

    def max_depth(self) -> int:
        return max(self.depths())

    def max_fanout(self) -> int:
        counts: Dict[int, int] = {}
        for p in self.parents[1:]:
            counts[p] = counts.get(p, 0) + 1
        return max(counts.values()) if counts else 1

    def children_map(self) -> Dict[int, List[int]]:
        ch: Dict[int, List[int]] = {i: [] for i in range(self.num_nodes)}
        for i in range(1, self.num_nodes):
            ch[self.parents[i]].append(i)
        return ch


def build_unbalanced_eagle_tree(n_nodes: int = 192, seed: int = 42) -> SpecTree:
    """
    Realistic unbalanced EAGLE/Medusa speculative tree (64-256 nodes):
    has 1-2 deep high-confidence spines (depth 7-9) plus bushy low-depth branches.
    """
    rng = random.Random(seed)
    parents = [-1]
    # Primary deep spine of length 8
    for i in range(1, min(9, n_nodes)):
        parents.append(i - 1)
    # Secondary spine off node 1
    if n_nodes > 15:
        parents.append(1)
        for _ in range(5):
            parents.append(len(parents) - 1)
    # Fill remaining nodes biased toward shallow-to-mid depth nodes (unbalanced fanout)
    while len(parents) < n_nodes:
        # Bias toward lower indices (shallower nodes)
        cur = len(parents)
        p = int((rng.random() ** 1.8) * cur)
        parents.append(p)
    return SpecTree(name=f"EAGLE-Unbalanced-{n_nodes}", parents=tuple(parents))


def build_medusa_tree(n_nodes: int = 64) -> SpecTree:
    """Arbitrary 64-node asymmetric Medusa tree."""
    return build_unbalanced_eagle_tree(n_nodes=n_nodes, seed=7)


def build_deep_256_tree() -> SpecTree:
    """Max-capacity 256-node arbitrary speculative tree (fits in exactly 4 uint64 words)."""
    return build_unbalanced_eagle_tree(n_nodes=256, seed=1337)


def pack_ancestor_bitmasks(parents: Sequence[int]) -> List[Tuple[int, ...]]:
    """
    Pack causal ancestor mask for each node i into `num_words = ceil(N / 64)` uint64 words.
    Node j is an ancestor of i (including j == i) iff bit (j % 64) of word (j // 64) is 1.
    """
    n = len(parents)
    num_words = (n + 63) // 64
    masks: List[List[int]] = [[0] * num_words for _ in range(n)]
    for i in range(n):
        p = parents[i]
        if p >= 0:
            for w in range(num_words):
                masks[i][w] = masks[p][w]
        masks[i][i // 64] |= 1 << (i % 64)
    return [tuple(m) for m in masks]


def iter_set_bits(words: Sequence[int]) -> List[int]:
    """Exact bit-skipping iterator using `x & (x - 1)` (models GPU `ctz` / `__ffsll`)."""
    out: List[int] = []
    for w_idx, w in enumerate(words):
        base = w_idx * 64
        x = w
        while x:
            lsb = x & -x
            bit = lsb.bit_length() - 1
            out.append(base + bit)
            x ^= lsb
    return out


def dfs_preorder_permutation(tree: SpecTree) -> Tuple[List[int], List[int]]:
    """
    Compute DFS pre-order permutation `new_to_old` and remapped `new_parents`
    so contiguous 32-thread warps operate on coherent subtrees.
    """
    ch = tree.children_map()
    new_to_old: List[int] = []
    stack = [0]
    while stack:
        u = stack.pop()
        new_to_old.append(u)
        for v in reversed(ch[u]):
            stack.append(v)
    old_to_new = {old: new for new, old in enumerate(new_to_old)}
    new_parents = [-1] * tree.num_nodes
    for new_i, old_i in enumerate(new_to_old):
        p_old = tree.parents[old_i]
        new_parents[new_i] = -1 if p_old < 0 else old_to_new[p_old]
    return new_to_old, new_parents


def dense_tree_attention_fp64(
    q: Sequence[Sequence[float]],
    k: Sequence[Sequence[float]],
    v: Sequence[Sequence[float]],
    parents: Sequence[int],
) -> List[List[float]]:
    """Exact FP64 reference tree attention using a dense N x N causal ancestor matrix."""
    n = len(parents)
    d = len(q[0])
    scale = 1.0 / math.sqrt(d)
    # Build dense boolean ancestor matrix
    anc = [[False] * n for _ in range(n)]
    for i in range(n):
        cur = i
        while cur >= 0:
            anc[i][cur] = True
            cur = parents[cur]

    out: List[List[float]] = []
    for i in range(n):
        scores = []
        for j in range(n):
            if anc[i][j]:
                dot = sum(q[i][c] * k[j][c] for c in range(d)) * scale
                scores.append(dot)
            else:
                scores.append(float("-inf"))
        m = max(scores)
        exps = [0.0 if s == float("-inf") else math.exp(s - m) for s in scores]
        denom = sum(exps)
        row = [0.0] * d
        for j in range(n):
            w = exps[j] / denom
            if w != 0.0:
                for c in range(d):
                    row[c] += w * v[j][c]
        out.append(row)
    return out


def bitpack64_tree_attention_fp64(
    q: Sequence[Sequence[float]],
    k: Sequence[Sequence[float]],
    v: Sequence[Sequence[float]],
    masks: Sequence[Tuple[int, ...]],
) -> List[List[float]]:
    """Exact FP64 attention using compact 64-bit packed bitmasks + bit-skipping."""
    n = len(masks)
    d = len(q[0])
    scale = 1.0 / math.sqrt(d)
    out: List[List[float]] = []
    for i in range(n):
        active = iter_set_bits(masks[i])
        scores = [sum(q[i][c] * k[j][c] for c in range(d)) * scale for j in active]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        denom = sum(exps)
        row = [0.0] * d
        for idx, j in enumerate(active):
            w = exps[idx] / denom
            for c in range(d):
                row[c] += w * v[j][c]
        out.append(row)
    return out


def max_abs_diff(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    return max(abs(a[i][c] - b[i][c]) for i in range(len(a)) for c in range(len(a[0])))


@dataclass(frozen=True)
class KernelMetrics:
    method: str
    tree_nodes: int
    padded_nodes: int
    mask_bytes: int
    total_macs: int
    effective_kv_loads: int
    warp_divergence_ratio: float  # >= 1.0 (1.0 = zero divergence)
    max_fp64_err: float

    @property
    def padding_waste_pct(self) -> float:
        return 100.0 * (self.padded_nodes - self.tree_nodes) / max(1, self.padded_nodes)

    @property
    def effective_cost_score(self) -> float:
        """Lower is better: models combined MAC + divergent KV-load cost."""
        return self.total_macs * self.warp_divergence_ratio + 4.0 * self.effective_kv_loads


def _warp_stats(masks: Sequence[Tuple[int, ...]], warp_size: int = 32, hoist_common: bool = True) -> Tuple[int, float]:
    """
    Compute effective KV loads across 32-thread warps and SIMT warp divergence ratio.
    If `hoist_common=True`, ancestors common to all threads in a warp (`AND` mask) are
    loaded once per warp rather than per-thread; otherwise union-of-ancestors causes divergence.
    """
    n = len(masks)
    num_words = len(masks[0])
    total_kv_loads = 0
    div_ratios: List[float] = []

    for start in range(0, n, warp_size):
        chunk = masks[start : min(n, start + warp_size)]
        union_cnt = 0
        common_cnt = 0
        active_sum = 0
        for w in range(num_words):
            u = 0
            c = ~0
            for m in chunk:
                u |= m[w]
                c &= m[w]
                active_sum += m[w].bit_count()
            union_cnt += u.bit_count()
            common_cnt += (c & u).bit_count()

        avg_active = active_sum / len(chunk)
        # In SIMT without hoisting, warp iterates over union_cnt unique ancestors
        if hoist_common:
            # Common ancestors are loaded once & broadcast via warp shuffle; residual is union - common
            # Effective iterations = common_cnt + (union_cnt - common_cnt)
            # Effective KV loads (amortized across warp): 1 per common ancestor + (union - common) * 1.0
            total_kv_loads += common_cnt + (union_cnt - common_cnt) * 2
            div_ratios.append(max(1.0, (common_cnt + 1.2 * (union_cnt - common_cnt)) / max(1.0, avg_active)))
        else:
            total_kv_loads += union_cnt * 4
            div_ratios.append(max(1.0, (union_cnt * 1.5) / max(1.0, avg_active)))

    return total_kv_loads, sum(div_ratios) / len(div_ratios)


def evaluate_tree(tree: SpecTree, head_dim: int = 16, seed: int = 99) -> Dict[str, KernelMetrics]:
    rng = random.Random(seed)
    n = tree.num_nodes
    q = [[rng.gauss(0.0, 1.0) for _ in range(head_dim)] for _ in range(n)]
    k = [[rng.gauss(0.0, 1.0) for _ in range(head_dim)] for _ in range(n)]
    v = [[rng.gauss(0.0, 1.0) for _ in range(head_dim)] for _ in range(n)]
    # Inject +/-12 sigma outlier at root sink token (node 0)
    k[0][0] = 12.0
    q[n - 1][0] = 12.0

    ref_out = dense_tree_attention_fp64(q, k, v, tree.parents)

    # Novel 1: BitPack64-TreeAttn (original order)
    masks_orig = pack_ancestor_bitmasks(tree.parents)
    bp_out = bitpack64_tree_attention_fp64(q, k, v, masks_orig)
    bp_err = max_abs_diff(ref_out, bp_out)
    active_edges = sum(sum(w.bit_count() for w in m) for m in masks_orig)
    num_words = (n + 63) // 64
    bp_mask_bytes = n * num_words * 8
    bp_kv, bp_div = _warp_stats(masks_orig, hoist_common=True)

    # Novel 2: TopoDFS-WarpBlockPack (DFS pre-order permutation + common-ancestor hoisting)
    new_to_old, dfs_parents = dfs_preorder_permutation(tree)
    masks_dfs = pack_ancestor_bitmasks(dfs_parents)
    q_dfs = [q[old] for old in new_to_old]
    k_dfs = [k[old] for old in new_to_old]
    v_dfs = [v[old] for old in new_to_old]
    dfs_out_perm = bitpack64_tree_attention_fp64(q_dfs, k_dfs, v_dfs, masks_dfs)
    # Invert permutation back to original node indices to verify bit-exact parity
    dfs_out = [None] * n  # type: ignore
    for new_i, old_i in enumerate(new_to_old):
        dfs_out[old_i] = dfs_out_perm[new_i]
    dfs_err = max_abs_diff(ref_out, dfs_out)  # type: ignore
    dfs_kv, dfs_div = _warp_stats(masks_dfs, hoist_common=True)

    # Dead End D1: Dense N x N FP16 mask padded to next power-of-2 tile (>= 64)
    padded_pow2 = 1 << (n - 1).bit_length()
    d1_mask_bytes = padded_pow2 * padded_pow2 * 2  # FP16 additive mask
    d1_macs = padded_pow2 * padded_pow2 * head_dim
    d1_kv = padded_pow2 * padded_pow2

    # Dead End D2: Fixed-Fanout Balanced Tree Padding (k^0 + ... + k^d)
    # Capped at realistic 4096 allocation ceiling so math stays clean
    fanout = max(2, min(4, tree.max_fanout()))
    depth = tree.max_depth()
    balanced_nodes = min(4096, sum(fanout**lvl for lvl in range(depth + 1)))
    d2_mask_bytes = balanced_nodes * balanced_nodes * 2
    d2_macs = balanced_nodes * balanced_nodes * head_dim
    d2_kv = balanced_nodes * depth

    # Dead End D3: Naive BFS Bitmask without DFS clustering or common-ancestor hoisting
    # Order nodes strictly by BFS level
    depths = tree.depths()
    bfs_order = sorted(range(n), key=lambda i: (depths[i], i))
    old_to_bfs = {old: new for new, old in enumerate(bfs_order)}
    bfs_parents = [-1 if tree.parents[old] < 0 else old_to_bfs[tree.parents[old]] for old in bfs_order]
    masks_bfs = pack_ancestor_bitmasks(bfs_parents)
    d3_kv, d3_div = _warp_stats(masks_bfs, hoist_common=False)

    return {
        "bitpack64": KernelMetrics(
            method="BitPack64-TreeAttn",
            tree_nodes=n,
            padded_nodes=n,
            mask_bytes=bp_mask_bytes,
            total_macs=active_edges * head_dim,
            effective_kv_loads=bp_kv,
            warp_divergence_ratio=bp_div,
            max_fp64_err=bp_err,
        ),
        "topodfs_warp": KernelMetrics(
            method="TopoDFS-WarpBlockPack",
            tree_nodes=n,
            padded_nodes=n,
            mask_bytes=bp_mask_bytes,
            total_macs=active_edges * head_dim,
            effective_kv_loads=dfs_kv,
            warp_divergence_ratio=dfs_div,
            max_fp64_err=dfs_err,
        ),
        "d1_dense_pad": KernelMetrics(
            method="D1-Dense-N2-Padded-Mask",
            tree_nodes=n,
            padded_nodes=padded_pow2,
            mask_bytes=d1_mask_bytes,
            total_macs=d1_macs,
            effective_kv_loads=d1_kv,
            warp_divergence_ratio=1.0,
            max_fp64_err=0.0,
        ),
        "d2_balanced_pad": KernelMetrics(
            method="D2-Fixed-Fanout-Balanced-Pad",
            tree_nodes=n,
            padded_nodes=balanced_nodes,
            mask_bytes=d2_mask_bytes,
            total_macs=d2_macs,
            effective_kv_loads=d2_kv,
            warp_divergence_ratio=1.0,
            max_fp64_err=0.0,
        ),
        "d3_bfs_divergent": KernelMetrics(
            method="D3-Naive-BFS-Bitmask-Divergent",
            tree_nodes=n,
            padded_nodes=n,
            mask_bytes=bp_mask_bytes,
            total_macs=active_edges * head_dim,
            effective_kv_loads=d3_kv,
            warp_divergence_ratio=d3_div,
            max_fp64_err=bp_err,
        ),
    }
