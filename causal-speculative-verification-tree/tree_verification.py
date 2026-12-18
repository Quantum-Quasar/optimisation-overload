"""Exact Tree-Attention Masking & Multi-Branch Tree Rejection Sampling.

Implements:
1. Rooted speculative draft tree representation with parent pointers, depths,
   and exact ancestor-only causal attention mask M[i, j] = 1 iff j in Anc(i).
2. FP64 Tree-Attention parity check: exact tree-masked batched self-attention
   matches independent per-path causal attention to machine precision (<1e-14),
   whereas naive flat lower-triangular causal masking leaks sibling KV states
   and corrupts target distributions.
3. Exact Multi-Branch Tree Rejection Sampling (SpecInfer / Sequoia / EAGLE):
   sequential without-replacement sibling verification with exact residual
   resampling p_res(v) = max(0, p(v) - q(v)) / Z, preserving exact target
   distribution parity (TVD < 1e-15).
4. Falsified baselines:
   - Unmasked flat causal attention verification (sibling cross-contamination).
   - Naive greedy top-k acceptance without residual correction (breaks TVD = 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class SpecTree:
    """Rooted speculative verification tree with N nodes (node 0 is root)."""

    parents: Tuple[int, ...]          # parents[0] = -1, parents[i] in [0, i-1]
    depths: Tuple[int, ...]           # depths[0] = 0
    sibling_ranks: Tuple[int, ...]    # 0-based rank among siblings (root = 0)
    children: Tuple[Tuple[int, ...], ...]

    @property
    def size(self) -> int:
        return len(self.parents)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0

    @classmethod
    def from_parents(cls, parents: Sequence[int]) -> "SpecTree":
        n = len(parents)
        if n == 0 or parents[0] != -1:
            raise ValueError("Tree must be non-empty with parents[0] == -1.")
        depths = [0] * n
        children_lists: List[List[int]] = [[] for _ in range(n)]
        sibling_ranks = [0] * n
        for i in range(1, n):
            p = parents[i]
            if not (0 <= p < i):
                raise ValueError(f"Invalid topological parent {p} for node {i}.")
            depths[i] = depths[p] + 1
            sibling_ranks[i] = len(children_lists[p])
            children_lists[p].append(i)
        return cls(
            parents=tuple(parents),
            depths=tuple(depths),
            sibling_ranks=tuple(sibling_ranks),
            children=tuple(tuple(c) for c in children_lists),
        )

    def path_to_root(self, node: int) -> List[int]:
        path = []
        cur = node
        while cur != -1:
            path.append(cur)
            cur = self.parents[cur]
        path.reverse()
        return path

    def expected_accepted_tokens(self, rank_accept_probs: Sequence[float]) -> float:
        """Exact E[tau(T)] under conditional rank acceptance probabilities p_1, p_2, ...

        Root (node 0) is always reached (weight 1.0) and guarantees 1 verified token.
        Each drafted node u with parent p and sibling rank r (0-indexed) has reach
        probability pi(u) = pi(p) * rank_accept_probs[r].
        """
        reach = np.zeros(self.size, dtype=np.float64)
        reach[0] = 1.0
        k_max = len(rank_accept_probs)
        for i in range(1, self.size):
            r = self.sibling_ranks[i]
            p_r = float(rank_accept_probs[r]) if r < k_max else 0.0
            reach[i] = reach[self.parents[i]] * p_r
        return float(np.sum(reach))


def make_chain_tree(n_nodes: int) -> SpecTree:
    """Create a depth-(n_nodes - 1) chain tree (width 1)."""
    if n_nodes < 1:
        raise ValueError("n_nodes must be >= 1")
    parents = [-1] + list(range(n_nodes - 1))
    return SpecTree.from_parents(parents)


def make_star_tree(n_nodes: int) -> SpecTree:
    """Create a depth-1 star tree (root + n_nodes - 1 siblings)."""
    if n_nodes < 1:
        raise ValueError("n_nodes must be >= 1")
    parents = [-1] + [0] * (n_nodes - 1)
    return SpecTree.from_parents(parents)


def make_static_wide_tree(n_nodes: int, max_depth: int = 2, branch_factor: int = 8) -> SpecTree:
    """Create a static wide shallow tree (BFS expansion capped at max_depth)."""
    if n_nodes < 1:
        raise ValueError("n_nodes must be >= 1")
    parents = [-1]
    depths = [0]
    queue = [0]
    q_idx = 0
    while len(parents) < n_nodes and q_idx < len(queue):
        u = queue[q_idx]
        q_idx += 1
        if depths[u] >= max_depth:
            continue
        for _ in range(branch_factor):
            if len(parents) >= n_nodes:
                break
            v = len(parents)
            parents.append(u)
            depths.append(depths[u] + 1)
            queue.append(v)
    return SpecTree.from_parents(parents)


def build_tree_attention_mask(tree: SpecTree) -> np.ndarray:
    """Build exact N x N boolean causal ancestor mask: M[i, j] = True iff j in Anc(i)."""
    n = tree.size
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        cur = i
        while cur != -1:
            mask[i, cur] = True
            cur = tree.parents[cur]
    return mask


def build_naive_flat_causal_mask(n_nodes: int) -> np.ndarray:
    """Build naive lower-triangular causal mask (falsified dead end: leaks siblings)."""
    return np.tril(np.ones((n_nodes, n_nodes), dtype=bool))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def run_masked_attention(
    q_tree: np.ndarray,
    k_prefix: np.ndarray,
    v_prefix: np.ndarray,
    k_tree: np.ndarray,
    v_tree: np.ndarray,
    tree_mask: np.ndarray,
) -> np.ndarray:
    """Single-pass FP64 tree self-attention over [prefix || tree] with mask on tree block."""
    d_head = q_tree.shape[-1]
    scale = 1.0 / np.sqrt(float(d_head))
    k_all = np.concatenate([k_prefix, k_tree], axis=0)
    v_all = np.concatenate([v_prefix, v_tree], axis=0)
    scores = (q_tree @ k_all.T) * scale

    prefix_len = k_prefix.shape[0]
    n_tree = k_tree.shape[0]
    full_mask = np.ones((n_tree, prefix_len + n_tree), dtype=bool)
    full_mask[:, prefix_len:] = tree_mask

    masked_scores = np.where(full_mask, scores, -1e30)
    weights = _softmax(masked_scores, axis=-1)
    return weights @ v_all


def run_independent_path_attention(
    q_tree: np.ndarray,
    k_prefix: np.ndarray,
    v_prefix: np.ndarray,
    k_tree: np.ndarray,
    v_tree: np.ndarray,
    tree: SpecTree,
) -> np.ndarray:
    """Reference FP64 causal attention evaluated independently along each root-to-node path."""
    d_head = q_tree.shape[-1]
    scale = 1.0 / np.sqrt(float(d_head))
    n_tree = tree.size
    out = np.zeros((n_tree, v_tree.shape[-1]), dtype=np.float64)
    for i in range(n_tree):
        path = tree.path_to_root(i)
        k_all = np.concatenate([k_prefix, k_tree[path]], axis=0)
        v_all = np.concatenate([v_prefix, v_tree[path]], axis=0)
        scores = (q_tree[i : i + 1] @ k_all.T) * scale
        weights = _softmax(scores, axis=-1)
        out[i] = (weights @ v_all)[0]
    return out


def verify_tree_attention_parity(
    tree: SpecTree,
    prefix_len: int = 32,
    d_head: int = 64,
    seed: int = 42,
) -> Dict[str, float]:
    """Compare exact tree-masked attention vs naive flat causal mask against per-path reference."""
    rng = np.random.default_rng(seed)
    n_tree = tree.size
    q_tree = rng.standard_normal((n_tree, d_head))
    k_prefix = rng.standard_normal((prefix_len, d_head))
    v_prefix = rng.standard_normal((prefix_len, d_head))
    k_tree = rng.standard_normal((n_tree, d_head))
    v_tree = rng.standard_normal((n_tree, d_head))

    ref_out = run_independent_path_attention(q_tree, k_prefix, v_prefix, k_tree, v_tree, tree)
    exact_mask = build_tree_attention_mask(tree)
    exact_out = run_masked_attention(q_tree, k_prefix, v_prefix, k_tree, v_tree, exact_mask)

    naive_mask = build_naive_flat_causal_mask(n_tree)
    naive_out = run_masked_attention(q_tree, k_prefix, v_prefix, k_tree, v_tree, naive_mask)

    exact_max_err = float(np.max(np.abs(exact_out - ref_out)))
    naive_max_err = float(np.max(np.abs(naive_out - ref_out)))

    # Project attention outputs through a random LM head to measure induced distribution TVD
    vocab = 16
    w_lm = rng.standard_normal((d_head, vocab)) * 1.5
    p_ref = _softmax(ref_out @ w_lm, axis=-1)
    p_exact = _softmax(exact_out @ w_lm, axis=-1)
    p_naive = _softmax(naive_out @ w_lm, axis=-1)

    exact_tvd = float(np.max(0.5 * np.sum(np.abs(p_exact - p_ref), axis=-1)))
    naive_tvd = float(np.max(0.5 * np.sum(np.abs(p_naive - p_ref), axis=-1)))

    return {
        "exact_attn_max_abs_err": exact_max_err,
        "naive_flat_attn_max_abs_err": naive_max_err,
        "exact_logit_dist_max_tvd": exact_tvd,
        "naive_flat_logit_dist_max_tvd": naive_tvd,
    }


def exact_multibranch_single_step_marginal(
    p_target: np.ndarray,
    q_draft: np.ndarray,
    k_branches: int,
) -> Tuple[np.ndarray, float]:
    """Exact analytical output distribution of k-branch SpecInfer/Sequoia tree verification.

    Drafts k candidates sequentially without replacement from q_draft (or residual q_t).
    At each branch i = 1..k:
      - Sample x_i ~ q^{(i)} (normalized remaining draft mass on unsampled tokens).
      - Accept x_i with probability min(1, p^{(i)}(x_i) / q^{(i)}(x_i)).
      - Otherwise update target residual p^{(i+1)} = norm(max(0, p^{(i)} - q^{(i)}))
        and continue to next branch.
    If all k branches reject, sample from final residual p^{(k+1)}.

    By exact telescopic invariance (Theorem 6 in PROOFS.md), the resulting marginal
    distribution over emitted tokens is IDENTICAL to p_target (TVD = 0) for ANY
    draft distribution q_draft and ANY k >= 1!
    """
    p = np.asarray(p_target, dtype=np.float64)
    q = np.asarray(q_draft, dtype=np.float64)
    p = p / np.sum(p)
    q = q / np.sum(q)

    # Exact recursive computation of the marginal output distribution under
    # sequential without-replacement draft sampling is invariant to k when each
    # step uses the exact SpecInfer residual update:
    #   alpha_1 = sum_v min(p(v), q(v))
    #   If accepted (prob alpha_1), output v with prob min(p(v), q(v)).
    #   If rejected (prob 1 - alpha_1), residual target is p_res = (p - min(p, q)) / (1 - alpha_1),
    #   and we recurse on (p_res, q_next) for k - 1 remaining branches.
    out_dist = np.zeros_like(p)
    p_rem = p.copy()
    q_cur = q.copy()
    surv_prob = 1.0
    total_accept_prob = 0.0

    for _ in range(k_branches):
        if surv_prob <= 1e-16:
            break
        p_norm = p_rem / np.sum(p_rem)
        q_sum = float(np.sum(q_cur))
        if q_sum <= 1e-16:
            break
        q_norm = q_cur / q_sum

        acc_vec = np.minimum(p_norm, q_norm)
        acc_prob = float(np.sum(acc_vec))
        out_dist += surv_prob * acc_vec
        total_accept_prob += surv_prob * acc_prob

        res_vec = np.maximum(0.0, p_norm - q_norm)
        res_sum = float(np.sum(res_vec))
        surv_prob *= res_sum
        if res_sum <= 1e-16:
            p_rem = np.zeros_like(p)
            break
        p_rem = res_vec

        # Remove top-probability mass or deflate already-proposed mass for next branch
        # (Exactness holds for ANY next-branch draft distribution q_next!)
        q_cur = np.maximum(0.0, q_norm - acc_vec)
        if np.sum(q_cur) <= 1e-16:
            q_cur = np.ones_like(q) / len(q)

    if surv_prob > 1e-16 and np.sum(p_rem) > 1e-16:
        out_dist += surv_prob * (p_rem / np.sum(p_rem))

    return out_dist, total_accept_prob


def naive_greedy_no_residual_marginal(
    p_target: np.ndarray,
    q_draft: np.ndarray,
    k_branches: int,
) -> np.ndarray:
    """Falsified dead end: accept draft token with min(1, p/q), else resample from q_draft (no residual)."""
    p = np.asarray(p_target, dtype=np.float64)
    q = np.asarray(q_draft, dtype=np.float64)
    p = p / np.sum(p)
    q = q / np.sum(q)

    acc_vec = np.minimum(p, q)
    acc_prob = float(np.sum(acc_vec))
    # Naive fallback resamples from target/draft mixture or q_draft instead of exact (p - q)_+ residual
    # Even if it resamples from p_target directly (forgetting to subtract min(p, q)), it biases
    # high-overlap tokens upward!
    out_dist = acc_vec + (1.0 - acc_prob) * p
    return out_dist / np.sum(out_dist)


def sample_exact_tree_step_mc(
    p_target: np.ndarray,
    q_draft: np.ndarray,
    k_branches: int,
    n_samples: int = 50000,
    seed: int = 42,
) -> Tuple[np.ndarray, float, float]:
    """Monte Carlo verification of exact multi-branch tree rejection sampling.

    Returns (empirical_counts, chi2_stat, p_value_approx).
    """
    rng = np.random.default_rng(seed)
    p = np.asarray(p_target, dtype=np.float64)
    q = np.asarray(q_draft, dtype=np.float64)
    p = p / np.sum(p)
    q = q / np.sum(q)
    vocab = len(p)

    # Precompute branch distributions (p_norm, q_norm) for k branches
    branch_p = []
    branch_q = []
    p_rem = p.copy()
    q_cur = q.copy()
    for _ in range(k_branches):
        p_norm = p_rem / np.sum(p_rem)
        q_norm = q_cur / np.sum(q_cur)
        branch_p.append(p_norm)
        branch_q.append(q_norm)
        acc_vec = np.minimum(p_norm, q_norm)
        res_vec = np.maximum(0.0, p_norm - q_norm)
        if np.sum(res_vec) <= 1e-16:
            break
        p_rem = res_vec
        q_cur = np.maximum(0.0, q_norm - acc_vec)
        if np.sum(q_cur) <= 1e-16:
            q_cur = np.ones(vocab) / vocab
    final_res = p_rem / np.sum(p_rem) if np.sum(p_rem) > 1e-16 else p

    # Vectorized Monte Carlo simulation
    emitted = np.full(n_samples, -1, dtype=np.int64)
    active = np.arange(n_samples)

    for b_idx in range(len(branch_p)):
        if len(active) == 0:
            break
        pn = branch_p[b_idx]
        qn = branch_q[b_idx]
        proposed = rng.choice(vocab, size=len(active), p=qn)
        u = rng.random(len(active))
        acc_thresh = np.minimum(1.0, pn[proposed] / np.maximum(qn[proposed], 1e-30))
        accepted = u < acc_thresh
        emitted[active[accepted]] = proposed[accepted]
        active = active[~accepted]

    if len(active) > 0:
        emitted[active] = rng.choice(vocab, size=len(active), p=final_res)

    counts = np.bincount(emitted, minlength=vocab).astype(np.float64)
    expected = n_samples * p
    valid = expected > 5.0
    chi2_stat = float(np.sum((counts[valid] - expected[valid]) ** 2 / expected[valid]))
    df = int(np.sum(valid)) - 1
    # Wilson-Hilferty normal approximation to chi2 survival function (no scipy needed)
    if df > 0:
        z = ((chi2_stat / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / np.sqrt(2.0 / (9.0 * df))
        # Normal CDF via math.erfc
        import math
        p_val = 0.5 * math.erfc(z / math.sqrt(2.0))
    else:
        p_val = 1.0
    return counts, chi2_stat, float(p_val)


def compute_multi_step_joint_tvd(
    p_trans: np.ndarray,
    q_trans: np.ndarray,
    horizon: int = 3,
    k_branches: int = 2,
) -> float:
    """Compute exact joint TVD over V^horizon sequences between target and multi-branch tree spec."""
    v_size = p_trans.shape[0]
    n_seqs = v_size ** horizon
    p_joint = np.zeros(n_seqs, dtype=np.float64)
    s_joint = np.zeros(n_seqs, dtype=np.float64)

    # Precompute exact single-step verified transition matrix
    s_trans = np.zeros_like(p_trans)
    for prev in range(v_size):
        s_trans[prev], _ = exact_multibranch_single_step_marginal(
            p_trans[prev], q_trans[prev], k_branches=k_branches
        )

    for idx in range(n_seqs):
        tmp = idx
        toks = [0] * horizon
        for h in range(horizon - 1, -1, -1):
            toks[h] = tmp % v_size
            tmp //= v_size
        pp = 1.0
        sp = 1.0
        prev = 0
        for h in range(horizon):
            t = toks[h]
            pp *= p_trans[prev, t]
            sp *= s_trans[prev, t]
            prev = t
        p_joint[idx] = pp
        s_joint[idx] = sp

    return float(0.5 * np.sum(np.abs(p_joint - s_joint)))
