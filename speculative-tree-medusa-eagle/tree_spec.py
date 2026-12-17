"""Core tree representation, tree-attention causal mask, and exact lossless verification.

Implements:
1. DraftTree: rooted candidate tree with topological ordering and path utilities.
2. Tree-Attention Causal Mask & Exact Attention Parity: proves flattened tree-masked
   self-attention produces bit-exact outputs identical to sequential path decoding.
3. Exact Lossless Tree Rejection Sampling (SpecInfer / Sequoia / EAGLE-style):
   - Stochastic Sequential Residual Verification (arbitrary draft distributions q^(j))
   - Deterministic Distinct-Candidate Verification (top-k tree candidates)
   Both provably preserve the exact target distribution (TVD = 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass
class DraftTree:
    """Rooted speculative draft tree.

    Node 0 is the verified root token (depth 0, parent -1).
    Nodes 1..N-1 are draft candidate tokens in topological order (parent[i] < i).
    """

    parents: List[int]
    tokens: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.parents or self.parents[0] != -1:
            raise ValueError("Root node 0 must have parent -1.")
        n = len(self.parents)
        for i in range(1, n):
            if not (0 <= self.parents[i] < i):
                raise ValueError(
                    f"Node {i} has invalid parent {self.parents[i]}; "
                    "tree must be topologically ordered with 0 <= parent[i] < i."
                )
        if not self.tokens:
            self.tokens = list(range(n))
        elif len(self.tokens) != n:
            raise ValueError("tokens length must match parents length.")

    @property
    def size(self) -> int:
        return len(self.parents)

    @property
    def num_draft_tokens(self) -> int:
        return len(self.parents) - 1

    def depths(self) -> List[int]:
        d = [0] * self.size
        for i in range(1, self.size):
            d[i] = d[self.parents[i]] + 1
        return d

    @property
    def max_depth(self) -> int:
        return max(self.depths())

    def children_map(self) -> List[List[int]]:
        ch: List[List[int]] = [[] for _ in range(self.size)]
        for i in range(1, self.size):
            ch[self.parents[i]].append(i)
        return ch

    def path_to_root(self, node: int) -> List[int]:
        path = []
        cur = node
        while cur != -1:
            path.append(cur)
            cur = self.parents[cur]
        path.reverse()
        return path

    def width_by_depth(self) -> List[int]:
        ds = self.depths()
        max_d = max(ds)
        counts = [0] * (max_d + 1)
        for d in ds:
            counts[d] += 1
        return counts


def build_tree_attention_mask(tree: DraftTree, prefix_len: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Build the exact causal tree-attention mask and position IDs.

    Returns:
        mask: bool array of shape (N, prefix_len + N), where mask[i, j] is True
              iff key j is visible to query node i (all prefix tokens + ancestors of i).
        position_ids: int64 array of shape (N,) giving absolute positions prefix_len + depth(i).
    """
    n = tree.size
    mask = np.zeros((n, prefix_len + n), dtype=bool)
    if prefix_len > 0:
        mask[:, :prefix_len] = True

    depths = tree.depths()
    for i in range(n):
        for anc in tree.path_to_root(i):
            mask[i, prefix_len + anc] = True

    position_ids = np.array([prefix_len + d for d in depths], dtype=np.int64)
    return mask, position_ids


def scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact FP64 scaled dot-product attention for parity verification.

    Args:
        q: (N_q, d_k)
        k: (N_kv, d_k)
        v: (N_kv, d_v)
        mask: optional bool array (N_q, N_kv), True = attend, False = mask out.
    """
    d_k = q.shape[-1]
    scores = (q @ k.T) / np.sqrt(float(d_k))
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    if mask is not None:
        exp_scores = np.where(mask, exp_scores, 0.0)
    weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    return weights @ v


def verify_tree_attention_parity(
    tree: DraftTree,
    prefix_len: int = 16,
    d_model: int = 32,
    seed: int = 42,
) -> float:
    """Prove flattened tree-masked attention matches sequential per-path attention.

    Returns max absolute difference across all nodes and feature dimensions.
    """
    rng = np.random.default_rng(seed)
    n = tree.size

    k_prefix = rng.standard_normal((prefix_len, d_model))
    v_prefix = rng.standard_normal((prefix_len, d_model))

    q_tree = rng.standard_normal((n, d_model))
    k_tree = rng.standard_normal((n, d_model))
    v_tree = rng.standard_normal((n, d_model))

    mask, pos_ids = build_tree_attention_mask(tree, prefix_len=prefix_len)
    k_full = np.concatenate([k_prefix, k_tree], axis=0)
    v_full = np.concatenate([v_prefix, v_tree], axis=0)
    out_tree = scaled_dot_product_attention(q_tree, k_full, v_full, mask=mask)

    max_err = 0.0
    for node in range(n):
        path = tree.path_to_root(node)
        assert pos_ids[node] == prefix_len + len(path) - 1
        k_seq = np.concatenate([k_prefix, k_tree[path]], axis=0)
        v_seq = np.concatenate([v_prefix, v_tree[path]], axis=0)
        q_node = q_tree[node : node + 1]
        out_seq = scaled_dot_product_attention(q_node, k_seq, v_seq, mask=None)[0]
        err = float(np.max(np.abs(out_tree[node] - out_seq)))
        if err > max_err:
            max_err = err
    return max_err


def _normalize_probs(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    p = np.maximum(p, 0.0)
    s = float(np.sum(p))
    if s <= 0.0:
        raise ValueError("Probability vector has zero total mass.")
    return p / s


def verify_node_stochastic_exact(
    target_probs: np.ndarray,
    candidate_tokens: Sequence[int],
    draft_dists: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> Tuple[Optional[int], int]:
    """Exact lossless multi-branch rejection sampling (SpecInfer / Sequoia).

    Each candidate_tokens[j] is assumed drawn from draft_dists[j].
    Returns:
        (accepted_child_idx, sampled_token)
        If a child j is accepted, accepted_child_idx = j and sampled_token = candidate_tokens[j].
        If all children are rejected, accepted_child_idx = None and sampled_token is drawn
        from the final residual distribution p^(k).
    """
    p_res = _normalize_probs(target_probs)
    for j, (tok, q_raw) in enumerate(zip(candidate_tokens, draft_dists)):
        q = _normalize_probs(q_raw)
        q_tok = q[tok]
        accept_prob = 1.0 if q_tok <= 0.0 else min(1.0, p_res[tok] / q_tok)
        if rng.random() < accept_prob:
            return j, int(tok)
        diff = np.maximum(0.0, p_res - q)
        rem = float(np.sum(diff))
        if rem <= 1e-15:
            # All target mass was covered by q; mathematically unreachable unless numerical noise
            return j, int(tok)
        p_res = diff / rem

    bonus_tok = int(rng.choice(len(p_res), p=p_res))
    return None, bonus_tok


def verify_node_deterministic_exact(
    target_probs: np.ndarray,
    candidate_tokens: Sequence[int],
    rng: np.random.Generator,
) -> Tuple[Optional[int], int]:
    """Exact lossless verification for distinct deterministic candidates (EAGLE-2/3 top-k).

    Given distinct candidate tokens {x_1, ..., x_k}, accepts x_j with probability
    p(x_j) / (1 - sum_{l < j} p(x_l)), and if all are rejected, samples from
    the residual target distribution supported on V \\ {x_1, ..., x_k}.
    """
    p_res = _normalize_probs(target_probs)
    seen = set()
    for j, tok in enumerate(candidate_tokens):
        if tok in seen:
            continue
        seen.add(tok)
        accept_prob = float(p_res[tok])
        if rng.random() < accept_prob:
            return j, int(tok)
        p_res = p_res.copy()
        p_res[tok] = 0.0
        rem = float(np.sum(p_res))
        if rem <= 1e-15:
            return j, int(tok)
        p_res /= rem

    bonus_tok = int(rng.choice(len(p_res), p=p_res))
    return None, bonus_tok


def exact_single_step_marginal_stochastic(
    target_probs: np.ndarray,
    draft_dists: Sequence[np.ndarray],
) -> np.ndarray:
    """Compute exact analytical output distribution of stochastic multi-branch verification.

    Integrates over all possible draft draws (x_1 ~ q^(1), ..., x_k ~ q^(k)) when q^(j)
    are independent of prior rejected tokens, proving TVD(P_out, p_target) = 0 to machine epsilon.
    """
    p = _normalize_probs(target_probs)
    v = len(p)
    out = np.zeros(v, dtype=np.float64)
    p_res = p.copy()
    reach_prob = 1.0

    for q_raw in draft_dists:
        q = _normalize_probs(q_raw)
        # Contribution of accepting x at step j: reach_prob * q(x) * min(1, p_res(x)/q(x))
        # = reach_prob * min(p_res(x), q(x))
        acc_vec = np.minimum(p_res, q)
        out += reach_prob * acc_vec
        diff = np.maximum(0.0, p_res - q)
        rem = float(np.sum(diff))
        reach_prob *= rem
        if rem <= 1e-15:
            return out
        p_res = diff / rem

    out += reach_prob * p_res
    return out


def exact_single_step_marginal_deterministic(
    target_probs: np.ndarray,
    candidate_tokens: Sequence[int],
) -> np.ndarray:
    """Compute exact analytical output distribution of deterministic distinct-candidate verification."""
    p = _normalize_probs(target_probs)
    v = len(p)
    out = np.zeros(v, dtype=np.float64)
    p_res = p.copy()
    reach_prob = 1.0
    seen = set()

    for tok in candidate_tokens:
        if tok in seen:
            continue
        seen.add(tok)
        out[tok] += reach_prob * p_res[tok]
        rem = 1.0 - p_res[tok]
        reach_prob *= rem
        p_res = p_res.copy()
        p_res[tok] = 0.0
        s = float(np.sum(p_res))
        if s <= 1e-15 or reach_prob <= 1e-15:
            return out
        p_res /= s

    out += reach_prob * p_res
    return out


def verify_full_tree_deterministic(
    tree: DraftTree,
    target_probs_per_node: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> List[int]:
    """Run exact multi-level tree verification (deterministic distinct candidates).

    Returns the list of accepted/generated tokens (length >= 1, at most max_depth + 1).
    """
    children = tree.children_map()
    generated: List[int] = []
    cur = 0
    while True:
        ch = children[cur]
        p = target_probs_per_node[cur]
        if not ch:
            # Leaf reached: emit final bonus token from target distribution at leaf
            bonus = int(rng.choice(len(p), p=_normalize_probs(p)))
            generated.append(bonus)
            break
        cand_tokens = [tree.tokens[c] for c in ch]
        acc_idx, tok = verify_node_deterministic_exact(p, cand_tokens, rng)
        generated.append(tok)
        if acc_idx is None:
            # Rejected all children and emitted exact residual token
            break
        cur = ch[acc_idx]
    return generated


def exact_multi_step_tree_tvd(
    tree: DraftTree,
    target_fn: Callable[[Tuple[int, ...]], np.ndarray],
    vocab_size: int,
    horizon: int,
) -> float:
    """Prove exact multi-step joint distribution parity over horizon tokens.

    Enumerates all vocab_size**horizon token sequences under:
      (a) Autoregressive target model target_fn(prefix)
      (b) Exact tree verification (repeating tree verification until `horizon` tokens are emitted)
    For tractability, use small vocab_size (e.g. 3-4) and horizon (e.g. 2-3).
    Returns exact Total Variation Distance 0.5 * sum |P_tree(seq) - P_ar(seq)|.
    """
    # Compute exact AR joint distribution over all sequences of length `horizon`
    ar_probs: Dict[Tuple[int, ...], float] = {(): 1.0}
    for _ in range(horizon):
        nxt: Dict[Tuple[int, ...], float] = {}
        for seq, prob in ar_probs.items():
            p = _normalize_probs(target_fn(seq))
            for tok in range(vocab_size):
                nxt[seq + (tok,)] = prob * float(p[tok])
        ar_probs = nxt

    # Compute exact distribution of one tree-verification step starting from a prefix
    children = tree.children_map()

    def one_tree_step_dist(prefix: Tuple[int, ...]) -> Dict[Tuple[int, ...], float]:
        """Exact distribution over emitted token chunks (length >= 1) from one tree pass."""
        result: Dict[Tuple[int, ...], float] = {}

        def dfs(node: int, emitted: Tuple[int, ...], prob: float) -> None:
            if prob <= 0.0:
                return
            full_prefix = prefix + emitted
            p = _normalize_probs(target_fn(full_prefix))
            ch = children[node]
            if not ch:
                for tok in range(vocab_size):
                    chunk = emitted + (tok,)
                    result[chunk] = result.get(chunk, 0.0) + prob * float(p[tok])
                return

            # Distinct deterministic candidates at this node
            p_res = p.copy()
            reach = 1.0
            seen = set()
            for c in ch:
                tok = tree.tokens[c]
                if tok in seen:
                    continue
                seen.add(tok)
                acc_p = float(p_res[tok])
                if reach * acc_p > 0.0:
                    dfs(c, emitted + (tok,), prob * reach * acc_p)
                rem = 1.0 - acc_p
                reach *= rem
                p_res = p_res.copy()
                p_res[tok] = 0.0
                s = float(np.sum(p_res))
                if s <= 1e-15 or reach <= 1e-15:
                    return
                p_res /= s

            # Fallback residual token terminates this tree step
            for tok in range(vocab_size):
                if p_res[tok] > 0.0:
                    chunk = emitted + (tok,)
                    result[chunk] = result.get(chunk, 0.0) + prob * reach * float(p_res[tok])

        dfs(0, (), 1.0)
        return result

    # Roll out tree verification until at least `horizon` tokens are emitted, then truncate to `horizon`
    active: Dict[Tuple[int, ...], float] = {(): 1.0}
    completed: Dict[Tuple[int, ...], float] = {}
    while active:
        nxt_active: Dict[Tuple[int, ...], float] = {}
        for prefix, prob in active.items():
            step_dist = one_tree_step_dist(prefix)
            for chunk, c_prob in step_dist.items():
                new_seq = prefix + chunk
                p_new = prob * c_prob
                if len(new_seq) >= horizon:
                    trunc = new_seq[:horizon]
                    completed[trunc] = completed.get(trunc, 0.0) + p_new
                else:
                    nxt_active[new_seq] = nxt_active.get(new_seq, 0.0) + p_new
        active = nxt_active

    tvd = 0.0
    for seq, p_ar in ar_probs.items():
        p_tr = completed.get(seq, 0.0)
        tvd += abs(p_ar - p_tr)
    return 0.5 * tvd
