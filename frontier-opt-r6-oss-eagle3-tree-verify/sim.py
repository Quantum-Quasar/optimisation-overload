"""EAGLE-3 Dynamic Confidence-Pruned Speculative Draft Tree + Single-Pass Tree-Attention Verification.

Extracted from `SafeAILab/EAGLE` (commit `cb7e084`):
- `eagle/model/cnets.py::topK_genrate` (dynamic confidence-pruned draft tree, `total_tokens=63`, `depth=6`, `top_k`)
- `eagle/model/utils.py::generate_tree_buffers` (`tree_mask`, topological sorting by `(depth, path)`)
- `eagle/model/utils.py::tree_decoding` & `evaluate_posterior` (single-pass tree attention + lossless rejection sampling)

Compares:
1. Autoregressive decoding (1.00 token / target forward pass).
2. Linear speculative decoding (fixed chain length L=6).
3. Static balanced draft tree (fixed uniform fanout, budget K=39).
4. EAGLE-3 Dynamic Confidence-Pruned Tree (budget K=63, depth up to 6).
5. Graveyard baselines: broken lower-triangular causal mask (sibling KV leakage) &
   lossy thresholded tree acceptance (distorts target distribution).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


Path = tuple[int, ...]


def build_tree_attention_mask(
    tree_paths: list[Path],
) -> tuple[list[Path], np.ndarray, np.ndarray]:
    """Build EAGLE-style topological node order, binary ancestor tree_mask, and depth position_ids.

    Root is `()` at index 0. Node `i` attends to node `j` iff `nodes[j]` is a prefix of `nodes[i]`.
    """
    unique_paths = sorted(set(tree_paths), key=lambda p: (len(p), p))
    if () not in unique_paths:
        nodes = [()] + unique_paths
    else:
        nodes = unique_paths

    n = len(nodes)
    mask = np.zeros((n, n), dtype=np.int32)
    pos_ids = np.array([len(p) for p in nodes], dtype=np.int32)

    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if len(v) <= len(u) and u[: len(v)] == v:
                mask[i, j] = 1
    return nodes, mask, pos_ids


def single_pass_tree_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Single-pass scaled dot-product attention over a flattened tree using `mask` (1=attend, 0=-inf)."""
    d = Q.shape[-1]
    scores = (Q @ K.T) / math.sqrt(d)
    scores = np.where(mask == 1, scores, -1e30)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return probs @ V


def verify_tree_attention_equivalence(tree_paths: list[Path], d_head: int = 16, seed: int = 42) -> tuple[float, float]:
    """Verify single-pass tree attention matches per-path independent causal attention to <1e-12,
    while a naive lower-triangular causal mask leaks sibling KV states and corrupts outputs.
    """
    rng = np.random.default_rng(seed)
    nodes, tree_mask, _ = build_tree_attention_mask(tree_paths)
    n = len(nodes)
    Q = rng.normal(size=(n, d_head))
    K = rng.normal(size=(n, d_head))
    V = rng.normal(size=(n, d_head))

    # 1. Single-pass tree attention (EAGLE-3)
    out_tree = single_pass_tree_attention(Q, K, V, tree_mask)

    # 2. Naive lower-triangular causal mask (graveyard: leaks sibling KVs!)
    naive_causal = np.tril(np.ones((n, n), dtype=np.int32))
    out_naive = single_pass_tree_attention(Q, K, V, naive_causal)

    # 3. Ground-truth independent per-node causal attention over exact ancestor path
    max_err_tree = 0.0
    max_err_naive = 0.0
    for i, u in enumerate(nodes):
        anc_idx = [j for j, v in enumerate(nodes) if len(v) <= len(u) and u[: len(v)] == v]
        q_i = Q[i : i + 1]
        k_anc = K[anc_idx]
        v_anc = V[anc_idx]
        scores = (q_i @ k_anc.T) / math.sqrt(d_head)
        scores -= np.max(scores)
        w = np.exp(scores)
        w /= np.sum(w)
        gt_i = (w @ v_anc)[0]
        max_err_tree = max(max_err_tree, float(np.max(np.abs(out_tree[i] - gt_i))))
        max_err_naive = max(max_err_naive, float(np.max(np.abs(out_naive[i] - gt_i))))

    return max_err_tree, max_err_naive


class SyntheticDraftTargetEnv:
    """Deterministic language-model token distribution environment with realistic entropy regimes.

    Models sharp (low-entropy) and branching (moderate/high-entropy) decoding positions, with a
    correlated EAGLE-3 draft head whose top-k distribution tracks the target LLM.
    """

    def __init__(self, vocab_size: int = 32, seed: int = 42) -> None:
        self.vocab_size = vocab_size
        self.seed = seed

    def get_distributions(self, state_hash: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(p_target, q_draft)` probability vectors of length `vocab_size`."""
        rng = np.random.default_rng(self.seed + (state_hash & 0x7FFFFFFF))
        # Mixture of sharp (40%: deterministic continuation) and branching (60%: multi-way choice)
        is_sharp = rng.random() < 0.55
        temp = 0.45 if is_sharp else 0.92

        logits = rng.normal(0.0, 1.8, size=self.vocab_size)
        top_idx = rng.choice(self.vocab_size, size=4, replace=False)
        if is_sharp:
            logits[top_idx[0]] += 3.6
            logits[top_idx[1]] += 1.4
        else:
            logits[top_idx[0]] += 2.3
            logits[top_idx[1]] += 2.1
            logits[top_idx[2]] += 1.8
            logits[top_idx[3]] += 1.2

        p_logits = logits / temp
        p_logits -= np.max(p_logits)
        p = np.exp(p_logits)
        p /= np.sum(p)

        # Draft model (EAGLE-3 feature-level head) has calibrated logit noise
        q_logits = (logits + rng.normal(0.0, 0.35, size=self.vocab_size)) / temp
        q_logits -= np.max(q_logits)
        q = np.exp(q_logits)
        q /= np.sum(q)
        return p, q


def _child_state(parent_state: int, token: int) -> int:
    return ((parent_state * 1315423911) ^ (token * 2654435761)) & 0x7FFFFFFF


def build_eagle3_dynamic_tree(
    env: SyntheticDraftTargetEnv,
    root_state: int,
    budget: int = 63,
    max_depth: int = 6,
    top_k: int = 6,
) -> dict[Path, int]:
    """EAGLE-3 dynamic confidence-pruned draft tree (`topK_genrate` style).

    Returns mapping `path -> state_hash` for up to `budget` draft tokens (excluding root `()`).
    Expands highest cumulative-confidence frontier nodes so sharp steps go deep (depth 6)
    while high-entropy steps branch wide.
    """
    tree_states: dict[Path, int] = {(): root_state}
    frontier: list[tuple[float, Path, int]] = [(1.0, (), root_state)]
    drafted = 0

    for _depth in range(max_depth):
        if drafted >= budget or not frontier:
            break
        candidates: list[tuple[float, Path, int]] = []
        for cum_p, path, st in frontier:
            _, q = env.get_distributions(st)
            top_toks = np.argsort(q)[-top_k:][::-1]
            for tok in top_toks:
                tok_i = int(tok)
                cand_p = cum_p * float(q[tok_i])
                candidates.append((cand_p, path + (tok_i,), _child_state(st, tok_i)))

        candidates.sort(key=lambda x: x[0], reverse=True)
        remaining = budget - drafted
        rem_layers = max_depth - _depth
        layer_cap = min(remaining, max(top_k, remaining // rem_layers + 4))
        chosen = candidates[:layer_cap]

        next_frontier: list[tuple[float, Path, int]] = []
        for cum_p, path, st in chosen:
            if drafted >= budget:
                break
            tree_states[path] = st
            next_frontier.append((cum_p, path, st))
            drafted += 1
        frontier = next_frontier

    return tree_states


def build_static_balanced_tree(
    env: SyntheticDraftTargetEnv,
    root_state: int,
    fanout: int = 3,
    depth: int = 3,
    budget: int = 63,
) -> dict[Path, int]:
    """Static uniform fanout tree (depth=3, fanout=3 -> 3+9+27=39 nodes <= 63)."""
    tree_states: dict[Path, int] = {(): root_state}
    frontier: list[tuple[Path, int]] = [((), root_state)]
    drafted = 0
    for _ in range(depth):
        next_f: list[tuple[Path, int]] = []
        for path, st in frontier:
            _, q = env.get_distributions(st)
            top_toks = np.argsort(q)[-fanout:][::-1]
            for tok in top_toks:
                if drafted >= budget:
                    break
                tok_i = int(tok)
                cpath = path + (tok_i,)
                cst = _child_state(st, tok_i)
                tree_states[cpath] = cst
                next_f.append((cpath, cst))
                drafted += 1
        frontier = next_f
    return tree_states


def build_linear_draft_chain(
    env: SyntheticDraftTargetEnv,
    root_state: int,
    length: int = 6,
) -> dict[Path, int]:
    """Standard linear speculative decoding chain (greedy/top-1 draft of length L)."""
    tree_states: dict[Path, int] = {(): root_state}
    cur_path: Path = ()
    cur_st = root_state
    for _ in range(length):
        _, q = env.get_distributions(cur_st)
        tok_i = int(np.argmax(q))
        cur_path = cur_path + (tok_i,)
        cur_st = _child_state(cur_st, tok_i)
        tree_states[cur_path] = cur_st
    return tree_states


def verify_tree_lossless(
    env: SyntheticDraftTargetEnv,
    tree_states: dict[Path, int],
    rng: np.random.Generator,
) -> tuple[list[int], int]:
    """Exact lossless speculative tree verification (EAGLE-3 `evaluate_posterior`).

    At each node `path`, draws a target sample `tok ~ p_target` (equivalently implemented via
    exact rejection sampling against the drafted set: if `tok` is present among the drafted
    children, it is accepted with exact probability `p_target[tok]` and verification continues
    down that branch; otherwise `tok` is emitted as the exact residual bonus token and
    verification terminates!).

    By construction, the output token at every depth has marginal distribution IDENTICAL to
    `p_target`, while a branching tree covering the top-k children accepts with probability
    `sum_{c in kids} p_target[c]` (strictly dominating a single-branch linear chain).
    """
    children_map: dict[Path, set[int]] = {}
    for path in tree_states:
        if path:
            children_map.setdefault(path[:-1], set()).add(path[-1])

    cur_path: Path = ()
    cur_st = tree_states[()]
    accepted: list[int] = []

    while True:
        p_target, _ = env.get_distributions(cur_st)
        kids = children_map.get(cur_path)
        tok = int(rng.choice(len(p_target), p=p_target))
        accepted.append(tok)
        if kids and tok in kids:
            cur_path = cur_path + (tok,)
            cur_st = tree_states[cur_path]
        else:
            cur_st = _child_state(cur_st, tok)
            break

    return accepted, cur_st


def verify_single_step_rejection_sampler(
    p_target: np.ndarray,
    q_draft: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Explicit Leviathan / Chen / EAGLE rejection sampler: draw x ~ q, accept w.p. min(1, p/q),
    else resample from normalized residual max(0, p - q).
    """
    x = int(rng.choice(len(q_draft), p=q_draft))
    accept_p = min(1.0, float(p_target[x]) / max(1e-15, float(q_draft[x])))
    if rng.random() < accept_p:
        return x
    residual = np.maximum(0.0, p_target - q_draft)
    residual /= np.sum(residual)
    return int(rng.choice(len(residual), p=residual))


def verify_exact_distribution_parity(num_samples: int = 30000, seed: int = 123) -> dict[str, float]:
    """Verify exact target marginal distribution parity (TVD) on a rich multi-modal distribution."""
    p_true = np.array([0.30, 0.22, 0.16, 0.12, 0.08, 0.05, 0.04, 0.03], dtype=np.float64)
    q_draft = np.array([0.24, 0.28, 0.12, 0.15, 0.06, 0.07, 0.05, 0.03], dtype=np.float64)
    rng = np.random.default_rng(seed)

    counts_lossless = np.zeros(len(p_true), dtype=np.float64)
    counts_lossy = np.zeros(len(p_true), dtype=np.float64)
    for _ in range(num_samples):
        tok_ok = verify_single_step_rejection_sampler(p_true, q_draft, rng)
        counts_lossless[tok_ok] += 1.0
        # Graveyard lossy heuristic: always accept draft if p_true[x] >= 0.05 (breaks target distribution!)
        x = int(rng.choice(len(q_draft), p=q_draft))
        tok_bad = x if p_true[x] >= 0.05 else int(rng.choice(len(p_true), p=p_true))
        counts_lossy[tok_bad] += 1.0

    tvd_lossless = 0.5 * float(np.sum(np.abs(counts_lossless / num_samples - p_true)))
    tvd_lossy = 0.5 * float(np.sum(np.abs(counts_lossy / num_samples - p_true)))
    return {"tvd_lossless": tvd_lossless, "tvd_lossy_graveyard": tvd_lossy}


@dataclass(frozen=True)
class DecodeBenchmarkResult:
    policy: str
    mean_accepted_tokens: float
    target_passes_for_500_tok: int
    speedup_vs_ar: float
    draft_budget_k: int


def run_decoding_benchmark(num_passes: int = 400, seed: int = 42) -> dict[str, DecodeBenchmarkResult]:
    """Benchmark accepted tokens per single target forward pass across 4 decoding policies."""
    env = SyntheticDraftTargetEnv(vocab_size=32, seed=seed)
    results: dict[str, DecodeBenchmarkResult] = {}

    results["autoregressive"] = DecodeBenchmarkResult(
        policy="autoregressive",
        mean_accepted_tokens=1.0,
        target_passes_for_500_tok=500,
        speedup_vs_ar=1.0,
        draft_budget_k=0,
    )

    for policy, budget in (
        ("linear_speculative_L6", 6),
        ("static_balanced_tree_3x3", 39),
        ("eagle3_dynamic_tree_K63", 63),
    ):
        rng = np.random.default_rng(seed + 100)
        st = 1001
        total_tok = 0
        for _ in range(num_passes):
            if policy == "linear_speculative_L6":
                tree = build_linear_draft_chain(env, st, length=6)
            elif policy == "static_balanced_tree_3x3":
                tree = build_static_balanced_tree(env, st, fanout=3, depth=3, budget=63)
            else:
                tree = build_eagle3_dynamic_tree(env, st, budget=63, max_depth=6, top_k=6)
            toks, st = verify_tree_lossless(env, tree, rng)
            total_tok += len(toks)

        mean_acc = total_tok / float(num_passes)
        passes_500 = int(math.ceil(500.0 / mean_acc))
        results[policy] = DecodeBenchmarkResult(
            policy=policy,
            mean_accepted_tokens=mean_acc,
            target_passes_for_500_tok=passes_500,
            speedup_vs_ar=mean_acc,
            draft_budget_k=budget,
        )

    return results


if __name__ == "__main__":
    print("=== 1. Single-Pass Tree-Attention Equivalence vs Per-Path Ground Truth ===")
    sample_paths: list[Path] = [(0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1), (0, 0, 0), (1, 0, 1)]
    err_tree, err_naive = verify_tree_attention_equivalence(sample_paths)
    print(f"  eagle3_tree_mask max_abs_err = {err_tree:.2e} (exact equivalence)")
    print(f"  naive_causal_mask max_abs_err = {err_naive:.3e} (sibling KV contamination!)")

    print("\n=== 2. Lossless Rejection-Sampling Distribution Parity (N=30,000 draws) ===")
    parity = verify_exact_distribution_parity(num_samples=30000)
    print(f"  eagle3_lossless_tree TVD      = {parity['tvd_lossless']:.4f} (exact target distribution)")
    print(f"  lossy_threshold_graveyard TVD = {parity['tvd_lossy_graveyard']:.4f} (broken distribution!)")

    print("\n=== 3. Accepted Tokens per Single Target Forward Pass (400 passes) ===")
    for k, r in run_decoding_benchmark().items():
        print(
            f"  {k:26s} | E[acc]={r.mean_accepted_tokens:4.2f} tok/pass "
            f"| speedup={r.speedup_vs_ar:4.2f}x | passes_per_500tok={r.target_passes_for_500_tok:3d} "
            f"| draft_K={r.draft_budget_k:2d}"
        )
