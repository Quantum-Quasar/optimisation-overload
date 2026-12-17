"""Speculative draft tree topologies, Sequoia DP optimizer, and EAGLE-2/3 dynamic trees.

Implements:
1. Linear Chain baseline (K sequential tokens, N = K + 1 nodes).
2. Static Balanced / Medusa-style Trees with independent-head acceptance decay.
3. Sequoia Exact DP Tree Optimizer (stationary & depth-dependent acceptance profiles)
   with exact tree reconstruction and brute-force optimality oracle for small N.
4. EAGLE-2/3 Context-Aware Dynamic Draft Tree (confidence-guided expansion + reranking)
   across easy (high-alpha), hard (low-alpha), bimodal, and uncalibrated-entropy regimes.
5. Coupled Markov / bigram target model quantifying Medusa independent-head correlation
   loss vs. autoregressive EAGLE draft conditioning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from tree_spec import DraftTree


# ---------------------------------------------------------------------------
# 1. Rank-Ordered Acceptance Profiles & Exact E[tau(T)] Evaluation
# ---------------------------------------------------------------------------

def geometric_rank_profile(alpha1: float, decay: float = 0.45, max_k: int = 16) -> np.ndarray:
    """Generate a realistic rank-ordered top-k incremental acceptance profile p_1 >= p_2 >= ...

    p_k is the incremental probability that the k-th distinct top-k candidate is accepted
    (i.e. target probability mass on the k-th ranked draft token).
    Ensures sum(p) <= 1.0.
    """
    p = np.zeros(max_k, dtype=np.float64)
    p[0] = alpha1
    rem = 1.0 - alpha1
    for k in range(1, max_k):
        val = min(rem, p[k - 1] * decay)
        p[k] = val
        rem -= val
    return p


def depth_dependent_profile(
    base_profile: np.ndarray,
    max_depth: int,
    depth_decay: float = 1.0,
) -> np.ndarray:
    """Create a (max_depth + 1, K) acceptance profile where depth d scales by depth_decay^(d-1)."""
    k_max = len(base_profile)
    prof = np.zeros((max_depth + 1, k_max), dtype=np.float64)
    for d in range(1, max_depth + 1):
        scale = depth_decay ** (d - 1)
        prof[d] = base_profile * scale
    return prof


def expected_accepted_tokens(tree: DraftTree, profile: np.ndarray) -> float:
    """Compute exact expected accepted tokens E[tau(T)] (including bonus token)."""
    is_2d = profile.ndim == 2
    children = tree.children_map()
    depths = tree.depths()
    reach = np.zeros(tree.size, dtype=np.float64)
    reach[0] = 1.0

    for u in range(tree.size):
        if reach[u] == 0.0:
            continue
        for rank, c in enumerate(children[u]):
            d_c = depths[c]
            if is_2d:
                p_c = float(profile[d_c, rank]) if (d_c < profile.shape[0] and rank < profile.shape[1]) else 0.0
            else:
                p_c = float(profile[rank]) if rank < len(profile) else 0.0
            reach[c] = reach[u] * p_c

    return float(np.sum(reach))


# ---------------------------------------------------------------------------
# 2. Baseline Topologies: Linear Chain & Static Balanced / Medusa Trees
# ---------------------------------------------------------------------------

def build_linear_chain(n_budget: int) -> DraftTree:
    """Build a linear chain of total size n_budget (1 root + n_budget - 1 draft tokens)."""
    if n_budget < 1:
        raise ValueError("n_budget must be >= 1")
    parents = [-1] + list(range(n_budget - 1))
    return DraftTree(parents=parents)


def build_static_balanced_tree(n_budget: int, branching: int = 2) -> DraftTree:
    """Build a breadth-first balanced k-ary tree clipped to total size n_budget."""
    if n_budget < 1:
        raise ValueError("n_budget must be >= 1")
    if branching < 1:
        raise ValueError("branching must be >= 1")
    parents = [-1]
    parent_idx = 0
    child_count = 0
    while len(parents) < n_budget:
        parents.append(parent_idx)
        child_count += 1
        if child_count == branching:
            parent_idx += 1
            child_count = 0
    return DraftTree(parents=parents)


def build_medusa_tree(n_budget: int, widths: Sequence[int] = (4, 3, 2, 1)) -> DraftTree:
    """Build a Medusa-style tapered static tree with per-depth branching widths."""
    if n_budget < 1:
        raise ValueError("n_budget must be >= 1")
    parents = [-1]
    frontier = [0]
    for b in widths:
        if len(parents) >= n_budget:
            break
        next_frontier = []
        for u in frontier:
            for _ in range(b):
                if len(parents) >= n_budget:
                    break
                idx = len(parents)
                parents.append(u)
                next_frontier.append(idx)
            if len(parents) >= n_budget:
                break
        frontier = next_frontier
        if not frontier:
            break
    while len(parents) < n_budget:
        parents.append(len(parents) - 1)
    return DraftTree(parents=parents)


# ---------------------------------------------------------------------------
# 3. Sequoia Exact Dynamic Programming Tree Optimizer
# ---------------------------------------------------------------------------

@dataclass
class SequoiaDPResult:
    tree: DraftTree
    expected_tokens: float
    n_budget: int
    max_depth: int
    width_by_depth: List[int]


def sequoia_dp_optimize(
    n_budget: int,
    profile: np.ndarray,
    max_depth: Optional[int] = None,
) -> SequoiaDPResult:
    """Exact Sequoia DP solver finding T*(n_budget, profile) maximizing E[tau(T)].

    Supports both stationary 1D profile p[k] and depth-dependent 2D profile p[d, k].
    Recurrence:
        F(d, n) = 1 + G(d, n - 1, 0)                      for n >= 1
        G(d, m, k) = max_{0 <= s <= m} (
            (p[d+1, k] * F(d+1, s) if s > 0 else 0) + G(d, m - s, k + 1)
        )
    """
    if n_budget < 1:
        raise ValueError("n_budget must be >= 1")
    if n_budget == 1:
        t = DraftTree(parents=[-1])
        return SequoiaDPResult(tree=t, expected_tokens=1.0, n_budget=1, max_depth=0, width_by_depth=[1])

    if profile.ndim == 1:
        d_cap = min(n_budget - 1, max_depth if max_depth is not None else n_budget - 1)
        prof2d = depth_dependent_profile(profile, max_depth=d_cap, depth_decay=1.0)
    else:
        d_cap = min(n_budget - 1, profile.shape[0] - 1)
        if max_depth is not None:
            d_cap = min(d_cap, max_depth)
        prof2d = profile[: d_cap + 1]

    k_max = prof2d.shape[1]
    F = np.zeros((d_cap + 1, n_budget + 1), dtype=np.float64)
    choice = np.zeros((d_cap + 1, n_budget, k_max), dtype=np.int32)

    F[d_cap, 1] = 1.0
    if n_budget >= 2:
        F[d_cap, 2:] = -1e18

    for d in range(d_cap - 1, -1, -1):
        G = np.zeros((n_budget, k_max + 1), dtype=np.float64)
        G[1:, k_max] = -1e18

        f_next = F[d + 1]
        for k in range(k_max - 1, -1, -1):
            pk = float(prof2d[d + 1, k])
            g_next = G[:, k + 1]
            if pk <= 0.0:
                G[:, k] = g_next
                continue
            # Vectorized over s for each m
            for m in range(n_budget):
                best_val = g_next[m]
                best_s = 0
                if m > 0:
                    s_arr = np.arange(1, m + 1)
                    vals = pk * f_next[s_arr] + g_next[m - s_arr]
                    idx = int(np.argmax(vals))
                    if vals[idx] > best_val + 1e-15:
                        best_val = float(vals[idx])
                        best_s = idx + 1
                G[m, k] = best_val
                choice[d, m, k] = best_s

        F[d, 0] = 0.0
        F[d, 1:] = 1.0 + G[:, 0]

    parents: List[int] = [-1]

    def build_subtree(parent_id: int, d: int, n_sub: int) -> None:
        m = n_sub - 1
        if m <= 0 or d >= d_cap:
            return
        allocs: List[int] = []
        rem = m
        for k in range(k_max):
            if rem <= 0:
                break
            s = int(choice[d, rem, k])
            if s > 0:
                allocs.append(s)
                rem -= s
        child_ids = []
        for s in allocs:
            cid = len(parents)
            parents.append(parent_id)
            child_ids.append((cid, s))
        for cid, s in child_ids:
            build_subtree(cid, d + 1, s)

    build_subtree(0, 0, n_budget)
    tree = DraftTree(parents=parents)
    exact_e = expected_accepted_tokens(tree, prof2d)
    return SequoiaDPResult(
        tree=tree,
        expected_tokens=exact_e,
        n_budget=n_budget,
        max_depth=tree.max_depth,
        width_by_depth=tree.width_by_depth(),
    )


def brute_force_optimal_tree_value(n_budget: int, profile: np.ndarray) -> float:
    """Exhaustive enumeration of all ordered rooted trees of size n_budget (for small N <= 9)."""
    k_max = len(profile)
    memo: Dict[int, float] = {1: 1.0}

    def compositions(total: int, max_parts: int) -> List[Tuple[int, ...]]:
        if total == 0:
            return [()]
        if max_parts == 1:
            return [(total,)]
        res: List[Tuple[int, ...]] = []
        for first in range(1, total + 1):
            for rest in compositions(total - first, max_parts - 1):
                res.append((first,) + rest)
        return res

    for n in range(2, n_budget + 1):
        best = 1.0
        for comp in compositions(n - 1, min(n - 1, k_max)):
            val = 1.0 + sum(float(profile[idx]) * memo[s] for idx, s in enumerate(comp))
            if val > best:
                best = val
        memo[n] = best
    return memo[n_budget]


# ---------------------------------------------------------------------------
# 4. EAGLE-2/3 Context-Aware Dynamic Draft Trees & Regime Simulations
# ---------------------------------------------------------------------------

@dataclass
class DynamicTreeMetrics:
    name: str
    mean_accepted_tokens: float
    mean_depth: float
    mean_root_branching: float
    std_accepted_tokens: float


class SyntheticContextProcess:
    """Deterministic Markov/context-switching target + draft token process.

    Regimes:
      - 'easy': code/boilerplate (low entropy, high top-1 target prob ~0.91)
      - 'hard': math/creative (high entropy, lower top-1 target prob ~0.38)
      - 'bimodal': realistic LLM alternating between easy spans (50%) and hard spans (50%)
    """

    def __init__(
        self,
        vocab_size: int = 16,
        regime: str = "bimodal",
        draft_noise: float = 0.25,
        draft_temp_miscalibration: float = 1.0,
        seed: int = 123,
    ) -> None:
        self.vocab_size = vocab_size
        self.regime = regime
        self.draft_noise = draft_noise
        self.draft_temp_miscalibration = draft_temp_miscalibration
        self.base_seed = seed
        self._cache: Dict[Tuple[int, Tuple[int, ...]], Tuple[np.ndarray, np.ndarray]] = {}

    def _state_rng(self, step_id: int, path: Tuple[int, ...]) -> np.random.Generator:
        h = (self.base_seed * 1000003) ^ (step_id * 9176)
        for tok in path:
            h = ((h * 1315423911) ^ (tok + 0x9E3779B9)) & 0xFFFFFFFFFFFFFFFF
        return np.random.default_rng(h)

    def _is_easy_state(self, step_id: int, path: Tuple[int, ...]) -> bool:
        if self.regime == "easy":
            return True
        if self.regime == "hard":
            return False
        # Bimodal: sticky per-step context (50% easy code span, 50% hard reasoning span)
        r = self._state_rng(step_id, ()).random()
        base_easy = r < 0.50
        if len(path) == 0:
            return base_easy
        r_flip = self._state_rng(step_id, path).random()
        return (not base_easy) if (r_flip < 0.08) else base_easy

    def target_and_draft_probs(
        self,
        step_id: int,
        path: Tuple[int, ...],
    ) -> Tuple[np.ndarray, np.ndarray]:
        key = (step_id, path)
        if key in self._cache:
            return self._cache[key]

        rng = self._state_rng(step_id, path)
        easy = self._is_easy_state(step_id, path)

        perm = rng.permutation(self.vocab_size)
        ranks = np.arange(self.vocab_size, dtype=np.float64)
        if easy:
            base_logits = -2.45 * np.log1p(ranks) - 0.55 * ranks
            base_logits[0] += 1.65
        else:
            base_logits = -0.78 * np.log1p(ranks) - 0.22 * ranks
            base_logits[0] += 0.35

        target_logits = np.empty(self.vocab_size, dtype=np.float64)
        target_logits[perm] = base_logits

        noise = rng.normal(0.0, self.draft_noise, size=self.vocab_size)
        draft_logits = (target_logits + noise) / self.draft_temp_miscalibration

        def softmax(z: np.ndarray) -> np.ndarray:
            z = z - np.max(z)
            e = np.exp(z)
            return e / np.sum(e)

        pair = (softmax(target_logits), softmax(draft_logits))
        self._cache[key] = pair
        return pair


def build_eagle_dynamic_tree(
    process: SyntheticContextProcess,
    step_id: int,
    n_budget: int,
    max_depth: int = 15,
    expand_k: int = 4,
    branch_k: int = 4,
) -> DraftTree:
    """EAGLE-2/3 confidence-guided dynamic tree expansion + global top-(N-1) reranking."""
    if n_budget <= 1:
        return DraftTree(parents=[-1], tokens=[0])

    pool: List[Tuple[int, int, int, float, Tuple[int, ...]]] = [(-1, 0, 0, 1.0, ())]
    frontier: List[int] = [0]

    for d in range(1, max_depth + 1):
        frontier.sort(key=lambda idx: pool[idx][3], reverse=True)
        to_expand = frontier[:expand_k]
        next_frontier: List[int] = []

        for p_idx in to_expand:
            _, _, _, p_cum, p_path = pool[p_idx]
            if p_cum < 1e-4:
                continue
            _, q = process.target_and_draft_probs(step_id, p_path)
            top_toks = np.argsort(-q)[:branch_k]
            for tok in top_toks:
                tok_i = int(tok)
                c_cum = p_cum * float(q[tok_i])
                c_idx = len(pool)
                pool.append((p_idx, tok_i, d, c_cum, p_path + (tok_i,)))
                next_frontier.append(c_idx)

        frontier = next_frontier
        if not frontier:
            break

    candidates = list(range(1, len(pool)))
    candidates.sort(key=lambda idx: (-pool[idx][3], pool[idx][2], idx))
    selected_set = {0}
    selected_order = [0]
    for idx in candidates:
        if len(selected_order) >= n_budget:
            break
        chain = []
        cur = idx
        while cur not in selected_set:
            chain.append(cur)
            cur = pool[cur][0]
        chain.reverse()
        if len(selected_order) + len(chain) <= n_budget:
            for c in chain:
                selected_set.add(c)
                selected_order.append(c)

    selected_order.sort(key=lambda idx: (pool[idx][2], idx))
    remap = {old: new for new, old in enumerate(selected_order)}
    parents = [-1]
    tokens = [0]
    for old in selected_order[1:]:
        p_old, tok, _, _, _ = pool[old]
        parents.append(remap[p_old])
        tokens.append(tok)

    return DraftTree(parents=parents, tokens=tokens)


def assign_static_tree_tokens(
    tree_template: DraftTree,
    process: SyntheticContextProcess,
    step_id: int,
) -> DraftTree:
    """Populate a static tree template with top-k draft tokens at each node."""
    children = tree_template.children_map()
    tokens = [0] * tree_template.size
    paths: List[Tuple[int, ...]] = [()] * tree_template.size

    for u in range(tree_template.size):
        ch = children[u]
        if not ch:
            continue
        _, q = process.target_and_draft_probs(step_id, paths[u])
        top_toks = np.argsort(-q)[: len(ch)]
        for c, tok in zip(ch, top_toks):
            tokens[c] = int(tok)
            paths[c] = paths[u] + (int(tok),)

    return DraftTree(parents=list(tree_template.parents), tokens=tokens)


def exact_tree_expected_tokens_on_step(
    tree: DraftTree,
    process: SyntheticContextProcess,
    step_id: int,
) -> float:
    """Compute exact analytical E[tau(T)] on a single context step under deterministic exact verification."""
    children = tree.children_map()
    reach = np.zeros(tree.size, dtype=np.float64)
    reach[0] = 1.0
    paths: List[Tuple[int, ...]] = [()] * tree.size

    for u in range(tree.size):
        if reach[u] <= 0.0:
            continue
        ch = children[u]
        if not ch:
            continue
        p, _ = process.target_and_draft_probs(step_id, paths[u])
        seen = set()
        for c in ch:
            tok = tree.tokens[c]
            paths[c] = paths[u] + (tok,)
            if tok in seen:
                continue
            seen.add(tok)
            reach[c] = reach[u] * float(p[tok])

    return float(np.sum(reach))


def estimate_empirical_rank_profile(
    process: SyntheticContextProcess,
    n_steps: int = 100,
    max_k: int = 8,
) -> np.ndarray:
    """Estimate average rank-k acceptance probability p_k across a process for Sequoia static DP."""
    acc = np.zeros(max_k, dtype=np.float64)
    for s in range(n_steps):
        p, q = process.target_and_draft_probs(s, ())
        order = np.argsort(-q)[:max_k]
        acc += p[order]
    return acc / float(n_steps)


def evaluate_topologies_on_process(
    process: SyntheticContextProcess,
    n_budget: int = 16,
    n_steps: int = 100,
    max_depth: Optional[int] = None,
) -> Dict[str, DynamicTreeMetrics]:
    """Compare Linear, Balanced, Medusa, Sequoia DP, and EAGLE-2/3 Dynamic on `process`."""
    d_cap = (n_budget - 1) if max_depth is None else max_depth
    emp_profile = estimate_empirical_rank_profile(process, n_steps=n_steps, max_k=min(8, process.vocab_size))
    static_templates = {
        "linear_chain": build_linear_chain(n_budget),
        "balanced_binary": build_static_balanced_tree(n_budget, branching=2),
        "medusa_static": build_medusa_tree(n_budget, widths=(4, 3, 2, 1)),
        "sequoia_dp": sequoia_dp_optimize(n_budget, emp_profile, max_depth=d_cap).tree,
    }

    results: Dict[str, DynamicTreeMetrics] = {}
    for name, tmpl in static_templates.items():
        vals = []
        for s in range(n_steps):
            inst = assign_static_tree_tokens(tmpl, process, s)
            vals.append(exact_tree_expected_tokens_on_step(inst, process, s))
        arr = np.array(vals, dtype=np.float64)
        ch0 = len(tmpl.children_map()[0])
        results[name] = DynamicTreeMetrics(
            name=name,
            mean_accepted_tokens=float(np.mean(arr)),
            mean_depth=float(tmpl.max_depth),
            mean_root_branching=float(ch0),
            std_accepted_tokens=float(np.std(arr)),
        )

    e_vals, e_depths, e_roots = [], [], []
    for s in range(n_steps):
        dyn = build_eagle_dynamic_tree(
            process, s, n_budget=n_budget, max_depth=d_cap, expand_k=4, branch_k=4
        )
        e_vals.append(exact_tree_expected_tokens_on_step(dyn, process, s))
        e_depths.append(dyn.max_depth)
        e_roots.append(len(dyn.children_map()[0]))
    arr = np.array(e_vals, dtype=np.float64)
    results["eagle_dynamic"] = DynamicTreeMetrics(
        name="eagle_dynamic",
        mean_accepted_tokens=float(np.mean(arr)),
        mean_depth=float(np.mean(e_depths)),
        mean_root_branching=float(np.mean(e_roots)),
        std_accepted_tokens=float(np.std(arr)),
    )
    return results


# ---------------------------------------------------------------------------
# 5. Medusa Independent-Head Correlation Loss vs. EAGLE Autoregressive Draft
# ---------------------------------------------------------------------------

def simulate_medusa_vs_eagle_correlation_loss(
    vocab_size: int = 16,
    n_budget: int = 29,
    coupling_strength: float = 0.85,
) -> Dict[str, float]:
    """Quantify exact Medusa independent-head correlation loss vs EAGLE autoregressive draft.

    Uses a symmetric 3-level tree (1 + 4 + 8 + 16 = 29 nodes, widths=(4, 2, 2)) where:
      - Step 1: P(x_1 | h_0) splits mass across top-4 tokens [0.38, 0.28, 0.20, 0.14].
      - Step d >= 2: P(x_d | x_{d-1}) places `coupling_strength` mass on (x_{d-1} + 1) mod V.
    EAGLE conditions on x_{d-1}; Medusa predicts only the unconditioned marginal P(x_d | h_0).
    """
    p1 = np.zeros(vocab_size, dtype=np.float64)
    p1[:4] = [0.38, 0.28, 0.20, 0.14]

    T = np.full((vocab_size, vocab_size), (1.0 - coupling_strength) / (vocab_size - 1), dtype=np.float64)
    for i in range(vocab_size):
        T[i, (i + 1) % vocab_size] = coupling_strength

    medusa_marginals = [p1]
    for _ in range(4):
        medusa_marginals.append(medusa_marginals[-1] @ T)

    tmpl = build_medusa_tree(n_budget, widths=(4, 2, 2))
    children = tmpl.children_map()
    depths = tmpl.depths()

    def eval_conditioned_vs_marginal(use_autoregressive: bool) -> Tuple[float, List[float]]:
        reach = np.zeros(tmpl.size, dtype=np.float64)
        reach[0] = 1.0
        node_tok = [-1] * tmpl.size

        for u in range(tmpl.size):
            if reach[u] <= 0.0:
                continue
            ch = children[u]
            if not ch:
                continue
            d_child = depths[u] + 1
            p_true = p1 if u == 0 else T[node_tok[u]]
            q_draft = p_true if use_autoregressive else medusa_marginals[d_child - 1]
            top_toks = np.argsort(-q_draft)[: len(ch)]
            seen = set()
            for c, tok in zip(ch, top_toks):
                tok_i = int(tok)
                node_tok[c] = tok_i
                if tok_i in seen:
                    continue
                seen.add(tok_i)
                reach[c] = reach[u] * float(p_true[tok_i])

        max_d = max(depths)
        depth_mass = [0.0] * (max_d + 1)
        for u, d in enumerate(depths):
            depth_mass[d] += float(reach[u])
        return float(np.sum(reach)), depth_mass

    eagle_e, eagle_d = eval_conditioned_vs_marginal(use_autoregressive=True)
    medusa_e, medusa_d = eval_conditioned_vs_marginal(use_autoregressive=False)

    return {
        "eagle_expected_tokens": round(eagle_e, 4),
        "medusa_expected_tokens": round(medusa_e, 4),
        "relative_loss_pct": round(100.0 * (eagle_e - medusa_e) / eagle_e, 2),
        "eagle_depth2_mass": round(eagle_d[2], 4) if len(eagle_d) > 2 else 0.0,
        "medusa_depth2_mass": round(medusa_d[2], 4) if len(medusa_d) > 2 else 0.0,
        "eagle_depth3_mass": round(eagle_d[3], 4) if len(eagle_d) > 3 else 0.0,
        "medusa_depth3_mass": round(medusa_d[3], 4) if len(medusa_d) > 3 else 0.0,
    }
