"""Calibrated Lean 4 Proof-Search Environment, Hardware Roofline, & Premise-Selection RAG.

Models the dual-bottleneck formal theorem proving loop in Lean 4:
1. GPU neural tactic generator (8B FP8 LLM on 1x H100-SXM5): batch latency T_gpu(B) = t0 + alpha * B.
2. CPU Lean 4 kernel worker pool (W workers): verification latency t_ver (heavy-tailed mix of fast
   algebraic/decidable tactics and slow simp/aesop/nlinarith tactics, capped at timeout).
3. Proof DAG benchmarks across Easy (d=3), Medium (d=6), Hard (d=10), and Competition-Hard (d=14)
   tiers featuring commutative diamond states (transposition collisions), deceptive high-prior trap
   branches, valid-but-unprovable Lean subgoals, and decomposable conjunctive subgoals.
4. Premise-selection retrieval over a Mathlib4-scale lemma library comparing No-RAG, Sparse-BM25,
   Dense-BiEncoder, and Hybrid-RRF+TypeFilter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class HardwareConfig:
    """Calibrated H100-SXM5 FP8 8B Tactic Generator + Lean 4 CPU Kernel Pool."""

    gpu_fixed_ms: float = 18.0         # Fixed weight-load / launch overhead per tactic-gen batch (ms)
    gpu_per_tactic_ms: float = 0.45    # Marginal decode cost per tactic candidate in batch (ms)
    cpu_verify_mean_ms: float = 120.0  # Mean Lean 4 kernel elaboration + type-check latency (ms)
    cpu_verify_fast_ms: float = 45.0   # Fast tactics (ring, linarith, rfl, exact)
    cpu_verify_slow_ms: float = 345.0  # Heavy tactics (simp, aesop, nlinarith)
    cpu_slow_prob: float = 0.25        # 0.75 * 45 + 0.25 * 345 = 120.0 ms exact mean
    cpu_timeout_ms: float = 1000.0
    cpu_workers: int = 128             # Parallel Lean 4 REPL worker processes (2x 64-core EPYC)
    rag_lookup_ms: float = 3.5         # Hybrid dense+sparse index lookup per batch (overlapped on CPU)

    def gpu_batch_ms(self, batch_size: int) -> float:
        """Exact GPU latency (ms) to generate `batch_size` tactics in one batched decode call."""
        if batch_size <= 0:
            return 0.0
        return self.gpu_fixed_ms + self.gpu_per_tactic_ms * batch_size

    def gpu_batch_ridge(self) -> float:
        """Batch size where marginal compute equals fixed overhead (t0 / alpha)."""
        return self.gpu_fixed_ms / self.gpu_per_tactic_ms

    def sync_gpu_utilization(self, batch_size: int = 1) -> float:
        """GPU utilization under synchronous GPU -> Lean-CPU round-trip (batch_size=1 starves GPU)."""
        t_gpu = self.gpu_batch_ms(batch_size)
        t_cpu = self.cpu_verify_mean_ms * math.ceil(batch_size / max(1, self.cpu_workers))
        return t_gpu / (t_gpu + t_cpu)

    def async_pipeline_utilization(self, batch_size: int, cpu_workers: int | None = None) -> float:
        """Steady-state GPU utilization for double-buffered async GPU-gen / CPU-verify pipeline.

        GPU produces B tactics every T_gpu(B) ms -> rate B / T_gpu(B).
        W CPU workers verify tactics at rate W / t_ver.
        Steady-state GPU utilization U_gpu = min(1.0, (W * T_gpu(B)) / (B * t_ver)).
        """
        w = self.cpu_workers if cpu_workers is None else cpu_workers
        if batch_size <= 0 or w <= 0:
            return 0.0
        t_gpu = self.gpu_batch_ms(batch_size)
        t_cpu_batch = (batch_size * self.cpu_verify_mean_ms) / float(w)
        return min(1.0, t_gpu / t_cpu_batch)

    def required_workers_for_saturation(self, batch_size: int) -> int:
        """Minimum CPU Lean workers W* needed to keep GPU at 100% steady-state utilization."""
        t_gpu = self.gpu_batch_ms(batch_size)
        return math.ceil((batch_size * self.cpu_verify_mean_ms) / t_gpu)


@dataclass(frozen=True)
class TheoremTier:
    """Calibrated Lean 4 theorem difficulty tier."""

    name: str
    depth: int                       # Canonical proof depth d
    branching: int                   # Legal candidate tactics per state
    diamond_layers: int              # Commutative rewrite diamond layers (2^r paths if no dedup)
    trap_branches: int               # High-prior deceptive dead-end branches near root
    trap_prior: float                # Prior mass placed on deceptive trap tactic
    base_step_prob: float            # Per-step tactic accuracy WITHOUT premise retrieval (No-RAG)
    rag_lift_slope: float            # Additional per-step accuracy gained at Recall@K = 1.0
    subgoal_depths: Tuple[int, ...]  # Conjunctive subgoal decomposition (sum == depth)
    portfolio_weight: float          # Weight in mixed benchmark suite

    def effective_step_prob(self, recall_at_k: float) -> float:
        """Per-step probability that the correct tactic is proposed in top-1 / valid beam."""
        p = self.base_step_prob + self.rag_lift_slope * recall_at_k
        return min(0.95, max(0.05, p))


DEFAULT_TIERS: Dict[str, TheoremTier] = {
    "easy": TheoremTier(
        name="easy",
        depth=3,
        branching=4,
        diamond_layers=1,
        trap_branches=0,
        trap_prior=0.0,
        base_step_prob=0.64,
        rag_lift_slope=0.24,
        subgoal_depths=(3,),
        portfolio_weight=0.35,
    ),
    "medium": TheoremTier(
        name="medium",
        depth=6,
        branching=5,
        diamond_layers=3,
        trap_branches=1,
        trap_prior=0.58,
        base_step_prob=0.42,
        rag_lift_slope=0.30,
        subgoal_depths=(3, 3),
        portfolio_weight=0.30,
    ),
    "hard": TheoremTier(
        name="hard",
        depth=10,
        branching=6,
        diamond_layers=5,
        trap_branches=2,
        trap_prior=0.62,
        base_step_prob=0.28,
        rag_lift_slope=0.32,
        subgoal_depths=(5, 5),
        portfolio_weight=0.20,
    ),
    "competition": TheoremTier(
        name="competition",
        depth=14,
        branching=6,
        diamond_layers=6,
        trap_branches=3,
        trap_prior=0.66,
        base_step_prob=0.22,
        rag_lift_slope=0.34,
        subgoal_depths=(4, 5, 5),
        portfolio_weight=0.15,
    ),
}


@dataclass(frozen=True)
class PremiseRetrievalMetrics:
    """Empirical premise-selection Recall@K and MRR on Mathlib4-style benchmark."""

    method: str
    library_size: int
    top_k: int
    recall_at_k: float
    mrr: float
    avg_latency_ms: float


def benchmark_premise_retrieval(
    n_queries: int = 200,
    n_lemmas: int = 2048,
    scale_library_size: int = 120_000,
    top_k: int = 16,
    seed: int = 20261218,
) -> Dict[str, PremiseRetrievalMetrics]:
    """Deterministic Mathlib4-style Premise-Selection Retrieval benchmark.

    Constructs a stratified hard-negative corpus of `n_lemmas` structured lemmas (representing
    a hard-negative shortlist from a 120K-lemma Mathlib4 library) where each lemma has:
    - A semantic embedding vector in R^32 (dense signal: algebraic/structural similarity)
    - A sparse symbol/type-head token set (sparse BM25 signal: rare exact identifiers)
    - A top-level Lean type-head signature (e.g., Eq, LE, Dvd, Finset.sum, Continuous, Prime)

    Queries come from two realistic regimes:
    - 50% exact-symbol heavy (sparse shines, dense misses rare identifier distinctions)
    - 50% semantic-paraphrase / renamed-variable heavy (dense shines, sparse misses lexical gap)
    """
    rng = np.random.default_rng(seed)
    dim = 32
    n_type_heads = 16
    n_vocab = 256

    # Build corpus embeddings (unit normalized)
    lemma_emb = rng.normal(0.0, 1.0, size=(n_lemmas, dim)).astype(np.float32)
    lemma_emb /= np.linalg.norm(lemma_emb, axis=1, keepdims=True) + 1e-12

    lemma_types = rng.integers(0, n_type_heads, size=n_lemmas)
    lemma_syms = rng.integers(0, n_vocab, size=(n_lemmas, 4))
    sym_counts = np.bincount(lemma_syms.ravel(), minlength=n_vocab).astype(np.float64)
    idf = np.log((n_lemmas + 1.0) / (sym_counts + 1.0)) + 1.0

    sparse_mat = np.zeros((n_lemmas, n_vocab), dtype=np.float32)
    rows = np.repeat(np.arange(n_lemmas), 4)
    cols = lemma_syms.ravel()
    sparse_mat[rows, cols] = idf[cols].astype(np.float32)
    sparse_mat /= np.linalg.norm(sparse_mat, axis=1, keepdims=True) + 1e-12

    target_ids = rng.integers(0, n_lemmas, size=n_queries)

    hits = {"sparse_bm25": 0, "dense_biencoder": 0, "hybrid_rrf_typefilter": 0}
    mrr_sum = {"sparse_bm25": 0.0, "dense_biencoder": 0.0, "hybrid_rrf_typefilter": 0.0}

    for q_idx, tid in enumerate(target_ids):
        target_type = lemma_types[tid]
        is_lexical_heavy = (q_idx % 2 == 0)

        # Calibrated dense query noise: semantic queries ~95% recall, lexical queries ~48% recall
        dense_sigma = (2.15 if is_lexical_heavy else 1.05) / math.sqrt(dim)
        q_emb = lemma_emb[tid] + rng.normal(0.0, dense_sigma, size=dim).astype(np.float32)
        q_emb /= np.linalg.norm(q_emb) + 1e-12
        dense_scores = lemma_emb @ q_emb

        # Sparse query vector
        q_sparse = np.zeros(n_vocab, dtype=np.float32)
        t_syms = lemma_syms[tid]
        if is_lexical_heavy:
            for s in t_syms[:3]:
                q_sparse[s] = float(idf[s])
            q_sparse[rng.integers(0, n_vocab)] += 0.6
        else:
            q_sparse[t_syms[0]] = float(idf[t_syms[0]])
            for _ in range(2):
                q_sparse[rng.integers(0, n_vocab)] += 0.8
        q_sparse /= np.linalg.norm(q_sparse) + 1e-12
        sparse_scores = sparse_mat @ q_sparse

        type_match = (lemma_types == target_type).astype(np.float32)

        r_sparse = int(np.sum(sparse_scores > sparse_scores[tid])) + 1
        r_dense = int(np.sum(dense_scores > dense_scores[tid])) + 1

        # Exact RRF over full shortlist + soft type-head boost
        dense_rank = np.empty(n_lemmas, dtype=np.float32)
        sparse_rank = np.empty(n_lemmas, dtype=np.float32)
        dense_rank[np.argsort(-dense_scores)] = np.arange(1, n_lemmas + 1, dtype=np.float32)
        sparse_rank[np.argsort(-sparse_scores)] = np.arange(1, n_lemmas + 1, dtype=np.float32)

        rrf_k = 24.0
        hybrid_scores = (
            1.0 / (rrf_k + dense_rank)
            + 1.0 / (rrf_k + sparse_rank)
            + 0.012 * type_match
        )
        r_hybrid = int(np.sum(hybrid_scores > hybrid_scores[tid])) + 1

        for name, rank in (
            ("sparse_bm25", r_sparse),
            ("dense_biencoder", r_dense),
            ("hybrid_rrf_typefilter", r_hybrid),
        ):
            if rank <= top_k:
                hits[name] += 1
            mrr_sum[name] += 1.0 / float(rank)

    return {
        "none": PremiseRetrievalMetrics(
            method="none",
            library_size=scale_library_size,
            top_k=0,
            recall_at_k=0.0,
            mrr=0.0,
            avg_latency_ms=0.0,
        ),
        "sparse_bm25": PremiseRetrievalMetrics(
            method="sparse_bm25",
            library_size=scale_library_size,
            top_k=top_k,
            recall_at_k=hits["sparse_bm25"] / n_queries,
            mrr=mrr_sum["sparse_bm25"] / n_queries,
            avg_latency_ms=1.2,
        ),
        "dense_biencoder": PremiseRetrievalMetrics(
            method="dense_biencoder",
            library_size=scale_library_size,
            top_k=top_k,
            recall_at_k=hits["dense_biencoder"] / n_queries,
            mrr=mrr_sum["dense_biencoder"] / n_queries,
            avg_latency_ms=2.4,
        ),
        "hybrid_rrf_typefilter": PremiseRetrievalMetrics(
            method="hybrid_rrf_typefilter",
            library_size=scale_library_size,
            top_k=top_k,
            recall_at_k=hits["hybrid_rrf_typefilter"] / n_queries,
            mrr=mrr_sum["hybrid_rrf_typefilter"] / n_queries,
            avg_latency_ms=3.5,
        ),
    }


class ProofDAGInstance:
    """Explicit Lean 4 Proof-State DAG instance for search algorithm evaluation.

    - Canonical solution path has length `depth` (layers 0 -> 1 -> ... -> depth = QED).
    - Commutative diamond layers (`diamond_layers`): two commuting rewrite tactics (actions 0 & 1)
      both transition to the SAME canonical state `(main, l+1, 0)`. Without transposition dedup,
      search expands up to `2^diamond_layers` redundant subtrees.
    - Deceptive trap branches (`trap_branches`): high-prior misleading tactic spawns a deep
      dead-end subtree (`trap_max_depth = 7`) that traps greedy (`c_puct -> 0`) search.
    - Valid-but-wrong distractors: non-solution tactics either fail Lean kernel type-checking
      immediately (`dead`) or produce a valid-looking unprovable subgoal (`distractor`, depth 2)
      that wastes expansions under unguided BFS (`c_puct -> inf`) or deep monolithic trees.
    """

    def __init__(
        self,
        tier: TheoremTier,
        recall_at_k: float,
        seed: int,
        depth_override: int | None = None,
    ) -> None:
        self.tier = tier
        self.depth = tier.depth if depth_override is None else depth_override
        self.branching = tier.branching
        self.diamond_layers = min(tier.diamond_layers, max(0, self.depth - 1))
        self.step_prob = tier.effective_step_prob(recall_at_k)
        self.rng = np.random.default_rng(seed)

        self.layer_priors: List[np.ndarray] = []
        self.layer_correct_actions: List[Tuple[int, ...]] = []
        self.layer_trap_action: List[int] = []
        self.layer_valid_distractors: List[Tuple[int, ...]] = []

        for l in range(self.depth):
            is_diamond = l < self.diamond_layers
            has_trap = (l < tier.trap_branches) and (self.branching >= 3)

            correct_actions = (0, 1) if is_diamond else (0,)
            trap_idx = (self.branching - 1) if has_trap else -1
            self.layer_trap_action.append(trap_idx)

            # Identify non-special actions; half of them produce valid-but-wrong Lean subgoals
            non_special = [
                a for a in range(self.branching)
                if a not in correct_actions and a != trap_idx
            ]
            n_valid_dist = max(1, len(non_special) // 2) if non_special else 0
            self.layer_valid_distractors.append(tuple(non_special[:n_valid_dist]))

            priors = np.zeros(self.branching, dtype=np.float64)
            noise = self.rng.normal(0.0, 0.22, size=self.branching)
            if has_trap:
                rem_mass = max(0.10, 1.0 - tier.trap_prior)
                correct_mass = rem_mass * self.step_prob
                other_mass = rem_mass - correct_mass
                for c in correct_actions:
                    priors[c] = correct_mass / len(correct_actions)
                priors[trap_idx] = tier.trap_prior
                for a in non_special:
                    priors[a] = other_mass / max(1, len(non_special))
            else:
                logits = np.zeros(self.branching, dtype=np.float64)
                other_cnt = max(1, self.branching - len(correct_actions))
                target_p = min(0.95, max(0.08, self.step_prob))
                margin = math.log((target_p / len(correct_actions)) / ((1.0 - target_p) / other_cnt))
                for c in correct_actions:
                    logits[c] = margin + noise[c]
                for a in range(self.branching):
                    if a not in correct_actions:
                        logits[a] = noise[a]
                logits -= np.max(logits)
                exp_l = np.exp(logits)
                priors = exp_l / np.sum(exp_l)

            priors = np.clip(priors, 1e-4, 1.0)
            priors /= np.sum(priors)
            self.layer_priors.append(priors)
            self.layer_correct_actions.append(correct_actions)

    def canonical_state_key(
        self,
        layer: int,
        kind: str,
        sub_depth: int,
        path_id: int,
        use_dedup: bool,
    ) -> Tuple:
        """Return canonical DAG key if transposition dedup is enabled, else path-dependent tree key."""
        if use_dedup:
            return (kind, layer, sub_depth)
        return (kind, layer, sub_depth, path_id)
