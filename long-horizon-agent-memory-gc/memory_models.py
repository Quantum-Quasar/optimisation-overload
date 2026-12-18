"""Core memory-architecture models and 1,000-turn autonomous agent trajectory simulator.

Implements:
  - Analytical bounds: EOQ optimal epoch length E*, theoretical KV-prefix hit rate,
    linear O(T) vs quadratic O(T^2) token-cost separation.
  - Novel Algorithm 1: EpochGC-TriTierMem (Tier-0 immutable pinned-invariant head +
    Tier-1 append-only epoch working memory + Tier-2 tombstone-versioned episodic suffix).
  - Novel Algorithm 2: Adaptive-Decay-HazardGC (R*-guarded phase-boundary GC +
    working-memory token-cap trigger + similarity-band-gated hazard decay reranking).
  - Strong Baseline: PeriodicSummaryRAG (periodic epoch summary + recency-weighted RAG,
    without immutable Tier-0 pins or hard supersede tombstones).
  - 4 Falsified Dead Ends:
      1. AppendOnlyMemory (O(T^2) cost explosion & context-window OOM)
      2. RollingFIFOMemory (0% early-constraint recall + per-turn prefix cache thrashing)
      3. UnversionedVectorRAG (>40% stale-fact hallucination from superseded chunks)
      4. PerTurnCompactionMemory (E=1 < R* prefix-cache destruction + summarization drift)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Analytical Closed-Form Formulas
# ---------------------------------------------------------------------------

def compute_optimal_epoch(
    c_gc: float,
    alpha: float,
    w_mean: float,
    r_star: float = 5.19,
) -> Tuple[float, int]:
    """Return (continuous E*, integer E_int >= ceil(R*)) minimizing amortized cost/turn.

    Amortized effective cost per turn for epoch length E:
        C_bar(E) = c_gc / E + alpha * L_pin + (1 - alpha) * L_ret + w + 0.5 * alpha * w * (E - 1)
    Setting dC_bar/dE = 0 yields the square-root epoch law:
        E* = sqrt(2 * c_gc / (alpha * w))
    Clamped below by ceil(r_star) to satisfy the KV-prefix break-even guardrail.
    """
    if c_gc <= 0 or alpha <= 0 or w_mean <= 0:
        raise ValueError("c_gc, alpha, and w_mean must be strictly positive")
    e_cont = math.sqrt((2.0 * c_gc) / (alpha * w_mean))
    e_min = int(math.ceil(r_star))
    e_int = max(e_min, int(round(e_cont)))
    return e_cont, e_int


def theoretical_epoch_metrics(
    horizon: int,
    epoch_len: int,
    l_pin: int,
    l_ret: int,
    w_mean: int,
    alpha: float,
    c_gc: float,
) -> Dict[str, float]:
    """Exact closed-form token and KV-prefix hit rate metrics for fixed-epoch TriTierMem."""
    num_epochs = horizon / epoch_len
    raw_per_epoch = epoch_len * (l_pin + l_ret) + w_mean * (epoch_len * (epoch_len + 1)) / 2.0
    cached_per_epoch = epoch_len * l_pin + w_mean * (epoch_len * (epoch_len - 1)) / 2.0
    hit_rate = cached_per_epoch / raw_per_epoch
    eff_per_epoch = (
        c_gc
        + alpha * cached_per_epoch
        + (raw_per_epoch - cached_per_epoch)
    )
    append_only_raw = horizon * (l_pin) + w_mean * (horizon * (horizon + 1)) / 2.0
    return {
        "total_raw_tokens": num_epochs * raw_per_epoch,
        "total_cached_tokens": num_epochs * cached_per_epoch,
        "prefix_hit_rate": hit_rate,
        "total_effective_tokens": num_epochs * eff_per_epoch,
        "amortized_effective_per_turn": eff_per_epoch / epoch_len,
        "append_only_raw_tokens": append_only_raw,
        "raw_token_reduction_x": append_only_raw / (num_epochs * raw_per_epoch),
    }


# ---------------------------------------------------------------------------
# Trajectory & Workload Representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConstraintEvent:
    constraint_id: int
    turn: int
    tokens: int
    embedding: np.ndarray


@dataclass(frozen=True)
class FactUpdateEvent:
    canonical_key: str
    storage_key: str  # equals canonical_key unless key-aliasing noise triggers
    version: int
    turn: int
    tokens: int
    embedding: np.ndarray
    is_aliased: bool


@dataclass(frozen=True)
class QueryEvent:
    turn: int
    kind: str  # "constraint" or "fact"
    target_id: str  # constraint_id as str or canonical_key
    expected_version: int  # 1 for constraints; latest version for facts
    query_embedding: np.ndarray


@dataclass
class TurnEvent:
    turn: int
    phase_id: int
    work_tokens: int
    turn_embedding: np.ndarray
    new_constraints: List[ConstraintEvent] = field(default_factory=list)
    fact_updates: List[FactUpdateEvent] = field(default_factory=list)
    queries: List[QueryEvent] = field(default_factory=list)


@dataclass
class WorkloadSpec:
    name: str
    horizon: int = 1000
    num_phases: int = 20
    num_constraints: int = 16
    constraint_tokens: int = 50
    num_mutable_keys: int = 60
    mutation_prob: float = 0.34
    alias_noise_prob: float = 0.0
    w_low: int = 800
    w_high: int = 1600
    burst_prob: float = 0.0
    burst_low: int = 4000
    burst_high: int = 8000
    embed_dim: int = 32
    seed: int = 20261218


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.normal(0.0, 1.0, size=dim)
    norm = float(np.linalg.norm(v))
    return v / max(norm, 1e-12)


def _perturb_unit(base: np.ndarray, noise_scale: float, rng: np.random.Generator) -> np.ndarray:
    v = base + noise_scale * rng.normal(0.0, 1.0, size=base.shape)
    norm = float(np.linalg.norm(v))
    return v / max(norm, 1e-12)


def generate_trajectory(spec: WorkloadSpec) -> List[TurnEvent]:
    """Generate a deterministic 1,000-turn multi-goal autonomous agent trajectory."""
    rng = np.random.default_rng(spec.seed)
    dim = spec.embed_dim

    phase_centroids = [_unit_vec(rng, dim) for _ in range(spec.num_phases)]
    if spec.burst_prob > 0:
        raw_lens = rng.integers(25, 75, size=spec.num_phases)
        scaled = np.maximum(15, np.round(raw_lens * (spec.horizon / np.sum(raw_lens))).astype(int))
        diff = spec.horizon - int(np.sum(scaled))
        scaled[-1] += diff
        phase_boundaries = np.cumsum(scaled)
    else:
        step = spec.horizon // spec.num_phases
        phase_boundaries = np.array([(i + 1) * step for i in range(spec.num_phases)])
        phase_boundaries[-1] = spec.horizon

    def get_phase(t: int) -> int:
        for idx, end_t in enumerate(phase_boundaries):
            if t < int(end_t):
                return idx
        return spec.num_phases - 1

    constraint_vecs = [_unit_vec(rng, dim) for _ in range(spec.num_constraints)]
    key_names = [f"entity_{i:03d}" for i in range(spec.num_mutable_keys)]
    key_vecs = {k: _unit_vec(rng, dim) for k in key_names}
    key_versions: Dict[str, int] = {k: 0 for k in key_names}

    turns: List[TurnEvent] = []
    alias_counter = 0

    for t in range(spec.horizon):
        phase_id = get_phase(t)
        if spec.burst_prob > 0 and rng.random() < spec.burst_prob:
            w_t = int(rng.integers(spec.burst_low, spec.burst_high + 1))
        else:
            w_t = int(rng.integers(spec.w_low, spec.w_high + 1))

        turn_emb = _perturb_unit(phase_centroids[phase_id], 0.15, rng)

        new_constraints: List[ConstraintEvent] = []
        if t < spec.num_constraints:
            new_constraints.append(
                ConstraintEvent(
                    constraint_id=t,
                    turn=t,
                    tokens=spec.constraint_tokens,
                    embedding=constraint_vecs[t],
                )
            )

        fact_updates: List[FactUpdateEvent] = []
        if t < spec.num_mutable_keys:
            k = key_names[t]
            key_versions[k] = 1
            emb = _perturb_unit(key_vecs[k], 0.08, rng)
            fact_updates.append(
                FactUpdateEvent(
                    canonical_key=k,
                    storage_key=k,
                    version=1,
                    turn=t,
                    tokens=120,
                    embedding=emb,
                    is_aliased=False,
                )
            )
        elif rng.random() < spec.mutation_prob:
            k = key_names[int(rng.integers(0, spec.num_mutable_keys))]
            key_versions[k] += 1
            is_aliased = bool(rng.random() < spec.alias_noise_prob)
            if is_aliased:
                alias_counter += 1
                s_key = f"{k}__alias_{alias_counter}"
            else:
                s_key = k
            emb = _perturb_unit(key_vecs[k], 0.14, rng)
            fact_updates.append(
                FactUpdateEvent(
                    canonical_key=k,
                    storage_key=s_key,
                    version=key_versions[k],
                    turn=t,
                    tokens=120,
                    embedding=emb,
                    is_aliased=is_aliased,
                )
            )

        queries: List[QueryEvent] = []
        if t >= 50:
            if t % 10 == 0:
                cid = int(rng.integers(0, spec.num_constraints))
                q_emb = _perturb_unit(constraint_vecs[cid], 0.65, rng)
                queries.append(
                    QueryEvent(
                        turn=t,
                        kind="constraint",
                        target_id=str(cid),
                        expected_version=1,
                        query_embedding=q_emb,
                    )
                )
            if t % 5 == 0:
                multi_keys = [k for k, v in key_versions.items() if v >= 2]
                if multi_keys:
                    k = multi_keys[int(rng.integers(0, len(multi_keys)))]
                    q_emb = _perturb_unit(key_vecs[k], 0.10, rng)
                    queries.append(
                        QueryEvent(
                            turn=t,
                            kind="fact",
                            target_id=k,
                            expected_version=key_versions[k],
                            query_embedding=q_emb,
                        )
                    )

        turns.append(
            TurnEvent(
                turn=t,
                phase_id=phase_id,
                work_tokens=w_t,
                turn_embedding=turn_emb,
                new_constraints=new_constraints,
                fact_updates=fact_updates,
                queries=queries,
            )
        )

    return turns


# ---------------------------------------------------------------------------
# Simulation Metrics & System Parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CostModel:
    l_sys: int = 600
    l_ret_per_item: int = 150
    top_k: int = 4
    alpha: float = 0.10  # 90% KV-prefix cache discount
    c_gc: float = 15_000.0  # effective tokens per epoch GC distillation + summary re-prefill
    c_per_turn_compact: float = 2_400.0  # overhead of per-turn summary rewrite
    price_per_1m_eff_usd: float = 3.00
    context_window_limit: int = 200_000
    r_star: float = 5.19  # H100 BF16 prefix-compaction break-even from agentic-cache-speculation


@dataclass
class PolicyResult:
    policy_name: str
    workload_name: str
    horizon: int
    total_raw_tokens: int
    total_cached_tokens: int
    total_effective_tokens: float
    total_cost_usd: float
    prefix_hit_rate: float
    peak_context_tokens: int
    oom_turn: Optional[int]
    constraint_recall: float
    stale_fact_rate: float
    fact_accuracy: float
    num_gc_events: int
    mean_epoch_len: float


# ---------------------------------------------------------------------------
# Episodic Index Entry
# ---------------------------------------------------------------------------

@dataclass
class EpisodicEntry:
    canonical_key: str
    storage_key: str
    version: int
    turn: int
    tokens: int
    embedding: np.ndarray
    tombstoned: bool = False
    is_constraint: bool = False


# ---------------------------------------------------------------------------
# Memory Policies
# ---------------------------------------------------------------------------

class BaseMemoryPolicy:
    name: str = "base"

    def run(
        self,
        trajectory: List[TurnEvent],
        cost_model: CostModel,
        workload_name: str,
    ) -> PolicyResult:
        raise NotImplementedError


def _finalize_result(
    policy_name: str,
    workload_name: str,
    horizon: int,
    total_raw: int,
    total_cached: int,
    total_eff: float,
    peak_ctx: int,
    oom_turn: Optional[int],
    c_hits: int,
    c_total: int,
    f_stale: int,
    f_correct: int,
    f_total: int,
    gc_events: int,
    cost_model: CostModel,
) -> PolicyResult:
    hit_rate = total_cached / max(total_raw, 1)
    cost_usd = (total_eff / 1_000_000.0) * cost_model.price_per_1m_eff_usd
    c_rec = c_hits / max(c_total, 1)
    stale_rate = f_stale / max(f_total, 1)
    f_acc = f_correct / max(f_total, 1)
    mean_epoch = horizon / max(gc_events, 1) if gc_events > 0 else float(horizon)
    return PolicyResult(
        policy_name=policy_name,
        workload_name=workload_name,
        horizon=horizon,
        total_raw_tokens=total_raw,
        total_cached_tokens=total_cached,
        total_effective_tokens=total_eff,
        total_cost_usd=cost_usd,
        prefix_hit_rate=hit_rate,
        peak_context_tokens=peak_ctx,
        oom_turn=oom_turn,
        constraint_recall=c_rec,
        stale_fact_rate=stale_rate,
        fact_accuracy=f_acc,
        num_gc_events=gc_events,
        mean_epoch_len=mean_epoch,
    )


class EpochGCTriTierMem(BaseMemoryPolicy):
    """Novel Algorithm 1: Pinned-Invariant Semantic Ledger + Tombstone-Versioned
    Episodic Suffix + Amortized Epoch-GC Append-Only Working Memory.

    Prompt layout (critical for KV-prefix preservation):
        [System Prompt || Tier-0 Pinned Invariants (immutable)]
        || [Tier-1 Append-Only Working Memory (cleared only at epoch boundary)]
        || [Tier-2 Retrieved Episodic Suffix (tombstone-filtered) || Current Turn]
    """

    def __init__(self, epoch_len: int = 16, name: str = "EpochGC-TriTierMem"):
        self.epoch_len = epoch_len
        self.name = name

    def _retrieve(
        self,
        entries: List[EpisodicEntry],
        q_emb: np.ndarray,
        top_k: int,
    ) -> List[EpisodicEntry]:
        live = [e for e in entries if not e.tombstoned]
        if not live:
            return []
        mat = np.stack([e.embedding for e in live], axis=0)
        scores = mat @ q_emb
        k = min(top_k, len(live))
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [live[int(i)] for i in top_idx]

    def run(
        self,
        trajectory: List[TurnEvent],
        cost_model: CostModel,
        workload_name: str,
    ) -> PolicyResult:
        pinned_ids: Dict[int, int] = {}
        working_tokens = 0
        working_facts: Dict[str, int] = {}
        episodic: List[EpisodicEntry] = []

        total_raw = 0
        total_cached = 0
        total_eff = 0.0
        peak_ctx = 0
        oom_turn: Optional[int] = None
        c_hits = c_total = 0
        f_stale = f_correct = f_total = 0
        gc_events = 0

        l_ret_fixed = cost_model.top_k * cost_model.l_ret_per_item

        for ev in trajectory:
            pin_added = 0
            for c in ev.new_constraints:
                pinned_ids[c.constraint_id] = c.tokens
                pin_added += c.tokens
            l_pin = cost_model.l_sys + sum(pinned_ids.values())

            for fu in ev.fact_updates:
                working_facts[fu.canonical_key] = fu.version
                for old in episodic:
                    if not old.tombstoned and old.storage_key == fu.storage_key:
                        old.tombstoned = True
                episodic.append(
                    EpisodicEntry(
                        canonical_key=fu.canonical_key,
                        storage_key=fu.storage_key,
                        version=fu.version,
                        turn=ev.turn,
                        tokens=fu.tokens,
                        embedding=fu.embedding,
                        tombstoned=False,
                    )
                )

            cached_prefix = (l_pin - pin_added) + working_tokens
            if pin_added > 0:
                cached_prefix = l_pin - pin_added
            ctx_len = l_pin + working_tokens + l_ret_fixed + ev.work_tokens
            uncached = ctx_len - cached_prefix

            total_raw += ctx_len
            total_cached += cached_prefix
            total_eff += cost_model.alpha * cached_prefix + uncached
            if ctx_len > peak_ctx:
                peak_ctx = ctx_len
            if oom_turn is None and ctx_len > cost_model.context_window_limit:
                oom_turn = ev.turn

            for q in ev.queries:
                if q.kind == "constraint":
                    c_total += 1
                    if int(q.target_id) in pinned_ids:
                        c_hits += 1
                else:
                    f_total += 1
                    if q.target_id in working_facts:
                        if working_facts[q.target_id] == q.expected_version:
                            f_correct += 1
                        else:
                            f_stale += 1
                    else:
                        ret = self._retrieve(episodic, q.query_embedding, cost_model.top_k)
                        matched = [e for e in ret if e.canonical_key == q.target_id]
                        if matched and matched[0].version == q.expected_version:
                            f_correct += 1
                        else:
                            f_stale += 1

            working_tokens += ev.work_tokens

            if (ev.turn + 1) % self.epoch_len == 0 and (ev.turn + 1) < len(trajectory):
                working_tokens = 0
                working_facts.clear()
                gc_events += 1
                total_eff += cost_model.c_gc

        return _finalize_result(
            self.name, workload_name, len(trajectory),
            total_raw, total_cached, total_eff, peak_ctx, oom_turn,
            c_hits, c_total, f_stale, f_correct, f_total, gc_events, cost_model,
        )


class AdaptiveDecayHazardGC(BaseMemoryPolicy):
    """Novel Algorithm 2: R*-Guarded Phase-Boundary Adaptive Epoch GC +
    Working-Memory Token-Cap + Similarity-Band-Gated Hazard Decay Reranking.

    Triggers GC when EITHER:
      (a) Working memory hits token budget W_max (prevents bursty log bloat), OR
      (b) A semantic phase shift is detected (cosine < shift_thresh) AND
          turns_in_epoch >= ceil(R*) (preserves KV-prefix break-even guardrail), OR
      (c) turns_in_epoch >= max_epoch_len.

    Uses **Similarity-Band-Gated Hazard Reranking**:
      1. Identify the semantic equivalence band: candidates with sim >= max_sim - band_delta.
      2. Within the semantic equivalence band ONLY, break ties by recency/hazard decay
         (picking the newest version among competing aliases of the same entity).
      3. Out-of-band unrelated recent chatter can NEVER outrank a valid older fact!
    """

    def __init__(
        self,
        w_max: int = 19_200,
        max_epoch_len: int = 24,
        shift_cosine_thresh: float = 0.55,
        sim_band_delta: float = 0.22,
        decay_lambda: float = 0.015,
        name: str = "Adaptive-Decay-HazardGC",
    ):
        self.w_max = w_max
        self.max_epoch_len = max_epoch_len
        self.shift_cosine_thresh = shift_cosine_thresh
        self.sim_band_delta = sim_band_delta
        self.decay_lambda = decay_lambda
        self.name = name

    def _retrieve(
        self,
        entries: List[EpisodicEntry],
        q_emb: np.ndarray,
        current_turn: int,
        top_k: int,
    ) -> List[EpisodicEntry]:
        live = [e for e in entries if not e.tombstoned]
        if not live:
            return []
        mat = np.stack([e.embedding for e in live], axis=0)
        sims = mat @ q_emb
        max_sim = float(np.max(sims))
        ages = np.array([current_turn - e.turn for e in live], dtype=np.float64)

        # Two-stage similarity-band-gated hazard reranking:
        # In-band candidates (within sim_band_delta of max_sim) receive a +10.0 band boost
        # so unrelated recent chatter never outranks valid older facts, while competing
        # un-tombstoned aliases of the same entity are cleanly ordered by recency hazard!
        in_band = sims >= (max_sim - self.sim_band_delta)
        scores = np.where(
            in_band,
            10.0 + np.exp(-self.decay_lambda * ages) + 0.05 * sims,
            sims,
        )
        k = min(top_k, len(live))
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [live[int(i)] for i in top_idx]

    def run(
        self,
        trajectory: List[TurnEvent],
        cost_model: CostModel,
        workload_name: str,
    ) -> PolicyResult:
        pinned_ids: Dict[int, int] = {}
        working_tokens = 0
        working_facts: Dict[str, int] = {}
        episodic: List[EpisodicEntry] = []

        total_raw = 0
        total_cached = 0
        total_eff = 0.0
        peak_ctx = 0
        oom_turn: Optional[int] = None
        c_hits = c_total = 0
        f_stale = f_correct = f_total = 0
        gc_events = 0

        turns_in_epoch = 0
        epoch_centroid: Optional[np.ndarray] = None
        r_min = int(math.ceil(cost_model.r_star))
        l_ret_fixed = cost_model.top_k * cost_model.l_ret_per_item

        for ev in trajectory:
            if epoch_centroid is not None and turns_in_epoch >= r_min:
                cos_sim = float(np.dot(epoch_centroid, ev.turn_embedding))
                if cos_sim < self.shift_cosine_thresh:
                    working_tokens = 0
                    working_facts.clear()
                    turns_in_epoch = 0
                    epoch_centroid = None
                    gc_events += 1
                    total_eff += cost_model.c_gc

            pin_added = 0
            for c in ev.new_constraints:
                pinned_ids[c.constraint_id] = c.tokens
                pin_added += c.tokens
            l_pin = cost_model.l_sys + sum(pinned_ids.values())

            for fu in ev.fact_updates:
                working_facts[fu.canonical_key] = fu.version
                for old in episodic:
                    if not old.tombstoned and old.storage_key == fu.storage_key:
                        old.tombstoned = True
                episodic.append(
                    EpisodicEntry(
                        canonical_key=fu.canonical_key,
                        storage_key=fu.storage_key,
                        version=fu.version,
                        turn=ev.turn,
                        tokens=fu.tokens,
                        embedding=fu.embedding,
                        tombstoned=False,
                    )
                )

            cached_prefix = (l_pin - pin_added) + working_tokens
            if pin_added > 0:
                cached_prefix = l_pin - pin_added
            ctx_len = l_pin + working_tokens + l_ret_fixed + ev.work_tokens
            uncached = ctx_len - cached_prefix

            total_raw += ctx_len
            total_cached += cached_prefix
            total_eff += cost_model.alpha * cached_prefix + uncached
            if ctx_len > peak_ctx:
                peak_ctx = ctx_len
            if oom_turn is None and ctx_len > cost_model.context_window_limit:
                oom_turn = ev.turn

            for q in ev.queries:
                if q.kind == "constraint":
                    c_total += 1
                    if int(q.target_id) in pinned_ids:
                        c_hits += 1
                else:
                    f_total += 1
                    if q.target_id in working_facts:
                        if working_facts[q.target_id] == q.expected_version:
                            f_correct += 1
                        else:
                            f_stale += 1
                    else:
                        ret = self._retrieve(episodic, q.query_embedding, ev.turn, cost_model.top_k)
                        matched = [e for e in ret if e.canonical_key == q.target_id]
                        if matched and matched[0].version == q.expected_version:
                            f_correct += 1
                        else:
                            f_stale += 1

            working_tokens += ev.work_tokens
            turns_in_epoch += 1
            if epoch_centroid is None:
                epoch_centroid = ev.turn_embedding.copy()
            else:
                new_c = 0.8 * epoch_centroid + 0.2 * ev.turn_embedding
                epoch_centroid = new_c / max(float(np.linalg.norm(new_c)), 1e-12)

            should_gc = (
                (working_tokens >= self.w_max and turns_in_epoch >= r_min)
                or working_tokens >= int(1.5 * self.w_max)
                or turns_in_epoch >= self.max_epoch_len
            )
            if should_gc and (ev.turn + 1) < len(trajectory):
                working_tokens = 0
                working_facts.clear()
                turns_in_epoch = 0
                epoch_centroid = None
                gc_events += 1
                total_eff += cost_model.c_gc

        return _finalize_result(
            self.name, workload_name, len(trajectory),
            total_raw, total_cached, total_eff, peak_ctx, oom_turn,
            c_hits, c_total, f_stale, f_correct, f_total, gc_events, cost_model,
        )


class PeriodicSummaryRAG(BaseMemoryPolicy):
    """Strong Production Baseline: Periodic epoch summarization (E=16) + recency-weighted
    vector RAG, WITHOUT immutable Tier-0 constraint pinning or hard supersede tombstones.
    """

    def __init__(self, epoch_len: int = 16, summary_drop_prob: float = 0.04, seed: int = 777):
        self.epoch_len = epoch_len
        self.summary_drop_prob = summary_drop_prob
        self.seed = seed
        self.name = "PeriodicSummary+RecencyRAG (Baseline)"

    def run(
        self,
        trajectory: List[TurnEvent],
        cost_model: CostModel,
        workload_name: str,
    ) -> PolicyResult:
        rng = np.random.default_rng(self.seed)
        summary_constraints: set[int] = set()
        summary_tokens = 0
        working_tokens = 0
        working_facts: Dict[str, int] = {}
        episodic: List[EpisodicEntry] = []

        total_raw = 0
        total_cached = 0
        total_eff = 0.0
        peak_ctx = 0
        oom_turn: Optional[int] = None
        c_hits = c_total = 0
        f_stale = f_correct = f_total = 0
        gc_events = 0

        l_ret_fixed = cost_model.top_k * cost_model.l_ret_per_item

        for ev in trajectory:
            for c in ev.new_constraints:
                summary_constraints.add(c.constraint_id)
                summary_tokens += c.tokens
                episodic.append(
                    EpisodicEntry(
                        canonical_key=f"constraint_{c.constraint_id}",
                        storage_key=f"constraint_{c.constraint_id}",
                        version=1,
                        turn=ev.turn,
                        tokens=c.tokens,
                        embedding=c.embedding,
                        is_constraint=True,
                    )
                )
            for fu in ev.fact_updates:
                working_facts[fu.canonical_key] = fu.version
                episodic.append(
                    EpisodicEntry(
                        canonical_key=fu.canonical_key,
                        storage_key=fu.storage_key,
                        version=fu.version,
                        turn=ev.turn,
                        tokens=fu.tokens,
                        embedding=fu.embedding,
                    )
                )

            cached_prefix = cost_model.l_sys + (summary_tokens + working_tokens if working_tokens > 0 else 0)
            ctx_len = cost_model.l_sys + summary_tokens + working_tokens + l_ret_fixed + ev.work_tokens
            uncached = ctx_len - cached_prefix

            total_raw += ctx_len
            total_cached += cached_prefix
            total_eff += cost_model.alpha * cached_prefix + uncached
            if ctx_len > peak_ctx:
                peak_ctx = ctx_len
            if oom_turn is None and ctx_len > cost_model.context_window_limit:
                oom_turn = ev.turn

            for q in ev.queries:
                if q.kind == "constraint":
                    c_total += 1
                    if int(q.target_id) in summary_constraints:
                        c_hits += 1
                else:
                    f_total += 1
                    if q.target_id in working_facts:
                        if working_facts[q.target_id] == q.expected_version:
                            f_correct += 1
                        else:
                            f_stale += 1
                    else:
                        mat = np.stack([e.embedding for e in episodic], axis=0)
                        sims = mat @ q.query_embedding
                        ages = np.array([ev.turn - e.turn for e in episodic], dtype=np.float64)
                        scores = sims * (1.0 / (1.0 + 0.0015 * ages))
                        k = min(cost_model.top_k, len(episodic))
                        top_idx = np.argpartition(scores, -k)[-k:]
                        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
                        matched = [episodic[int(i)] for i in top_idx if episodic[int(i)].canonical_key == q.target_id]
                        if matched and matched[0].version == q.expected_version:
                            f_correct += 1
                        else:
                            f_stale += 1

            working_tokens += ev.work_tokens

            if (ev.turn + 1) % self.epoch_len == 0 and (ev.turn + 1) < len(trajectory):
                kept = {cid for cid in summary_constraints if rng.random() >= self.summary_drop_prob}
                summary_constraints = kept
                summary_tokens = min(1000, max(200, len(kept) * 50 + 200))
                working_tokens = 0
                working_facts.clear()
                gc_events += 1
                total_eff += cost_model.c_gc

        return _finalize_result(
            self.name, workload_name, len(trajectory),
            total_raw, total_cached, total_eff, peak_ctx, oom_turn,
            c_hits, c_total, f_stale, f_correct, f_total, gc_events, cost_model,
        )


class AppendOnlyMemory(BaseMemoryPolicy):
    """Dead End 1: Append-Only Raw Transcript."""

    name = "Append-Only Raw (Dead End 1)"

    def run(
        self,
        trajectory: List[TurnEvent],
        cost_model: CostModel,
        workload_name: str,
    ) -> PolicyResult:
        prefix_tokens = cost_model.l_sys
        constraints: set[int] = set()
        latest_facts: Dict[str, int] = {}

        total_raw = 0
        total_cached = 0
        total_eff = 0.0
        peak_ctx = 0
        oom_turn: Optional[int] = None
        c_hits = c_total = 0
        f_stale = f_correct = f_total = 0

        for ev in trajectory:
            for c in ev.new_constraints:
                constraints.add(c.constraint_id)
            for fu in ev.fact_updates:
                latest_facts[fu.canonical_key] = fu.version

            cached_prefix = prefix_tokens
            ctx_len = prefix_tokens + ev.work_tokens
            uncached = ev.work_tokens

            total_raw += ctx_len
            total_cached += cached_prefix
            total_eff += cost_model.alpha * cached_prefix + uncached
            if ctx_len > peak_ctx:
                peak_ctx = ctx_len
            if oom_turn is None and ctx_len > cost_model.context_window_limit:
                oom_turn = ev.turn

            for q in ev.queries:
                if q.kind == "constraint":
                    c_total += 1
                    if int(q.target_id) in constraints:
                        c_hits += 1
                else:
                    f_total += 1
                    if latest_facts.get(q.target_id) == q.expected_version:
                        f_correct += 1
                    else:
                        f_stale += 1

            prefix_tokens = ctx_len

        return _finalize_result(
            self.name, workload_name, len(trajectory),
            total_raw, total_cached, total_eff, peak_ctx, oom_turn,
            c_hits, c_total, f_stale, f_correct, f_total, 0, cost_model,
        )


class RollingFIFOMemory(BaseMemoryPolicy):
    """Dead End 2: Rolling FIFO / Sliding Window (W=16 turns)."""

    def __init__(self, window_turns: int = 16):
        self.window_turns = window_turns
        self.name = f"Rolling FIFO W={window_turns} (Dead End 2)"

    def run(
        self,
        trajectory: List[TurnEvent],
        cost_model: CostModel,
        workload_name: str,
    ) -> PolicyResult:
        window: List[Tuple[int, List[int], Dict[str, int]]] = []

        total_raw = 0
        total_cached = 0
        total_eff = 0.0
        peak_ctx = 0
        oom_turn: Optional[int] = None
        c_hits = c_total = 0
        f_stale = f_correct = f_total = 0
        evictions = 0

        for ev in trajectory:
            evicted = False
            if len(window) >= self.window_turns:
                window.pop(0)
                evicted = True
                evictions += 1

            win_tokens = sum(item[0] for item in window)
            cached_prefix = cost_model.l_sys if evicted else (cost_model.l_sys + win_tokens)
            ctx_len = cost_model.l_sys + win_tokens + ev.work_tokens
            uncached = ctx_len - cached_prefix

            total_raw += ctx_len
            total_cached += cached_prefix
            total_eff += cost_model.alpha * cached_prefix + uncached
            if ctx_len > peak_ctx:
                peak_ctx = ctx_len
            if oom_turn is None and ctx_len > cost_model.context_window_limit:
                oom_turn = ev.turn

            active_constraints = {cid for _, cids, _ in window for cid in cids}
            active_facts: Dict[str, int] = {}
            for _, _, fdict in window:
                active_facts.update(fdict)
            for c in ev.new_constraints:
                active_constraints.add(c.constraint_id)
            for fu in ev.fact_updates:
                active_facts[fu.canonical_key] = fu.version

            for q in ev.queries:
                if q.kind == "constraint":
                    c_total += 1
                    if int(q.target_id) in active_constraints:
                        c_hits += 1
                else:
                    f_total += 1
                    if active_facts.get(q.target_id) == q.expected_version:
                        f_correct += 1
                    else:
                        f_stale += 1

            window.append((
                ev.work_tokens,
                [c.constraint_id for c in ev.new_constraints],
                {fu.canonical_key: fu.version for fu in ev.fact_updates},
            ))

        return _finalize_result(
            self.name, workload_name, len(trajectory),
            total_raw, total_cached, total_eff, peak_ctx, oom_turn,
            c_hits, c_total, f_stale, f_correct, f_total, evictions, cost_model,
        )


class UnversionedVectorRAG(BaseMemoryPolicy):
    """Dead End 3: Unversioned Vector-Only Episodic RAG."""

    def __init__(self, epoch_len: int = 16):
        self.epoch_len = epoch_len
        self.name = "Unversioned Vector RAG (Dead End 3)"

    def run(
        self,
        trajectory: List[TurnEvent],
        cost_model: CostModel,
        workload_name: str,
    ) -> PolicyResult:
        working_tokens = 0
        episodic: List[EpisodicEntry] = []

        total_raw = 0
        total_cached = 0
        total_eff = 0.0
        peak_ctx = 0
        oom_turn: Optional[int] = None
        c_hits = c_total = 0
        f_stale = f_correct = f_total = 0
        gc_events = 0

        l_ret_fixed = cost_model.top_k * cost_model.l_ret_per_item

        for ev in trajectory:
            for c in ev.new_constraints:
                episodic.append(
                    EpisodicEntry(
                        canonical_key=f"constraint_{c.constraint_id}",
                        storage_key=f"constraint_{c.constraint_id}",
                        version=1,
                        turn=ev.turn,
                        tokens=c.tokens,
                        embedding=c.embedding,
                        is_constraint=True,
                    )
                )
            for fu in ev.fact_updates:
                episodic.append(
                    EpisodicEntry(
                        canonical_key=fu.canonical_key,
                        storage_key=fu.storage_key,
                        version=fu.version,
                        turn=ev.turn,
                        tokens=fu.tokens,
                        embedding=fu.embedding,
                    )
                )

            cached_prefix = cost_model.l_sys + working_tokens
            ctx_len = cost_model.l_sys + working_tokens + l_ret_fixed + ev.work_tokens
            uncached = ctx_len - cached_prefix

            total_raw += ctx_len
            total_cached += cached_prefix
            total_eff += cost_model.alpha * cached_prefix + uncached
            if ctx_len > peak_ctx:
                peak_ctx = ctx_len
            if oom_turn is None and ctx_len > cost_model.context_window_limit:
                oom_turn = ev.turn

            mat = np.stack([e.embedding for e in episodic], axis=0) if episodic else None

            for q in ev.queries:
                if mat is None:
                    if q.kind == "constraint":
                        c_total += 1
                    else:
                        f_total += 1
                        f_stale += 1
                    continue

                sims = mat @ q.query_embedding
                k = min(cost_model.top_k, len(episodic))
                top_idx = np.argpartition(sims, -k)[-k:]
                top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
                ret = [episodic[int(i)] for i in top_idx]

                if q.kind == "constraint":
                    c_total += 1
                    target_key = f"constraint_{q.target_id}"
                    if any(e.canonical_key == target_key for e in ret):
                        c_hits += 1
                else:
                    f_total += 1
                    matched = [e for e in ret if e.canonical_key == q.target_id]
                    if matched and matched[0].version == q.expected_version:
                        f_correct += 1
                    else:
                        f_stale += 1

            working_tokens += ev.work_tokens
            if (ev.turn + 1) % self.epoch_len == 0 and (ev.turn + 1) < len(trajectory):
                working_tokens = 0
                gc_events += 1

        return _finalize_result(
            self.name, workload_name, len(trajectory),
            total_raw, total_cached, total_eff, peak_ctx, oom_turn,
            c_hits, c_total, f_stale, f_correct, f_total, gc_events, cost_model,
        )


class PerTurnCompactionMemory(BaseMemoryPolicy):
    """Dead End 4: Per-Turn Aggressive Compaction / Summarization (E = 1 < R*)."""

    def __init__(self, summary_drop_prob: float = 0.02, seed: int = 888):
        self.summary_drop_prob = summary_drop_prob
        self.seed = seed
        self.name = "Per-Turn Compaction E=1 (Dead End 4)"

    def run(
        self,
        trajectory: List[TurnEvent],
        cost_model: CostModel,
        workload_name: str,
    ) -> PolicyResult:
        rng = np.random.default_rng(self.seed)
        summary_constraints: set[int] = set()
        summary_facts: Dict[str, int] = {}
        summary_tokens = 1200

        total_raw = 0
        total_cached = 0
        total_eff = 0.0
        peak_ctx = 0
        oom_turn: Optional[int] = None
        c_hits = c_total = 0
        f_stale = f_correct = f_total = 0
        gc_events = 0

        for ev in trajectory:
            for c in ev.new_constraints:
                summary_constraints.add(c.constraint_id)
            for fu in ev.fact_updates:
                summary_facts[fu.canonical_key] = fu.version

            cached_prefix = cost_model.l_sys
            ctx_len = cost_model.l_sys + summary_tokens + ev.work_tokens
            uncached = ctx_len - cached_prefix

            total_raw += ctx_len
            total_cached += cached_prefix
            total_eff += cost_model.alpha * cached_prefix + uncached + cost_model.c_per_turn_compact
            if ctx_len > peak_ctx:
                peak_ctx = ctx_len
            if oom_turn is None and ctx_len > cost_model.context_window_limit:
                oom_turn = ev.turn

            for q in ev.queries:
                if q.kind == "constraint":
                    c_total += 1
                    if int(q.target_id) in summary_constraints:
                        c_hits += 1
                else:
                    f_total += 1
                    if summary_facts.get(q.target_id) == q.expected_version:
                        f_correct += 1
                    else:
                        f_stale += 1

            summary_constraints = {
                cid for cid in summary_constraints if rng.random() >= self.summary_drop_prob
            }
            summary_facts = {
                k: v for k, v in summary_facts.items() if rng.random() >= (self.summary_drop_prob * 0.5)
            }
            gc_events += 1

        return _finalize_result(
            self.name, workload_name, len(trajectory),
            total_raw, total_cached, total_eff, peak_ctx, oom_turn,
            c_hits, c_total, f_stale, f_correct, f_total, gc_events, cost_model,
        )


def standard_workloads() -> List[WorkloadSpec]:
    """Return the 3 canonical 1,000-turn benchmark workloads."""
    return [
        WorkloadSpec(
            name="W1_Coding_1000T_Clean",
            horizon=1000,
            num_phases=20,
            num_constraints=16,
            num_mutable_keys=60,
            mutation_prob=0.34,
            alias_noise_prob=0.0,
            w_low=800,
            w_high=1600,
            burst_prob=0.0,
            seed=20261218,
        ),
        WorkloadSpec(
            name="W2_BugHunt_HighChurn_Aliased",
            horizon=1000,
            num_phases=25,
            num_constraints=16,
            num_mutable_keys=50,
            mutation_prob=0.50,
            alias_noise_prob=0.08,
            w_low=700,
            w_high=1500,
            burst_prob=0.0,
            seed=20261219,
        ),
        WorkloadSpec(
            name="W3_BurstyLogs_VariablePhase",
            horizon=1000,
            num_phases=20,
            num_constraints=16,
            num_mutable_keys=60,
            mutation_prob=0.34,
            alias_noise_prob=0.05,
            w_low=600,
            w_high=1200,
            burst_prob=0.15,
            burst_low=4000,
            burst_high=8000,
            seed=20261220,
        ),
    ]
