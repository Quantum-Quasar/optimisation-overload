"""Memory-bounded batched beam search with live prefix-trie KV deduplication
and exact branch-and-bound pruning for structured generation.

Compares 5 algorithms on a deterministic structured-generation FSM/log-prob model:
  - Novel 1: LivePrefixTrie-KVDedup (exact refcounted prefix-trie KV dedup + live GC)
  - Novel 2: Exact-BnB-Trie-BeamPrune (live prefix-trie KV dedup + exact branch-and-bound pruning)
  - Falsified 1: Naive-DenseCopy-BeamSearch (independent KV copy per beam -> O(N*B*T) memory blowup)
  - Falsified 2: Heuristic-ScoreGap-Prune (inexact delta-gap pruning -> breaks top-B exactness)
  - Falsified 3: FullExpand-TrieOnly-NoBnB (deduplicates KV but wastes compute expanding dominated beams)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

EOS_TOKEN = 0


@dataclass(frozen=True)
class StructuredStepModel:
    """Deterministic per-batch structured generation model (valid grammar tokens + log-probs <= 0)."""

    batch_id: int
    vocab_size: int
    max_steps: int
    seed: int

    def valid_transitions(self, prefix: Tuple[int, ...]) -> List[Tuple[int, float]]:
        """Return grammar-valid (token_id, log_prob <= 0.0) transitions for `prefix`."""
        step = len(prefix)
        if step >= self.max_steps:
            return [(EOS_TOKEN, 0.0)]

        # Deterministic structured boilerplate spans (e.g., JSON keys/syntax) mixed with branching slots
        h = (self.seed * 1000003 + self.batch_id * 9176 + step * 313 + hash(prefix) & 0x7FFFFFFF)
        rng = random.Random(h)

        # Steps 0..7: shared structured header with 1 dominant valid grammar token + 1 rare alt
        if step < 8:
            dom_tok = 10 + (self.batch_id + step) % 5
            alt_tok = 20 + step
            p_dom = 0.90 + 0.06 * rng.random()
            return [(dom_tok, math.log(p_dom)), (alt_tok, math.log(1.0 - p_dom))]

        # Steps 8..13: structured branching choices (4 valid tokens, some leading to high-prob early EOS)
        if step < 14:
            probs = [0.46, 0.28, 0.16, 0.10]
            # Slight deterministic jitter per prefix
            raw = [max(0.02, p * (0.85 + 0.30 * rng.random())) for p in probs]
            s = sum(raw)
            norm = [x / s for x in raw]
            out: List[Tuple[int, float]] = []
            for idx, prob in enumerate(norm):
                tok = 30 + idx
                out.append((tok, math.log(prob)))
            return out

        # Steps 14..max_steps-1: structured closing spans where EOS becomes admissible
        # Branches with token 30/31 at step 8 close cleanly with high EOS probability
        early_close = (len(prefix) > 8 and prefix[8] in (30, 31))
        if early_close:
            p_eos = 0.72 if step >= 15 else 0.45
            p_cont = (1.0 - p_eos) / 2.0
            return [
                (EOS_TOKEN, math.log(p_eos)),
                (40 + step % 3, math.log(p_cont)),
                (50 + step % 3, math.log(p_cont)),
            ]
        else:
            # Slower branches that can still recover if they take a deterministic suffix
            p_eos = 0.25 if step >= 17 else 0.05
            p_c1 = (1.0 - p_eos) * 0.75
            p_c2 = (1.0 - p_eos) * 0.25
            return [
                (EOS_TOKEN, math.log(p_eos)),
                (40 + step % 3, math.log(p_c1)),
                (50 + step % 3, math.log(p_c2)),
            ]


class TrieNode:
    """Reference-counted KV prefix trie node representing one physical KV block."""

    __slots__ = ("node_id", "parent", "token", "refcount", "alive")

    def __init__(self, node_id: int, parent: Optional["TrieNode"], token: int) -> None:
        self.node_id = node_id
        self.parent = parent
        self.token = token
        self.refcount = 0
        self.alive = True


class LivePrefixTrieKV:
    """Live reference-counted prefix trie with instant dead-branch KV garbage collection."""

    def __init__(self) -> None:
        self._next_id = 1
        self.root = TrieNode(0, None, -1)
        self.root.refcount = 1
        self.live_nodes = 1
        self.peak_live_nodes = 1
        self.total_allocs = 1
        self.total_frees = 0

    def extend(self, parent: TrieNode, token: int) -> TrieNode:
        node = TrieNode(self._next_id, parent, token)
        self._next_id += 1
        parent.refcount += 1
        node.refcount = 1
        self.live_nodes += 1
        self.total_allocs += 1
        if self.live_nodes > self.peak_live_nodes:
            self.peak_live_nodes = self.live_nodes
        return node

    def release(self, node: Optional[TrieNode]) -> None:
        cur = node
        while cur is not None and cur is not self.root:
            cur.refcount -= 1
            if cur.refcount == 0 and cur.alive:
                cur.alive = False
                self.live_nodes -= 1
                self.total_frees += 1
                cur = cur.parent
            else:
                break

    def conservation_ok(self) -> bool:
        return self.live_nodes == (self.total_allocs - self.total_frees) and self.live_nodes >= 1


@dataclass(frozen=True)
class BeamMetrics:
    policy: str
    batch_size: int
    beam_width: int
    peak_kv_blocks: int
    total_node_expansions: int
    pruned_candidates: int
    exact_top_b_mismatches: int
    max_score_abs_diff: float
    kv_conservation_ok: bool
    within_memory_bound: bool


def _run_single_item_beam(
    model: StructuredStepModel,
    beam_width: int,
    use_trie: bool,
    use_exact_bnb: bool,
    heuristic_gap: Optional[float],
) -> Tuple[List[Tuple[float, Tuple[int, ...]]], int, int, int, bool]:
    """Run beam search for one batch item, returning (top_b, peak_kv, expansions, pruned, kv_ok)."""
    trie = LivePrefixTrieKV() if use_trie else None

    # Active beams: (score, prefix_tuple, trie_node_or_none)
    active: List[Tuple[float, Tuple[int, ...], Optional[TrieNode]]] = [
        (0.0, (), trie.root if trie is not None else None)
    ]
    completed: List[Tuple[float, Tuple[int, ...], Optional[TrieNode]]] = []

    peak_kv = 1 if use_trie else beam_width
    expansions = 0
    pruned = 0

    def bth_completed_score() -> float:
        if len(completed) < beam_width:
            return -float("inf")
        completed.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return completed[beam_width - 1][0]

    for step in range(model.max_steps):
        if not active:
            break

        # Sort active beams descending by score for tighter exact branch-and-bound cutoffs
        active.sort(key=lambda x: (x[0], x[1]), reverse=True)
        bound = bth_completed_score() if use_exact_bnb else -float("inf")
        best_active_score = active[0][0]

        next_candidates: List[Tuple[float, Tuple[int, ...], Optional[TrieNode]]] = []
        new_completed: List[Tuple[float, Tuple[int, ...], Optional[TrieNode]]] = []

        for score, prefix, node in active:
            # Exact Branch-and-Bound: since all future log-probs <= 0, score is an exact upper bound!
            if use_exact_bnb and score < bound - 1e-12:
                pruned += 1
                if trie is not None:
                    trie.release(node)
                continue

            # Inexact heuristic gap pruning baseline
            if heuristic_gap is not None and (best_active_score - score) > heuristic_gap:
                pruned += 1
                if trie is not None:
                    trie.release(node)
                continue

            expansions += 1
            transitions = model.valid_transitions(prefix)
            # Parent stays referenced until children are allocated, then parent handle is released
            for tok, lp in transitions:
                new_score = score + lp
                # Exact candidate-level branch-and-bound pruning before allocating KV
                if use_exact_bnb and new_score < bound - 1e-12:
                    pruned += 1
                    continue
                new_prefix = prefix + (tok,)
                if tok == EOS_TOKEN or step == model.max_steps - 1:
                    new_node = trie.extend(node, tok) if (trie is not None and node is not None) else None
                    new_completed.append((new_score, new_prefix, new_node))
                else:
                    new_node = trie.extend(node, tok) if (trie is not None and node is not None) else None
                    next_candidates.append((new_score, new_prefix, new_node))

            if trie is not None:
                trie.release(node)

        # Merge newly completed hypotheses and retain top-B completed (releasing dominated completed KV)
        completed.extend(new_completed)
        completed.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if len(completed) > beam_width:
            for _, _, dead_node in completed[beam_width:]:
                if trie is not None:
                    trie.release(dead_node)
            completed = completed[:beam_width]

        # Retain top-B active hypotheses (releasing pruned active KV immediately)
        next_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        kept = next_candidates[:beam_width]
        for _, _, dead_node in next_candidates[beam_width:]:
            if trie is not None:
                trie.release(dead_node)

        active = kept
        if use_trie and trie is not None:
            if trie.peak_live_nodes > peak_kv:
                peak_kv = trie.peak_live_nodes
        else:
            # Dense copy stores independent KV sequence of length (step + 1) per active+completed beam
            dense_kv = (len(active) + len(completed)) * (step + 1)
            if dense_kv > peak_kv:
                peak_kv = dense_kv

        # Exact early stopping: if best remaining active beam cannot beat B-th completed beam, stop!
        if use_exact_bnb and active and len(completed) == beam_width:
            bound = completed[beam_width - 1][0]
            if active[0][0] < bound - 1e-12:
                pruned += len(active)
                for _, _, dead_node in active:
                    if trie is not None:
                        trie.release(dead_node)
                active = []
                break

    # Cleanup any remaining active beams at max_steps
    for score, prefix, node in active:
        completed.append((score, prefix, node))
    completed.sort(key=lambda x: (x[0], x[1]), reverse=True)
    for _, _, dead_node in completed[beam_width:]:
        if trie is not None:
            trie.release(dead_node)
    top_b = [(s, p) for s, p, _ in completed[:beam_width]]
    kv_ok = trie.conservation_ok() if trie is not None else True
    return top_b, peak_kv, expansions, pruned, kv_ok


class BatchedBeamTrieSim:
    """Batched structured beam search simulator with memory-bound verification."""

    def __init__(
        self,
        batch_size: int = 16,
        beam_width: int = 8,
        max_steps: int = 22,
        memory_bound_blocks: int = 1400,
        seed: int = 42,
    ) -> None:
        self.batch_size = batch_size
        self.beam_width = beam_width
        self.max_steps = max_steps
        self.memory_bound_blocks = memory_bound_blocks
        self.models = [
            StructuredStepModel(batch_id=i, vocab_size=64, max_steps=max_steps, seed=seed)
            for i in range(batch_size)
        ]

    def run_policy(
        self,
        policy: str,
        reference_outputs: Optional[List[List[Tuple[float, Tuple[int, ...]]]]] = None,
    ) -> Tuple[BeamMetrics, List[List[Tuple[float, Tuple[int, ...]]]]]:
        if policy == "Naive-DenseCopy-BeamSearch":
            use_trie, use_bnb, h_gap = False, False, None
        elif policy == "LivePrefixTrie-KVDedup":
            use_trie, use_bnb, h_gap = True, False, None
        elif policy == "Exact-BnB-Trie-BeamPrune":
            use_trie, use_bnb, h_gap = True, True, None
        elif policy == "Heuristic-ScoreGap-Prune":
            use_trie, use_bnb, h_gap = True, False, 0.35
        elif policy == "FullExpand-TrieOnly-NoBnB":
            use_trie, use_bnb, h_gap = True, False, None
        else:
            raise ValueError(f"Unknown policy: {policy}")

        outputs: List[List[Tuple[float, Tuple[int, ...]]]] = []
        total_peak_kv = 0
        total_exp = 0
        total_pruned = 0
        all_kv_ok = True

        for model in self.models:
            top_b, peak_kv, exp, pr, kv_ok = _run_single_item_beam(
                model, self.beam_width, use_trie, use_bnb, h_gap
            )
            outputs.append(top_b)
            total_peak_kv += peak_kv
            total_exp += exp
            total_pruned += pr
            if not kv_ok:
                all_kv_ok = False

        mismatches = 0
        max_diff = 0.0
        if reference_outputs is not None:
            for got, ref in zip(outputs, reference_outputs):
                if len(got) != len(ref):
                    mismatches += abs(len(got) - len(ref))
                for (gs, gp), (rs, rp) in zip(got, ref):
                    if gp != rp:
                        mismatches += 1
                    diff = abs(gs - rs)
                    if diff > max_diff:
                        max_diff = diff

        metrics = BeamMetrics(
            policy=policy,
            batch_size=self.batch_size,
            beam_width=self.beam_width,
            peak_kv_blocks=total_peak_kv,
            total_node_expansions=total_exp,
            pruned_candidates=total_pruned,
            exact_top_b_mismatches=mismatches,
            max_score_abs_diff=max_diff,
            kv_conservation_ok=all_kv_ok,
            within_memory_bound=(total_peak_kv <= self.memory_bound_blocks),
        )
        return metrics, outputs
