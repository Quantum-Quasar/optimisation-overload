"""Deterministic workload trace generators: Short-Chat, Agentic Tree-Search, and 128K RAG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np


@dataclass
class TraceSequence:
    seq_id: int
    tokens: List[int]
    shared_prefix_len: int
    keep_mask: np.ndarray  # int8 mask of length len(tokens) for Quest/NSA sparse eviction


@dataclass
class WorkloadTrace:
    name: str
    description: str
    sequences: List[TraceSequence]
    prefix_branch_weight: float
    sparse_eviction_target_pct: float

    @property
    def lengths(self) -> List[int]:
        return [len(s.tokens) for s in self.sequences]

    @property
    def mean_length(self) -> float:
        return float(np.mean(self.lengths))

    @property
    def keep_masks(self) -> Dict[int, np.ndarray]:
        return {s.seq_id: s.keep_mask for s in self.sequences}


def _make_sparse_block_mask(
    length: int,
    keep_ratio: float,
    sparse_granularity: int,
    rng: np.random.Generator,
    shared_salient_slabs: Optional[np.ndarray] = None,
    shared_prefix_len: int = 0,
) -> np.ndarray:
    """Create a realistic Quest/NSA block-sparse keep mask (sink + recent window + salient + query-specific 8-tok slabs)."""
    if keep_ratio >= 0.999:
        return np.ones(length, dtype=np.int8)
    mask = np.zeros(length, dtype=np.int8)
    sink = min(16, length)
    recent = min(64, length)
    mask[:sink] = 1
    mask[max(0, length - recent):] = 1

    # Apply shared salient corpus slabs (e.g., document headings/key facts kept across queries)
    if shared_salient_slabs is not None and shared_prefix_len > 0:
        for idx in shared_salient_slabs:
            s = int(idx) * sparse_granularity
            e = min(shared_prefix_len, s + sparse_granularity)
            if e > s:
                mask[s:e] = 1

    # Add query-specific interior 8-token slabs to reach target keep_ratio
    n_slabs = length // sparse_granularity
    target_live = int(round(length * keep_ratio))
    remaining_needed = max(0, target_live - int(mask.sum()))
    n_pick = remaining_needed // sparse_granularity
    if n_pick > 0 and n_slabs > 10:
        # Candidate interior slabs not yet set
        lo = sink // sparse_granularity
        hi = max(lo, (length - recent) // sparse_granularity)
        if hi > lo:
            cand = np.arange(lo, hi, dtype=np.int32)
            # Filter already-active slabs
            active = mask[cand * sparse_granularity] == 0
            cand = cand[active]
            if len(cand) > 0:
                chosen = rng.choice(cand, size=min(n_pick, len(cand)), replace=False)
                for idx in chosen:
                    s = int(idx) * sparse_granularity
                    mask[s : s + sparse_granularity] = 1
    return mask


def generate_short_chat_trace(num_seqs: int = 128, seed: int = 20261218) -> WorkloadTrace:
    """Short-Chat trace: multi-turn chat with non-aligned 115-token system prompt, mean L ~ 215."""
    rng = np.random.default_rng(seed)
    sys_prefix_len = 75   # Deliberately non-multiple of 16, 32, 64, 256
    sys_prefix = [100_000 + i for i in range(sys_prefix_len)]
    seqs: List[TraceSequence] = []
    for sid in range(num_seqs):
        user_and_gen = int(rng.integers(15, 195))
        body = [200_000 + sid * 1000 + j for j in range(user_and_gen)]
        tokens = sys_prefix + body
        shared_len = sys_prefix_len if sid > 0 else 0
        mask = np.ones(len(tokens), dtype=np.int8)
        seqs.append(TraceSequence(seq_id=sid, tokens=tokens, shared_prefix_len=shared_len, keep_mask=mask))
    return WorkloadTrace(
        name="short_chat",
        description="Multi-turn short chat (N=128, shared 75-tok system prompt, mean L~180)",
        sequences=seqs,
        prefix_branch_weight=0.75,
        sparse_eviction_target_pct=0.0,
    )


def generate_agentic_tree_trace(num_trees: int = 8, branches_per_tree: int = 16, seed: int = 20261219) -> WorkloadTrace:
    """Agentic Tree-Search trace: MCTS/ToT rollouts with shared non-aligned ~545-tok root + 50% sparse eviction."""
    rng = np.random.default_rng(seed)
    seqs: List[TraceSequence] = []
    sid = 0
    for t in range(num_trees):
        root_len = 540 + (t * 7) % 19  # Non-multiple of 64 and 256
        root_tokens = [300_000 + t * 10_000 + i for i in range(root_len)]
        mid_len = 92
        mid_a = [400_000 + t * 10_000 + i for i in range(mid_len)]
        mid_b = [450_000 + t * 10_000 + i for i in range(mid_len)]

        # 35% of root slabs are salient across all branches in the tree
        n_root_slabs = root_len // 8
        salient = rng.choice(np.arange(2, max(3, n_root_slabs - 2)), size=max(1, int(0.30 * n_root_slabs)), replace=False)

        for b in range(branches_per_tree):
            mid = mid_a if b < branches_per_tree // 2 else mid_b
            leaf_len = int(rng.integers(45, 220))
            leaf = [500_000 + sid * 1000 + j for j in range(leaf_len)]
            tokens = root_tokens + mid + leaf
            if b == 0:
                shared_len = 0
            elif b == branches_per_tree // 2:
                shared_len = root_len
            else:
                shared_len = root_len + mid_len
            mask = _make_sparse_block_mask(
                len(tokens), keep_ratio=0.45, sparse_granularity=8, rng=rng,
                shared_salient_slabs=salient, shared_prefix_len=root_len,
            )
            seqs.append(TraceSequence(seq_id=sid, tokens=tokens, shared_prefix_len=shared_len, keep_mask=mask))
            sid += 1
    return WorkloadTrace(
        name="agentic_tree",
        description="Agentic MCTS/ToT tree-search (8 trees x 16 branches = 128 seqs, mean L~770, 55% sparse eviction)",
        sequences=seqs,
        prefix_branch_weight=2.0,
        sparse_eviction_target_pct=55.0,
    )


def generate_rag_128k_trace(num_docs: int = 4, queries_per_doc: int = 2, seed: int = 20261220) -> WorkloadTrace:
    """128K RAG trace: long shared corpus prefixes (up to 128K, non-aligned) + 65% Quest/NSA sparse eviction."""
    rng = np.random.default_rng(seed)
    doc_lens = [32_795, 65_565, 98_335, 128_045]  # Non-multiples of 64 and 256, up to 128K
    seqs: List[TraceSequence] = []
    sid = 0
    for d_idx in range(num_docs):
        doc_len = doc_lens[d_idx % len(doc_lens)]
        base_id = 1_000_000 + d_idx * 200_000
        doc_tokens = list(range(base_id, base_id + doc_len))
        # Correlated corpus salience (22% of doc slabs are universally important; ~13% query-specific -> ~35% live)
        n_doc_slabs = doc_len // 8
        salient = rng.choice(np.arange(2, n_doc_slabs - 8), size=int(0.22 * n_doc_slabs), replace=False)
        for q_idx in range(queries_per_doc):
            tail_len = int(rng.integers(180, 960))
            tail_base = 5_000_000 + sid * 2000
            tail_tokens = list(range(tail_base, tail_base + tail_len))
            tokens = doc_tokens + tail_tokens
            shared_len = doc_len if q_idx > 0 else 0
            mask = _make_sparse_block_mask(
                len(tokens), keep_ratio=0.35, sparse_granularity=8, rng=rng,
                shared_salient_slabs=salient, shared_prefix_len=doc_len,
            )
            seqs.append(TraceSequence(seq_id=sid, tokens=tokens, shared_prefix_len=shared_len, keep_mask=mask))
            sid += 1
    return WorkloadTrace(
        name="rag_128k",
        description="128K RAG long-context (4 corpus docs x 2 queries = 8 seqs up to 128K, 65% sparse eviction)",
        sequences=seqs,
        prefix_branch_weight=0.5,
        sparse_eviction_target_pct=65.0,
    )
