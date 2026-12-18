"""Deterministic multi-turn Zipfian prefix-reuse and long-context KV workloads.

Generates reproducible sequences of inference requests (prefill + multi-step decode)
with explicit page-level prefix trees, context lengths (32K-256K), and ground-truth
reuse probabilities for simulator and oracle benchmarking.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class KVPageMeta:
    """Metadata for a coalesced KV-cache block (default 2 MB/layer = 1024 tokens)."""

    page_id: int
    prefix_depth: int          # depth in prefix tree (0 = root system prompt)
    context_pos_tokens: int    # token offset in sequence (determines recompute cost)
    size_bytes_per_layer: int  # 2 MB (1024 tokens * 2 KB/tok/layer)
    true_reuse_prob: float     # ground-truth probability of future reuse (reference only)
    session_id: int


@dataclass(frozen=True)
class InferenceRequest:
    """A single inference request consisting of a prefix page sequence and decode steps."""

    req_id: int
    session_id: int
    arrival_time_us: float
    page_ids: Tuple[int, ...]     # ordered prefix + context pages accessed
    decode_steps: int             # number of autoregressive output tokens
    context_tokens: int


@dataclass
class WorkloadTrace:
    """Complete deterministic trace with page metadata and requests."""

    name: str
    seed: int
    pages: Dict[int, KVPageMeta]
    requests: List[InferenceRequest]
    page_access_positions: Dict[int, List[int]]


def _zipf_weights(n: int, alpha: float) -> List[float]:
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    total = sum(weights)
    return [w / total for w in weights]


def _sample_discrete(rng: random.Random, probs: List[float]) -> int:
    u = rng.random()
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += p
        if u <= acc:
            return idx
    return len(probs) - 1


def generate_multiturn_zipf_workload(
    seed: int = 42,
    num_requests: int = 180,
    num_system_prefixes: int = 8,
    num_sessions: int = 44,
    zipf_alpha: float = 1.15,
    page_bytes_per_layer: int = 2 * 1024 * 1024,
    decode_steps_per_req: int = 8,
) -> WorkloadTrace:
    """Multi-turn Zipfian prefix-reuse workload spanning 32K-128K context scale.

    Each request accesses:
      - Shared Zipfian system prompt prefix (high reuse, shallow depth)
      - Growing session conversation history (medium-high reuse)
      - Turn-specific ephemeral suffix (0% reuse; ideal for TierGate-KV filtering)
    """
    rng = random.Random(seed)
    pages: Dict[int, KVPageMeta] = {}
    next_pid = 0

    sys_prefixes: List[List[int]] = []
    sys_probs = _zipf_weights(num_system_prefixes, zipf_alpha)
    for s_idx in range(num_system_prefixes):
        plen = rng.randint(4, 6)
        p_ids = []
        reuse_p = min(0.99, 1.0 - (1.0 - sys_probs[s_idx]) ** 25)
        for d in range(plen):
            pages[next_pid] = KVPageMeta(
                page_id=next_pid,
                prefix_depth=d,
                context_pos_tokens=(d + 1) * 4096,
                size_bytes_per_layer=page_bytes_per_layer,
                true_reuse_prob=reuse_p,
                session_id=-1,
            )
            p_ids.append(next_pid)
            next_pid += 1
        sys_prefixes.append(p_ids)

    sess_probs = _zipf_weights(num_sessions, zipf_alpha)
    sess_sys_map = [_sample_discrete(rng, sys_probs) for _ in range(num_sessions)]
    sess_history: List[List[int]] = [[] for _ in range(num_sessions)]

    requests: List[InferenceRequest] = []
    t_us = 0.0
    for r in range(num_requests):
        sess = _sample_discrete(rng, sess_probs)
        sys_idx = sess_sys_map[sess]
        base_pages = list(sys_prefixes[sys_idx])

        hist = sess_history[sess]
        rem_reqs = max(1, num_requests - r - 1)
        sess_reuse = min(0.98, 1.0 - (1.0 - sess_probs[sess]) ** min(rem_reqs, 35))

        new_hist_pages: List[int] = []
        if len(hist) < 16:
            n_new = rng.randint(1, 3)
            base_depth = len(base_pages) + len(hist)
            for j in range(n_new):
                depth = base_depth + j
                ctx_pos = min(131072, max(8192, (depth + 1) * 4096))
                pages[next_pid] = KVPageMeta(
                    page_id=next_pid,
                    prefix_depth=depth,
                    context_pos_tokens=ctx_pos,
                    size_bytes_per_layer=page_bytes_per_layer,
                    true_reuse_prob=sess_reuse,
                    session_id=sess,
                )
                new_hist_pages.append(next_pid)
                next_pid += 1
            hist.extend(new_hist_pages)

        # Ephemeral one-shot query/tool-output suffix (never reused in future turns)
        ephemeral_pages: List[int] = []
        n_eph = rng.randint(2, 4)
        eph_base = len(base_pages) + len(hist)
        for j in range(n_eph):
            depth = eph_base + j
            pages[next_pid] = KVPageMeta(
                page_id=next_pid,
                prefix_depth=depth,
                context_pos_tokens=min(131072, (depth + 1) * 4096),
                size_bytes_per_layer=page_bytes_per_layer,
                true_reuse_prob=0.0,
                session_id=10_000 + r,
            )
            ephemeral_pages.append(next_pid)
            next_pid += 1

        req_pages = tuple(base_pages + hist + ephemeral_pages)
        requests.append(
            InferenceRequest(
                req_id=r,
                session_id=sess,
                arrival_time_us=t_us,
                page_ids=req_pages,
                decode_steps=decode_steps_per_req,
                context_tokens=len(req_pages) * 4096,
            )
        )
        t_us += rng.uniform(12_000.0, 28_000.0)

    return _finalize_trace("multiturn_zipf_32k_128k", seed, pages, requests)


def generate_long_context_rag_workload(
    seed: int = 101,
    num_requests: int = 140,
    num_hot_docs: int = 12,
    page_bytes_per_layer: int = 2 * 1024 * 1024,
    decode_steps_per_req: int = 6,
) -> WorkloadTrace:
    """Long-context (64K-256K) mixed hot-corpus + cold-document RAG workload."""
    rng = random.Random(seed)
    pages: Dict[int, KVPageMeta] = {}
    next_pid = 0

    hot_docs: List[List[int]] = []
    hot_probs = _zipf_weights(num_hot_docs, 1.0)
    for d_idx in range(num_hot_docs):
        doc_len = rng.randint(10, 14)
        doc_pages = []
        reuse_p = min(0.97, 1.0 - (1.0 - 0.72 * hot_probs[d_idx]) ** 30)
        for j in range(doc_len):
            ctx_pos = min(262144, (j + 1) * 16384)
            pages[next_pid] = KVPageMeta(
                page_id=next_pid,
                prefix_depth=j,
                context_pos_tokens=ctx_pos,
                size_bytes_per_layer=page_bytes_per_layer,
                true_reuse_prob=reuse_p,
                session_id=d_idx,
            )
            doc_pages.append(next_pid)
            next_pid += 1
        hot_docs.append(doc_pages)

    requests: List[InferenceRequest] = []
    t_us = 0.0
    cold_counter = 0
    for r in range(num_requests):
        if rng.random() < 0.72:
            d_idx = _sample_discrete(rng, hot_probs)
            doc_pages = list(hot_docs[d_idx])
            sess_id = d_idx
        else:
            doc_len = rng.randint(8, 12)
            doc_pages = []
            sess_id = 1000 + cold_counter
            cold_counter += 1
            for j in range(doc_len):
                ctx_pos = min(262144, (j + 1) * 16384)
                pages[next_pid] = KVPageMeta(
                    page_id=next_pid,
                    prefix_depth=j,
                    context_pos_tokens=ctx_pos,
                    size_bytes_per_layer=page_bytes_per_layer,
                    true_reuse_prob=0.0,
                    session_id=sess_id,
                )
                doc_pages.append(next_pid)
                next_pid += 1

        # Unique 2-page query suffix
        query_pages = []
        for qj in range(2):
            depth = len(doc_pages) + qj
            pages[next_pid] = KVPageMeta(
                page_id=next_pid,
                prefix_depth=depth,
                context_pos_tokens=min(262144, (depth + 1) * 16384),
                size_bytes_per_layer=page_bytes_per_layer,
                true_reuse_prob=0.0,
                session_id=10_000 + r,
            )
            query_pages.append(next_pid)
            next_pid += 1

        req_pages = tuple(doc_pages + query_pages)
        requests.append(
            InferenceRequest(
                req_id=r,
                session_id=sess_id,
                arrival_time_us=t_us,
                page_ids=req_pages,
                decode_steps=decode_steps_per_req,
                context_tokens=len(req_pages) * 16384,
            )
        )
        t_us += rng.uniform(18_000.0, 35_000.0)

    return _finalize_trace("long_context_rag_64k_256k", seed, pages, requests)


def generate_low_reuse_single_turn_workload(
    seed: int = 202,
    num_requests: int = 120,
    pages_per_request: int = 10,
    page_bytes_per_layer: int = 2 * 1024 * 1024,
    decode_steps_per_req: int = 6,
) -> WorkloadTrace:
    """Adversarial zero-reuse single-turn workload for falsifying unfiltered NVMe writes."""
    rng = random.Random(seed)
    pages: Dict[int, KVPageMeta] = {}
    requests: List[InferenceRequest] = []
    next_pid = 0
    t_us = 0.0

    for r in range(num_requests):
        req_pages = []
        for j in range(pages_per_request):
            pages[next_pid] = KVPageMeta(
                page_id=next_pid,
                prefix_depth=j,
                context_pos_tokens=(j + 1) * 4096,
                size_bytes_per_layer=page_bytes_per_layer,
                true_reuse_prob=0.0,
                session_id=10_000 + r,
            )
            req_pages.append(next_pid)
            next_pid += 1

        requests.append(
            InferenceRequest(
                req_id=r,
                session_id=10_000 + r,
                arrival_time_us=t_us,
                page_ids=tuple(req_pages),
                decode_steps=decode_steps_per_req,
                context_tokens=pages_per_request * 4096,
            )
        )
        t_us += rng.uniform(15_000.0, 25_000.0)

    return _finalize_trace("adversarial_single_turn_zero_reuse", seed, pages, requests)


def _finalize_trace(
    name: str,
    seed: int,
    pages: Dict[int, KVPageMeta],
    requests: List[InferenceRequest],
) -> WorkloadTrace:
    positions: Dict[int, List[int]] = {}
    for idx, req in enumerate(requests):
        for pid in req.page_ids:
            positions.setdefault(pid, []).append(idx)
    return WorkloadTrace(
        name=name,
        seed=seed,
        pages=pages,
        requests=requests,
        page_access_positions=positions,
    )
