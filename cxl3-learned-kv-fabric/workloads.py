"""Deterministic 1M-Context Multi-Turn Agentic & Multi-Node Shared-Corpus RAG Workloads.

Generates multi-node request traces with:
  - 512K-1M+ token contexts (32-64 logical 16K-token KV blocks per turn)
  - Shared immutable prefix trees (repo-scale codebases / RAG corpora shared across 8 nodes)
  - Per-session mutable decode tail blocks
  - Bursty multi-turn reuse (clustered Weibull/bursty inter-arrival hazards)
  - Adversarial unpredictable random-walk stress trace to probe `breaks_at`
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import List, Tuple


@dataclass(frozen=True)
class TurnRequest:
    """A single multi-turn request arriving at one decode/prefill node."""

    step: int
    node_id: int
    session_id: int
    prefix_group_id: int
    # List of (chunk_id, is_shared_prefix, is_mutable_tail)
    chunks: Tuple[Tuple[str, bool, bool], ...]
    decode_tokens: int
    context_tokens: int
    burst_phase: bool


def generate_agentic_1m_trace(
    num_turns: int = 160,
    num_nodes: int = 8,
    seed: int = 42,
) -> List[TurnRequest]:
    """1M-context multi-turn coding/tool-use agent workload across 8 nodes.

    Models 12 repository/project prefix trees (each 32-56 blocks = 512K-896K tokens)
    shared across 24 agentic sessions on 8 nodes, plus 4-8 mutable session tail
    blocks per turn (total 576K-1.024M tokens).
    """
    rng = random.Random(seed)
    num_repos = 12
    repo_sizes = [rng.choice([32, 40, 48, 56]) for _ in range(num_repos)]

    num_sessions = 24
    session_repo = [s % num_repos for s in range(num_sessions)]
    session_node = [s % num_nodes for s in range(num_sessions)]
    session_tail_len = [4 for _ in range(num_sessions)]

    schedule: List[Tuple[int, int, bool]] = []
    while len(schedule) < num_turns:
        r = rng.random()
        if r < 0.55:
            sess = rng.randint(0, 5)
        elif r < 0.85:
            sess = rng.randint(6, 14)
        else:
            sess = rng.randint(15, num_sessions - 1)

        burst_len = rng.randint(3, 5)
        base_node = session_node[sess]
        for b in range(burst_len):
            if len(schedule) >= num_turns:
                break
            node = (base_node + rng.randint(1, num_nodes - 1)) % num_nodes if (b > 0 and rng.random() < 0.35) else base_node
            schedule.append((sess, node, b > 0))

    trace: List[TurnRequest] = []
    for step, (sess, node, burst_phase) in enumerate(schedule):
        repo_id = session_repo[sess]
        prefix_len = repo_sizes[repo_id]
        tail_len = min(10, session_tail_len[sess])
        session_tail_len[sess] = min(10, tail_len + 1)

        chunks: List[Tuple[str, bool, bool]] = []
        for i in range(prefix_len):
            chunks.append((f"repo{repo_id}_p{i}", True, False))
        for j in range(tail_len):
            chunks.append((f"sess{sess}_t{j}", False, True))

        trace.append(
            TurnRequest(
                step=step,
                node_id=node,
                session_id=sess,
                prefix_group_id=repo_id,
                chunks=tuple(chunks),
                decode_tokens=rng.randint(48, 80),
                context_tokens=len(chunks) * 16_384,
                burst_phase=burst_phase,
            )
        )
    return trace


def generate_multinode_rag_1m_trace(
    num_turns: int = 160,
    num_nodes: int = 8,
    seed: int = 101,
) -> List[TurnRequest]:
    """1M-context multi-node shared-corpus RAG workload across 8 nodes.

    Models 16 large document corpora (36-56 blocks = 576K-896K tokens) accessed
    under Zipfian skew with temporal topic bursts across all 8 nodes in the CXL 3.1 pool.
    """
    rng = random.Random(seed)
    num_corpora = 16
    corpus_sizes = [rng.choice([36, 44, 52, 56]) for _ in range(num_corpora)]

    raw_weights = [1.0 / ((i + 1) ** 1.15) for i in range(num_corpora)]
    w_sum = sum(raw_weights)
    weights = [w / w_sum for w in raw_weights]

    trace: List[TurnRequest] = []
    hot_corpus = 0
    burst_rem = 0
    for step in range(num_turns):
        if burst_rem > 0:
            cid = hot_corpus
            burst_rem -= 1
            burst_phase = True
        else:
            u = rng.random()
            acc = 0.0
            cid = 0
            for i, w in enumerate(weights):
                acc += w
                if u <= acc:
                    cid = i
                    break
            if rng.random() < 0.50:
                hot_corpus = cid
                burst_rem = rng.randint(3, 5)
            burst_phase = False

        node = step % num_nodes
        prefix_len = corpus_sizes[cid]
        tail_len = rng.randint(4, 8)
        chunks: List[Tuple[str, bool, bool]] = []
        for i in range(prefix_len):
            chunks.append((f"rag{cid}_p{i}", True, False))
        for j in range(tail_len):
            chunks.append((f"rag_q{step}_t{j}", False, True))

        trace.append(
            TurnRequest(
                step=step,
                node_id=node,
                session_id=step,
                prefix_group_id=cid,
                chunks=tuple(chunks),
                decode_tokens=rng.randint(40, 72),
                context_tokens=len(chunks) * 16_384,
                burst_phase=burst_phase,
            )
        )
    return trace


def generate_adversarial_unpredictable_trace(
    num_turns: int = 100,
    num_nodes: int = 8,
    seed: int = 202,
) -> List[TurnRequest]:
    """Adversarial near-zero-predictability random-walk workload (576K context).

    Probes the `breaks_at` boundary of survival-based prefetching and verifies that
    `HazardPrefetch-CXL`'s bandwidth budget prevents tail-latency blowup even under
    unpredictable traffic.
    """
    rng = random.Random(seed)
    trace: List[TurnRequest] = []
    for step in range(num_turns):
        node = step % num_nodes
        if rng.random() < 0.85:
            gid = 1000 + step
            burst_phase = False
        else:
            gid = rng.randint(0, 3)
            burst_phase = True
        prefix_len = 32  # 512K tokens
        tail_len = 4
        chunks: List[Tuple[str, bool, bool]] = []
        for i in range(prefix_len):
            chunks.append((f"adv{gid}_p{i}", True, False))
        for j in range(tail_len):
            chunks.append((f"adv_s{step}_t{j}", False, True))

        trace.append(
            TurnRequest(
                step=step,
                node_id=node,
                session_id=step,
                prefix_group_id=gid,
                chunks=tuple(chunks),
                decode_tokens=48,
                context_tokens=len(chunks) * 16_384,
                burst_phase=burst_phase,
            )
        )
    return trace
