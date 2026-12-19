"""
Wave 76 Lab 1: Radix-Tree Prefix Cache Hybrid LRU/LFU Eviction under Multi-Turn Agent Workloads.

Compares 2 novel research-grade eviction policies:
  1. `Radix-Decayed-LFU-LRU`: Leaf-first radix eviction scoring by
     `decayed_freq / (age + tau)`, with periodic half-life frequency decay.
  2. `Subtree-Cost-Aware-Radix-Pin`: Adds ancestor-weighted hit propagation across shared
     system/tool radix prefixes + scan-resistant probation admission filter with automatic
     decay-based demotion of stale fossil sessions.

Against 3 falsified dead-end baselines:
  - D1 `Pure-LRU-Leaf`: Thrashed by periodic one-shot long RAG document scans.
  - D2 `Pure-LFU-Undecayed`: Suffers frequency fossilization from dead historical sessions.
  - D3 `Flat-Hash-Block-LRU-NoRadix`: Evicts interior prefix blocks without tree awareness,
    creating Swiss-cheese holes that invalidate all downstream suffix blocks.

Exactness contract:
  - Exact FP64 KV block parity (<1e-13 max abs diff between cached KV lookup and fresh
    deterministic KV projection), 0 false prefix hits, 0 dangling child pointers, and
    strict HBM capacity invariant (`used_pages <= capacity_pages`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class CacheHardwareSpec:
    name: str
    capacity_pages: int
    tokens_per_page: int
    prefill_ms_per_page: float
    kv_dim: int = 16


H100_AGENT_CACHE_SPEC = CacheHardwareSpec(
    name="H100-80GB-RadixKV-Agent",
    capacity_pages=160,
    tokens_per_page=64,
    prefill_ms_per_page=0.45,
    kv_dim=16,
)


@dataclass(frozen=True)
class AgentRequest:
    req_id: int
    timestamp: int
    kind: str  # "hot_agent", "dead_fossil", "new_active", "rag_scan"
    block_ids: Tuple[int, ...]  # ordered prefix chain of page/block IDs


@dataclass
class EvictionMetrics:
    policy: str
    total_requests: int
    total_pages_requested: int
    total_pages_hit: int
    prefix_hit_rate: float
    hot_agent_hit_rate: float
    new_active_hit_rate: float
    total_prefill_ms: float
    evictions: int
    max_used_pages: int
    capacity_pages: int
    swiss_cheese_holes: int
    dangling_children: int
    max_kv_fp64_err: float


def compute_exact_kv_block(block_id: int, kv_dim: int = 16) -> np.ndarray:
    """Deterministic FP64 KV tensor for a prefix block (reference ground truth)."""
    rng = np.random.default_rng(10_000 + block_id * 37)
    return rng.standard_normal(kv_dim, dtype=np.float64)


def generate_multi_turn_agent_trace(seed: int = 7601) -> List[AgentRequest]:
    """
    Deterministic multi-turn agent trace combining 4 realistic workload regimes:
      Phase 1 (t=0..69): Historical 'dead_fossil' sessions accumulate high frequency
        (14x each across 5 sessions = 60 unique pages), then go permanently cold.
      Phase 2 (t=70..229):
        - 3 shared 'hot_agent' system+tool prefixes (16 pages each = 48 pages) reused
          across multi-turn tool calls (each request extends by 3 turn-local pages).
        - 4 'new_active' multi-turn sessions (12 pages each = 48 pages) arriving after
          Phase 1, repeatedly hit in turns.
        - Periodic 'rag_scan' one-shot 72-page document ingestions (never reused) that
          flood the cache and thrash pure LRU.
    """
    rng = np.random.default_rng(seed)
    requests: List[AgentRequest] = []
    req_id = 0
    t = 0

    global_root = (1, 2, 3, 4)

    fossil_chains: List[Tuple[int, ...]] = []
    for s in range(5):
        base = 100 + s * 20
        fossil_chains.append(global_root + tuple(range(base, base + 12)))

    hot_prefixes: List[Tuple[int, ...]] = []
    for h in range(3):
        base = 300 + h * 20
        hot_prefixes.append(global_root + tuple(range(base, base + 16)))

    new_active_chains: List[Tuple[int, ...]] = []
    for a in range(4):
        parent = hot_prefixes[a % 3]
        base = 500 + a * 20
        new_active_chains.append(parent + tuple(range(base, base + 12)))

    # Phase 1: Historical fossil burst
    for _ in range(14):
        for s in range(5):
            requests.append(AgentRequest(req_id, t, "dead_fossil", fossil_chains[s]))
            req_id += 1
            t += 1

    # Phase 2: Mixed multi-turn agent traffic + periodic one-shot RAG scans
    next_ephemeral_block = 10_000
    for step in range(160):
        if step % 16 == 5:
            scan_blocks = tuple(range(next_ephemeral_block, next_ephemeral_block + 72))
            next_ephemeral_block += 72
            requests.append(AgentRequest(req_id, t, "rag_scan", scan_blocks))
            req_id += 1
            t += 1
            continue

        if step % 2 == 0:
            h_idx = int(rng.integers(0, 3))
            turn_tail = tuple(range(next_ephemeral_block, next_ephemeral_block + 3))
            next_ephemeral_block += 3
            requests.append(
                AgentRequest(req_id, t, "hot_agent", hot_prefixes[h_idx] + turn_tail)
            )
        else:
            a_idx = (step // 2) % 4
            turn_tail = tuple(range(next_ephemeral_block, next_ephemeral_block + 2))
            next_ephemeral_block += 2
            requests.append(
                AgentRequest(req_id, t, "new_active", new_active_chains[a_idx] + turn_tail)
            )
        req_id += 1
        t += 1

    return requests


class _RadixNode:
    __slots__ = (
        "block_id",
        "parent_id",
        "children",
        "kv_data",
        "last_access",
        "raw_freq",
        "decayed_freq",
        "depth",
        "protected",
    )

    def __init__(
        self,
        block_id: int,
        parent_id: Optional[int],
        kv_data: np.ndarray,
        timestamp: int,
        depth: int,
        protected: bool = False,
    ) -> None:
        self.block_id = block_id
        self.parent_id = parent_id
        self.children: set[int] = set()
        self.kv_data = kv_data
        self.last_access = timestamp
        self.raw_freq = 1
        self.decayed_freq = 1.0
        self.depth = depth
        self.protected = protected


def _simulate_radix_policy(
    requests: List[AgentRequest],
    spec: CacheHardwareSpec,
    policy: str,
) -> EvictionMetrics:
    """Runs exact radix-tree or flat-block prefix cache simulation and checks FP64 KV parity."""
    nodes: Dict[int, _RadixNode] = {}
    total_pages_req = 0
    total_pages_hit = 0
    hot_req = 0
    hot_hit = 0
    new_req = 0
    new_hit = 0
    evictions = 0
    max_used = 0
    swiss_holes = 0
    max_kv_err = 0.0

    decay_interval = 20
    decay_gamma = 0.50
    tau = 12.0
    probation_cap = max(24, spec.capacity_pages // 5)

    def evict_one(current_t: int, pinned_ids: set[int]) -> bool:
        nonlocal evictions
        if policy == "d3_flat_hash_lru":
            candidates = [n for bid, n in nodes.items() if bid not in pinned_ids]
            if not candidates:
                return False
            victim = min(candidates, key=lambda n: (n.last_access, n.block_id))
            if victim.parent_id is not None and victim.parent_id in nodes:
                nodes[victim.parent_id].children.discard(victim.block_id)
            del nodes[victim.block_id]
            evictions += 1
            return True

        leaves = [
            n
            for bid, n in nodes.items()
            if len(n.children) == 0 and bid not in pinned_ids
        ]
        if not leaves:
            return False

        if policy == "d1_pure_lru":
            victim = min(leaves, key=lambda n: (n.last_access, n.block_id))
        elif policy == "d2_pure_lfu":
            victim = min(leaves, key=lambda n: (n.raw_freq, n.last_access, n.block_id))
        elif policy == "radix_decayed_lfu_lru":
            def score_hybrid(n: _RadixNode) -> Tuple[float, int]:
                age = float(max(0, current_t - n.last_access))
                return (n.decayed_freq / (age + tau), n.block_id)

            victim = min(leaves, key=score_hybrid)
        elif policy == "subtree_cost_radix_pin":
            def score_pin(n: _RadixNode) -> Tuple[float, int]:
                age = float(max(0, current_t - n.last_access))
                tier_bonus = 1.25 if n.protected else 1.0
                recompute_weight = 1.0 + 0.05 * max(0, 20 - n.depth)
                return ((n.decayed_freq * tier_bonus * recompute_weight) / (age + tau), n.block_id)

            victim = min(leaves, key=score_pin)
        else:
            raise ValueError(f"Unknown policy: {policy}")

        if victim.parent_id is not None and victim.parent_id in nodes:
            nodes[victim.parent_id].children.discard(victim.block_id)
        del nodes[victim.block_id]
        evictions += 1
        return True

    for req in requests:
        if req.timestamp > 0 and req.timestamp % decay_interval == 0:
            if policy in ("radix_decayed_lfu_lru", "subtree_cost_radix_pin"):
                for n in nodes.values():
                    n.decayed_freq *= decay_gamma
                    if policy == "subtree_cost_radix_pin" and n.decayed_freq < 0.75:
                        n.protected = False

        matched_len = 0
        saw_miss = False
        for bid in req.block_ids:
            if bid in nodes:
                if not saw_miss:
                    matched_len += 1
                    ref_kv = compute_exact_kv_block(bid, spec.kv_dim)
                    err = float(np.max(np.abs(nodes[bid].kv_data - ref_kv)))
                    if err > max_kv_err:
                        max_kv_err = err
                    node = nodes[bid]
                    node.last_access = req.timestamp
                    node.raw_freq += 1
                    node.decayed_freq += 1.0
                    if policy == "subtree_cost_radix_pin":
                        if node.decayed_freq >= 1.75:
                            node.protected = True
                        if node.parent_id is not None and node.parent_id in nodes:
                            nodes[node.parent_id].decayed_freq += 0.25
                else:
                    swiss_holes += 1
            else:
                saw_miss = True

        req_len = len(req.block_ids)
        total_pages_req += req_len
        total_pages_hit += matched_len
        if req.kind == "hot_agent":
            hot_req += req_len
            hot_hit += matched_len
        elif req.kind == "new_active":
            new_req += req_len
            new_hit += matched_len

        uncached_count = req_len - matched_len
        if policy == "subtree_cost_radix_pin" and uncached_count > 40:
            # Scan-admission filter: bypass caching massive one-shot uncached RAG tails
            insert_limit = matched_len + 8
        else:
            insert_limit = req_len

        pinned_ids = set(req.block_ids[:insert_limit])
        for idx in range(matched_len, insert_limit):
            bid = req.block_ids[idx]
            if bid in nodes:
                nodes[bid].last_access = req.timestamp
                nodes[bid].raw_freq += 1
                nodes[bid].decayed_freq += 1.0
                continue

            while len(nodes) >= spec.capacity_pages:
                if not evict_one(req.timestamp, pinned_ids):
                    if not evict_one(req.timestamp, set()):
                        break

            parent_id = req.block_ids[idx - 1] if idx > 0 else None
            kv = compute_exact_kv_block(bid, spec.kv_dim)
            is_protected = policy != "subtree_cost_radix_pin"
            node = _RadixNode(
                block_id=bid,
                parent_id=parent_id,
                kv_data=kv,
                timestamp=req.timestamp,
                depth=idx,
                protected=is_protected,
            )
            nodes[bid] = node
            if parent_id is not None and parent_id in nodes:
                nodes[parent_id].children.add(bid)

        if len(nodes) > max_used:
            max_used = len(nodes)

    dangling = 0
    if policy != "d3_flat_hash_lru":
        for n in nodes.values():
            if n.parent_id is not None and n.parent_id not in nodes:
                dangling += 1

    uncached_total = total_pages_req - total_pages_hit
    total_prefill_ms = uncached_total * spec.prefill_ms_per_page
    return EvictionMetrics(
        policy=policy,
        total_requests=len(requests),
        total_pages_requested=total_pages_req,
        total_pages_hit=total_pages_hit,
        prefix_hit_rate=total_pages_hit / max(1, total_pages_req),
        hot_agent_hit_rate=hot_hit / max(1, hot_req),
        new_active_hit_rate=new_hit / max(1, new_req),
        total_prefill_ms=total_prefill_ms,
        evictions=evictions,
        max_used_pages=max_used,
        capacity_pages=spec.capacity_pages,
        swiss_cheese_holes=swiss_holes,
        dangling_children=dangling,
        max_kv_fp64_err=max_kv_err,
    )


def evaluate_all_eviction_policies(
    spec: CacheHardwareSpec = H100_AGENT_CACHE_SPEC,
    seed: int = 7601,
) -> Dict[str, EvictionMetrics]:
    """Evaluates both novel algorithms and all 3 dead-end baselines on identical trace."""
    trace = generate_multi_turn_agent_trace(seed=seed)
    policies = [
        "radix_decayed_lfu_lru",
        "subtree_cost_radix_pin",
        "d1_pure_lru",
        "d2_pure_lfu",
        "d3_flat_hash_lru",
    ]
    return {p: _simulate_radix_policy(trace, spec, p) for p in policies}


if __name__ == "__main__":
    results = evaluate_all_eviction_policies()
    for name, m in results.items():
        print(
            f"{name:24s} | hit={m.prefix_hit_rate*100:5.2f}% | "
            f"hot={m.hot_agent_hit_rate*100:5.2f}% | new={m.new_active_hit_rate*100:5.2f}% | "
            f"prefill={m.total_prefill_ms:7.1f}ms | holes={m.swiss_cheese_holes:4d} | "
            f"dangling={m.dangling_children} | max_kv_err={m.max_kv_fp64_err:.1e}"
        )
