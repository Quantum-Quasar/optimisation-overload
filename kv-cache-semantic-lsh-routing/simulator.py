"""Cross-request semantic KV-cache routing & locality-aware load balancing simulator.

Models a 128-replica LLM serving fleet with finite per-replica LRU KV block caches,
Zipfian-skewed multi-tenant + RAG workloads with semantic prefix variants, and compares:
  - Novel 1: Semantic-LSH-ConsistentHash (MinHash LSH + bounded-load consistent hash ring)
  - Novel 2: LocalityAware-Po2C-LB (LSH top-k candidates + Po2C effective-TTFT water-filling)
  - Falsified 1: RoundRobin-PrefixBlind (load-balanced, prefix-blind)
  - Falsified 2: Greedy-ExactHash-NoCap (unbounded exact hash -> hotspot queue explosion)
  - Falsified 3: ExactHash-BoundedLoad (exact full-prefix hash -> misses semantic variants)
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class KVRequest:
    req_id: int
    arrival_ms: float
    cluster_id: int
    variant_id: int
    blocks: Tuple[int, ...]


@dataclass(frozen=True)
class RoutingMetrics:
    policy: str
    num_replicas: int
    num_requests: int
    global_prefix_hit_rate: float
    total_prefill_blocks: int
    mean_ttft_ms: float
    p99_ttft_ms: float
    max_to_mean_load_ratio: float
    kv_capacity_invariant_ok: bool


def generate_semantic_kv_trace(
    num_requests: int = 2400,
    num_clusters: int = 48,
    shared_blocks: int = 24,
    variant_blocks: int = 4,
    unique_blocks: int = 4,
    variants_per_cluster: int = 4,
    zipf_alpha: float = 1.25,
    arrival_rate_rps: float = 2200.0,
    seed: int = 42,
) -> List[KVRequest]:
    """Generate a deterministic Zipfian multi-tenant RAG/agentic request trace."""
    rng = random.Random(seed)
    weights = [1.0 / ((i + 1) ** zipf_alpha) for i in range(num_clusters)]
    total_w = sum(weights)
    cdf: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total_w
        cdf.append(acc)

    def sample_cluster() -> int:
        u = rng.random()
        lo, hi = 0, num_clusters - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        return lo

    trace: List[KVRequest] = []
    t_ms = 0.0
    mean_interarrival_ms = 1000.0 / arrival_rate_rps
    for req_id in range(num_requests):
        t_ms += rng.expovariate(1.0 / mean_interarrival_ms)
        cid = sample_cluster()
        vid = rng.randrange(variants_per_cluster)
        base = cid * 1000
        sem = tuple(base + i for i in range(shared_blocks))
        var = tuple(100_000 + cid * 100 + vid * 10 + j for j in range(variant_blocks))
        uniq = tuple(1_000_000 + req_id * 16 + k for k in range(unique_blocks))
        trace.append(
            KVRequest(
                req_id=req_id,
                arrival_ms=t_ms,
                cluster_id=cid,
                variant_id=vid,
                blocks=sem + var + uniq,
            )
        )
    return trace


def _stable_hash(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big")


def semantic_lsh_signature(blocks: Sequence[int], num_bands: int = 4) -> int:
    """Deterministic MinHash LSH signature invariant to small variant/suffix perturbations."""
    window = blocks[:28]
    sig_hashes: List[int] = []
    for salt in range(num_bands):
        best_h = None
        best_b = 0
        for b in window:
            h = (b * 0x9E3779B185EBCA87 + salt * 0xC2B2AE3D27D4EB4F) & 0xFFFFFFFFFFFFFFFF
            h ^= h >> 33
            h = (h * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
            if best_h is None or h < best_h:
                best_h = h
                best_b = b
        sig_hashes.append(best_b)
    return _stable_hash(f"lsh:{min(sig_hashes)}")


def exact_prefix_hash(blocks: Sequence[int]) -> int:
    """Full exact hash over the non-unique prefix (sensitive to variant/paraphrase jitter)."""
    return _stable_hash("exact:" + ",".join(str(b) for b in blocks[:28]))


class ReplicaNode:
    """Single serving replica with finite LRU KV block cache and prefill queue."""

    def __init__(self, replica_id: int, kv_capacity_blocks: int) -> None:
        self.replica_id = replica_id
        self.kv_capacity_blocks = kv_capacity_blocks
        self.cache: OrderedDict[int, None] = OrderedDict()
        self.busy_until_ms: float = 0.0
        self.requests_served: int = 0

    def count_hits(self, blocks: Sequence[int]) -> int:
        return sum(1 for b in blocks if b in self.cache)

    def queue_wait_ms(self, arrival_ms: float) -> float:
        return max(0.0, self.busy_until_ms - arrival_ms)

    def execute_request(
        self,
        req: KVRequest,
        block_prefill_ms: float,
        base_overhead_ms: float,
    ) -> Tuple[int, int, float]:
        hits = 0
        for b in req.blocks:
            if b in self.cache:
                hits += 1
                self.cache.move_to_end(b)
        misses = len(req.blocks) - hits
        for b in req.blocks:
            if b not in self.cache:
                if len(self.cache) >= self.kv_capacity_blocks:
                    self.cache.popitem(last=False)
                self.cache[b] = None
        wait = self.queue_wait_ms(req.arrival_ms)
        service = base_overhead_ms + misses * block_prefill_ms
        self.busy_until_ms = max(self.busy_until_ms, req.arrival_ms) + service
        self.requests_served += 1
        ttft = wait + service
        return hits, misses, ttft

    def capacity_ok(self) -> bool:
        return 0 <= len(self.cache) <= self.kv_capacity_blocks


class SemanticKVRoutingFleetSim:
    """Fleet-scale (100+ replicas) KV-cache routing & load-balancing simulator."""

    def __init__(
        self,
        num_replicas: int = 128,
        kv_capacity_blocks: int = 192,
        block_prefill_ms: float = 1.4,
        base_overhead_ms: float = 2.0,
        load_cap_eps: float = 0.35,
        po2c_candidates: int = 4,
    ) -> None:
        self.num_replicas = num_replicas
        self.kv_capacity_blocks = kv_capacity_blocks
        self.block_prefill_ms = block_prefill_ms
        self.base_overhead_ms = base_overhead_ms
        self.load_cap_eps = load_cap_eps
        self.po2c_candidates = po2c_candidates

    def _ring_candidates(self, key_hash: int, k: int) -> List[int]:
        out: List[int] = []
        seen = set()
        step = 0
        while len(out) < k and step < self.num_replicas * 2:
            r = _stable_hash(f"ring:{key_hash}:{step}") % self.num_replicas
            if r not in seen:
                seen.add(r)
                out.append(r)
            step += 1
        return out

    def _select_replica(
        self,
        policy: str,
        req: KVRequest,
        replicas: List[ReplicaNode],
        rr_idx: int,
    ) -> int:
        n = self.num_replicas
        if policy == "RoundRobin-PrefixBlind":
            return rr_idx % n

        if policy == "Greedy-ExactHash-NoCap":
            return exact_prefix_hash(req.blocks) % n

        if policy == "ExactHash-BoundedLoad":
            h = exact_prefix_hash(req.blocks)
            avg_load = (rr_idx + 1) / n
            cap = max(2, math.ceil((1.0 + self.load_cap_eps) * avg_load))
            for cand in self._ring_candidates(h, min(16, n)):
                if replicas[cand].requests_served < cap:
                    return cand
            return min(range(n), key=lambda i: replicas[i].requests_served)

        if policy == "Semantic-LSH-ConsistentHash":
            h = semantic_lsh_signature(req.blocks)
            avg_load = (rr_idx + 1) / n
            cap = max(2, math.ceil((1.0 + self.load_cap_eps) * avg_load))
            for cand in self._ring_candidates(h, min(16, n)):
                if replicas[cand].requests_served < cap:
                    return cand
            return min(range(n), key=lambda i: replicas[i].requests_served)

        if policy == "LocalityAware-Po2C-LB":
            h = semantic_lsh_signature(req.blocks)
            cands = self._ring_candidates(h, self.po2c_candidates)
            best_r = cands[0]
            best_eff_ttft = float("inf")
            for r in cands:
                hits = replicas[r].count_hits(req.blocks)
                misses = len(req.blocks) - hits
                eff = replicas[r].queue_wait_ms(req.arrival_ms) + misses * self.block_prefill_ms
                if eff < best_eff_ttft:
                    best_eff_ttft = eff
                    best_r = r
            probe = _stable_hash(f"po2c:{req.req_id}") % n
            probe_hits = replicas[probe].count_hits(req.blocks)
            probe_eff = (
                replicas[probe].queue_wait_ms(req.arrival_ms)
                + (len(req.blocks) - probe_hits) * self.block_prefill_ms
            )
            if probe_eff < best_eff_ttft:
                return probe
            return best_r

        raise ValueError(f"Unknown routing policy: {policy}")

    def run_trace(self, trace: Sequence[KVRequest], policy: str) -> RoutingMetrics:
        replicas = [ReplicaNode(i, self.kv_capacity_blocks) for i in range(self.num_replicas)]
        total_hits = 0
        total_blocks = 0
        total_misses = 0
        ttfts: List[float] = []
        cap_ok = True

        for idx, req in enumerate(trace):
            r_id = self._select_replica(policy, req, replicas, idx)
            hits, misses, ttft = replicas[r_id].execute_request(
                req, self.block_prefill_ms, self.base_overhead_ms
            )
            total_hits += hits
            total_misses += misses
            total_blocks += len(req.blocks)
            ttfts.append(ttft)
            if not replicas[r_id].capacity_ok():
                cap_ok = False

        ttfts_sorted = sorted(ttfts)
        p99_idx = min(len(ttfts_sorted) - 1, int(0.99 * len(ttfts_sorted)))
        loads = [r.requests_served for r in replicas]
        mean_load = sum(loads) / len(loads)
        max_to_mean = max(loads) / max(mean_load, 1e-9)

        return RoutingMetrics(
            policy=policy,
            num_replicas=self.num_replicas,
            num_requests=len(trace),
            global_prefix_hit_rate=total_hits / max(total_blocks, 1),
            total_prefill_blocks=total_misses,
            mean_ttft_ms=sum(ttfts) / max(len(ttfts), 1),
            p99_ttft_ms=ttfts_sorted[p99_idx],
            max_to_mean_load_ratio=max_to_mean,
            kv_capacity_invariant_ok=cap_ok,
        )
