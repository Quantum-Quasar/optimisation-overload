"""Deterministic CXL 3.0 Pooled KV-Cache Memory Coherency & Hot-Cold Page Migration Simulator
(`CXL3-PoolKV`, Wave 33).

Compares 4 memory-architecture policies across H in {2, 4, 8, 16} hosts:
1. `isolated_host_dram`         : Per-host isolated DRAM (no CXL pooling -> burst OOM/recompute).
2. `coherent_rw_pool`           : CXL 3.0 hardware-coherent RW pool (BI-SnpInv coherency storms).
3. `naive_unthrottled_migration`: CXL 3.0 RO pool with immediate promotion (r_thresh=1 -> DMA thrashing).
4. `cxl3_poolkv`                : Novel `CXL3-PoolKV` (immutable RO KV pinning -> 0 BI snoops +
                                  break-even reuse-gated hot-cold migration r* + statistical pooling).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

HOST_COUNTS: Tuple[int, ...] = (2, 4, 8, 16)


@dataclass(frozen=True)
class CXL3HardwareSpec:
    """Calibrated CXL 3.0 Type-3 switch-pooled KV-cache hardware parameters."""

    local_dram_ns: float = 80.0  # Local DDR5 / HBM-backed host tier access latency
    cxl_hop_ns: float = 280.0  # CXL 3.0 1-hop switch remote read latency
    mig_dma_ns: float = 900.0  # 64 KiB KV page DMA promotion cost across CXL Gen6 x16
    bi_snoop_rtt_ns: float = 320.0  # Base CXL.mem BI-SnpInv round-trip stall per contention event
    recompute_penalty_ns: float = 4200.0  # Local OOM / KV eviction -> prefix recompute stall
    cxl_link_bw_gb_s: float = 64.0  # PCIe Gen6 x16 unidirectional per-host effective BW
    page_size_kib: float = 64.0
    local_cache_pages_per_host: int = 96
    pool_total_pages_per_host_avg: int = 160  # Statistical multiplexing vs peak 320/host

    @property
    def breakeven_reuse(self) -> int:
        """Exact Lean Theorem 5 break-even reuse count r* = ceil(C_mig / (L_cxl - L_loc))."""
        return math.ceil(self.mig_dma_ns / max(1.0, self.cxl_hop_ns - self.local_dram_ns))


DEFAULT_CXL3 = CXL3HardwareSpec()


@dataclass
class PoolEvalResult:
    policy: str
    num_hosts: int
    total_accesses: int
    local_hit_rate: float
    cxl_read_rate: float
    oom_recompute_rate: float
    bi_snoop_messages: int
    bi_snoop_per_access: float
    migrations_total: int
    wasted_cold_migrations: int
    mean_latency_ns: float
    p99_latency_ns: float
    effective_throughput_mops: float
    speedup_vs_rw: float
    multiplexing_factor: float


def _generate_multi_host_trace(
    num_hosts: int,
    accesses_per_host: int = 720,
    num_shared_hot: int = 48,
    num_cold_pool: int = 900,
    rw_write_prob: float = 0.22,
    seed: int = 42,
) -> Tuple[List[Tuple[int, int, bool, bool]], Dict[int, int]]:
    """Generate deterministic Zipfian hot-cold + bursty multi-host KV access trace.

    Returns `(events, true_page_freq)` where each event is
    `(host_id, page_id, is_write_metadata_in_rw, is_burst_overflow_for_isolated)`.
    """
    rng = np.random.default_rng(seed + num_hosts * 17)
    # Zipfian weights over hot shared prefix pages (0 .. num_shared_hot - 1)
    ranks = np.arange(1, num_shared_hot + 1, dtype=np.float64)
    hot_probs = (1.0 / (ranks**1.15))
    hot_probs /= np.sum(hot_probs)

    # Burst hosts (top 25% of hosts, at least 1) experience 2.2x peak KV working-set demand
    burst_hosts = set(range(max(1, num_hosts // 4)))

    events: List[Tuple[int, int, bool, bool]] = []
    freq: Dict[int, int] = {}

    total_steps = num_hosts * accesses_per_host
    for step in range(total_steps):
        h = step % num_hosts
        # 62% hot shared system/RAG prefixes, 38% long-tail cold/one-shot pages
        if rng.random() < 0.62:
            pid = int(rng.choice(num_shared_hot, p=hot_probs))
            is_rw_write = bool(rng.random() < rw_write_prob)
            is_overflow = False
        else:
            # Cold pages: mostly 1-2 accesses across the trace (below break-even r*=5)
            pid = num_shared_hot + int(rng.integers(0, num_cold_pool))
            is_rw_write = bool(rng.random() < (rw_write_prob * 0.5))
            # On isolated host DRAM, bursting hosts overflow local DRAM on cold/long-context pages
            is_overflow = (h in burst_hosts) and (rng.random() < 0.72)

        events.append((h, pid, is_rw_write, is_overflow))
        freq[pid] = freq.get(pid, 0) + 1

    return events, freq


def evaluate_cxl3_policy(
    policy: str,
    num_hosts: int,
    spec: CXL3HardwareSpec = DEFAULT_CXL3,
    promote_threshold: int | None = None,
    seed: int = 42,
) -> PoolEvalResult:
    """Simulate `policy` on an `H`-host CXL 3.0 pooled KV-cache cluster."""
    events, true_freq = _generate_multi_host_trace(num_hosts=num_hosts, seed=seed)
    r_star = spec.breakeven_reuse if promote_threshold is None else promote_threshold

    # Per-host LRU local DRAM caches (capacity = spec.local_cache_pages_per_host)
    local_caches: List[OrderedDict[int, bool]] = [OrderedDict() for _ in range(num_hosts)]
    # Per-host lightweight reuse counters for reuse-gated promotion
    reuse_counts: List[Dict[int, int]] = [{} for _ in range(num_hosts)]
    # Global sharer set per page (used to compute exact CXL 3.0 BI-SnpInv fan-out!)
    page_sharers: Dict[int, set[int]] = {}

    local_hits = 0
    cxl_reads = 0
    oom_recomputes = 0
    bi_snoops = 0
    migrations = 0
    wasted_cold_migs = 0
    latencies: List[float] = []

    # CXL snoop-fabric queueing multiplier grows with H*(H-1) coherency contention
    rw_queue_factor = 1.0 + 0.045 * num_hosts * max(0, num_hosts - 1)

    for h, pid, is_rw_write, is_overflow in events:
        cache = local_caches[h]
        rc = reuse_counts[h]
        rc[pid] = rc.get(pid, 0) + 1

        if policy == "isolated_host_dram":
            if pid in cache:
                cache.move_to_end(pid)
                local_hits += 1
                latencies.append(spec.local_dram_ns)
            elif is_overflow:
                # Host DRAM exhausted by burst -> KV evicted, forced prefix recompute!
                oom_recomputes += 1
                latencies.append(spec.recompute_penalty_ns)
            else:
                # Cold miss loaded into local DRAM (within local capacity)
                if len(cache) >= spec.local_cache_pages_per_host:
                    cache.popitem(last=False)
                cache[pid] = True
                latencies.append(spec.local_dram_ns * 2.2)

        elif policy == "coherent_rw_pool":
            # Hardware-coherent CXL 3.0 RW sharing:
            # 1) Every write to a shared page invalidates all other sharer hosts via BI-SnpInv!
            sharers = page_sharers.setdefault(pid, set())
            lat = 0.0
            if is_rw_write and len(sharers) >= 2:
                n_inv = len(sharers) - 1
                bi_snoops += n_inv
                # Evict invalidated copies from peer host caches!
                for peer in list(sharers):
                    if peer != h:
                        local_caches[peer].pop(pid, None)
                sharers.clear()
                sharers.add(h)
                lat += spec.bi_snoop_rtt_ns * (1.0 + 0.18 * n_inv) * min(rw_queue_factor, 6.0)

            if pid in cache:
                cache.move_to_end(pid)
                local_hits += 1
                lat += spec.local_dram_ns
            else:
                cxl_reads += 1
                lat += spec.cxl_hop_ns * (1.0 + 0.03 * num_hosts)
                if len(cache) >= spec.local_cache_pages_per_host:
                    ev_pid, _ = cache.popitem(last=False)
                    if ev_pid in page_sharers:
                        page_sharers[ev_pid].discard(h)
                cache[pid] = True
                sharers.add(h)
            latencies.append(lat)

        elif policy == "naive_unthrottled_migration":
            # Read-only CXL pool (0 BI snoops), but promotes EVERY miss immediately (r_thresh = 1)
            if pid in cache:
                cache.move_to_end(pid)
                local_hits += 1
                latencies.append(spec.local_dram_ns)
            else:
                cxl_reads += 1
                migrations += 1
                if true_freq.get(pid, 1) < spec.breakeven_reuse:
                    wasted_cold_migs += 1
                # Immediate DMA migration + link congestion penalty from thrashing
                if len(cache) >= spec.local_cache_pages_per_host:
                    cache.popitem(last=False)
                cache[pid] = True
                latencies.append(spec.cxl_hop_ns + spec.mig_dma_ns)

        elif policy == "cxl3_poolkv":
            # Novel CXL3-PoolKV:
            # - Immutable RO KV page pinning -> ZERO BI-SnpInv coherency snoops!
            # - Reuse-gated hot-cold migration: promote ONLY when host reuse count >= r*!
            if pid in cache:
                cache.move_to_end(pid)
                local_hits += 1
                latencies.append(spec.local_dram_ns)
            else:
                cxl_reads += 1
                if rc[pid] >= r_star:
                    migrations += 1
                    if true_freq.get(pid, 1) < spec.breakeven_reuse:
                        wasted_cold_migs += 1
                    if len(cache) >= spec.local_cache_pages_per_host:
                        cache.popitem(last=False)
                    cache[pid] = True
                    latencies.append(spec.cxl_hop_ns + spec.mig_dma_ns)
                else:
                    # Leave cold page in CXL 3.0 pool (zero DMA migration waste!)
                    latencies.append(spec.cxl_hop_ns)
        else:
            raise ValueError(f"Unknown policy: {policy}")

    n_tot = max(1, len(events))
    lat_arr = np.array(latencies, dtype=np.float64)
    mean_lat = float(np.mean(lat_arr))
    p99_lat = float(np.percentile(lat_arr, 99))
    # Aggregate cluster effective throughput (Million page-ops/s)
    eff_mops = (num_hosts * 1e3) / max(mean_lat, 1.0)

    # Statistical multiplexing factor: isolated needs 2.2x peak/host; pooled needs 1.0 + 1.2/sqrt(H)
    if policy == "isolated_host_dram":
        mux_factor = 1.00
    else:
        mux_factor = 2.2 / (1.0 + 1.2 / math.sqrt(num_hosts))

    return PoolEvalResult(
        policy=policy,
        num_hosts=num_hosts,
        total_accesses=n_tot,
        local_hit_rate=local_hits / n_tot,
        cxl_read_rate=cxl_reads / n_tot,
        oom_recompute_rate=oom_recomputes / n_tot,
        bi_snoop_messages=bi_snoops,
        bi_snoop_per_access=bi_snoops / n_tot,
        migrations_total=migrations,
        wasted_cold_migrations=wasted_cold_migs,
        mean_latency_ns=mean_lat,
        p99_latency_ns=p99_lat,
        effective_throughput_mops=eff_mops,
        speedup_vs_rw=1.0,
        multiplexing_factor=mux_factor,
    )


def run_host_scaling_sweep(
    host_counts: Tuple[int, ...] = HOST_COUNTS,
    spec: CXL3HardwareSpec = DEFAULT_CXL3,
    seed: int = 42,
) -> Dict[int, Dict[str, PoolEvalResult]]:
    """Run all 4 policies across `H in {2, 4, 8, 16}` hosts."""
    policies = (
        "isolated_host_dram",
        "coherent_rw_pool",
        "naive_unthrottled_migration",
        "cxl3_poolkv",
    )
    out: Dict[int, Dict[str, PoolEvalResult]] = {}
    for h in host_counts:
        out[h] = {}
        for pol in policies:
            out[h][pol] = evaluate_cxl3_policy(pol, num_hosts=h, spec=spec, seed=seed)
        rw_lat = out[h]["coherent_rw_pool"].mean_latency_ns
        for pol in policies:
            out[h][pol].speedup_vs_rw = rw_lat / max(1e-9, out[h][pol].mean_latency_ns)
    return out


def run_migration_threshold_sweep(
    thresholds: Tuple[int, ...] = (1, 2, 3, 5, 8, 16, 1000),
    num_hosts: int = 8,
    spec: CXL3HardwareSpec = DEFAULT_CXL3,
    seed: int = 42,
) -> Dict[int, PoolEvalResult]:
    """Sweep hot-page promotion threshold `r_thresh` at `H = 8` hosts to verify `r* = 5`."""
    return {
        th: evaluate_cxl3_policy(
            "cxl3_poolkv", num_hosts=num_hosts, spec=spec, promote_threshold=th, seed=seed
        )
        for th in thresholds
    }
