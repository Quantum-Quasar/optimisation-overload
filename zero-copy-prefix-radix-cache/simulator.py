"""Deterministic multi-tenant workload simulator and experiment sweeps for
`zero-copy-prefix-radix-cache` (Wave 18).

Runs:
1. Main 4-way policy comparison (No Cache vs Global-Lock Radix+LRU vs Flat Hash vs TenantGuard-RadixKV).
2. Page granularity sweep (`P in [16, 32, 64, 128, 256]`) finding optimal `P*` and `P=256` fragmentation wall.
3. Noisy-neighbor burst sweep pinpointing global LRU system-prompt wipe `breaks_at`.
4. QPS lock-contention sweep (`20..300 QPS`) pinpointing global mutex stall & speedup inversion `breaks_at`.
5. Partial-prefix alignment sweep quantifying Flat Hash hit-rate collapse vs Radix CoW splitting.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from radix_tree import (
    FlatHashPrefixCache,
    GlobalLockRadixCache,
    NoPrefixCache,
    TenantGuardRadixKV,
)
from roofline_model import (
    DEFAULT_SPEC,
    ServingHardwareSpec,
    compute_lock_wait_ms,
    compute_prefill_compute_ms,
)

PAGE_SIZES: Tuple[int, ...] = (16, 32, 64, 128, 256)
QPS_LEVELS: Tuple[int, ...] = (20, 50, 100, 150, 180, 210, 225, 260, 300)


@dataclass(frozen=True)
class WorkloadRequest:
    step: int
    tenant_id: int
    is_noisy: bool
    tokens: Tuple[int, ...]
    sys_prefix_len: int
    shared_prefix_len: int


@dataclass
class PolicySummary:
    policy: str
    page_size: int
    qps: float
    total_requests: int
    compliant_requests: int
    overall_hit_rate: float
    compliant_hit_rate: float
    sys_prompt_survival_rate: float
    parity_mismatches: int
    zero_copy_reused_pages: int
    cow_splits: int
    total_evictions: int
    victim_evictions: int
    fragmentation_pct: float
    mean_compute_ms: float
    mean_lock_wait_ms: float
    mean_ttft_ms: float
    p99_ttft_ms: float
    compliant_mean_ttft_ms: float
    lock_rho: float
    lock_saturated: bool
    speedup_vs_no_cache: float


def generate_multi_tenant_trace(
    num_requests: int = 240,
    num_tenants: int = 8,
    noisy_fraction: float = 0.45,
    sys_len: int = 220,
    rag_len: int = 200,
    turn_len: int = 120,
    noisy_len: int = 540,
    seed: int = 42,
) -> List[WorkloadRequest]:
    """Generate deterministic multi-tenant agentic/RAG prefix trace.

    - Tenants `0 .. num_tenants - 2` are compliant multi-turn RAG tenants sharing
      a `sys_len`-token system prompt and 2 `rag_len`-token document prefixes,
      followed by a unique `turn_len`-token user turn.
    - Tenant `num_tenants - 1` is a noisy neighbor bursting unique `noisy_len`-token
      non-repeating sequences at rate `noisy_fraction` after a short warmup.
    """
    rng = random.Random(seed)
    compliant_tenants = max(1, num_tenants - 1)
    noisy_tenant = num_tenants - 1

    # Unique disjoint token ranges per tenant so cross-tenant prefixes never collide
    sys_prompts: Dict[int, Tuple[int, ...]] = {}
    rag_docs: Dict[Tuple[int, int], Tuple[int, ...]] = {}
    for t in range(compliant_tenants):
        base = (t + 1) * 100_000
        sys_prompts[t] = tuple(base + i for i in range(sys_len))
        for d in range(2):
            dbase = base + 20_000 + d * 10_000
            rag_docs[(t, d)] = tuple(dbase + i for i in range(rag_len))

    requests: List[WorkloadRequest] = []
    warmup_steps = compliant_tenants * 2  # Warm each compliant tenant's 2 branches

    for step in range(num_requests):
        if step < warmup_steps:
            t = step % compliant_tenants
            d = (step // compliant_tenants) % 2
            tbase = (t + 1) * 100_000 + 50_000 + step * 1_000
            turn = tuple(tbase + i for i in range(turn_len))
            tokens = sys_prompts[t] + rag_docs[(t, d)] + turn
            requests.append(
                WorkloadRequest(
                    step=step,
                    tenant_id=t,
                    is_noisy=False,
                    tokens=tokens,
                    sys_prefix_len=sys_len,
                    shared_prefix_len=sys_len + rag_len,
                )
            )
        elif rng.random() < noisy_fraction:
            # Noisy neighbor unique uncacheable request
            nbase = 9_000_000 + step * 1_000
            tokens = tuple(nbase + i for i in range(noisy_len))
            requests.append(
                WorkloadRequest(
                    step=step,
                    tenant_id=noisy_tenant,
                    is_noisy=True,
                    tokens=tokens,
                    sys_prefix_len=0,
                    shared_prefix_len=0,
                )
            )
        else:
            t = rng.randrange(compliant_tenants)
            d = rng.randrange(2)
            tbase = (t + 1) * 100_000 + 50_000 + step * 1_000
            turn = tuple(tbase + i for i in range(turn_len))
            tokens = sys_prompts[t] + rag_docs[(t, d)] + turn
            requests.append(
                WorkloadRequest(
                    step=step,
                    tenant_id=t,
                    is_noisy=False,
                    tokens=tokens,
                    sys_prefix_len=sys_len,
                    shared_prefix_len=sys_len + rag_len,
                )
            )

    return requests


def evaluate_policy(
    policy: str,
    trace: List[WorkloadRequest],
    max_tokens: int = 8192,
    page_size: int = 32,
    qps: float = 180.0,
    num_tenants: int = 8,
    num_shards: int = 16,
    min_quota_tokens: int = 640,
    spec: ServingHardwareSpec = DEFAULT_SPEC,
) -> PolicySummary:
    """Run `policy` on `trace` and compute exact hit rates, parity, fragmentation, and TTFT."""
    if policy == "no_cache":
        cache = NoPrefixCache(max_tokens=max_tokens, page_size=page_size)
    elif policy == "flat_hash":
        cache = FlatHashPrefixCache(
            max_tokens=max_tokens, page_size=page_size, flat_block_size=max(256, page_size)
        )
    elif policy == "global_lock_radix_lru":
        cache = GlobalLockRadixCache(max_tokens=max_tokens, page_size=page_size)
    elif policy == "tenant_guard_radix_kv":
        cache = TenantGuardRadixKV(
            max_tokens=max_tokens,
            page_size=page_size,
            num_tenants=num_tenants,
            num_shards=num_shards,
            min_quota_tokens_per_tenant=min_quota_tokens,
        )
    else:
        raise ValueError(f"Unknown policy: {policy}")

    # Skip warmup steps when scoring steady-state hit rate / survival
    warmup = max(1, (num_tenants - 1) * 2)

    parity_mismatches = 0
    zero_copy_pages = 0
    cow_splits = 0
    total_evictions = 0
    victim_evictions = 0
    writes = 0

    all_matched = 0
    all_total = 0
    comp_matched = 0
    comp_total = 0
    comp_sys_survived = 0
    comp_count = 0

    compute_times: List[float] = []
    comp_compute_times: List[float] = []
    frag_samples: List[float] = []

    for req in trace:
        res = cache.lookup_and_insert(req.tenant_id, req.tokens, req.step)
        if not res.parity_ok:
            parity_mismatches += 1
        zero_copy_pages += res.zero_copy_reused_pages
        cow_splits += res.cow_splits
        total_evictions += res.evicted_pages
        victim_evictions += res.victim_evictions
        if res.is_write:
            writes += 1

        if req.step >= warmup:
            all_matched += res.matched_tokens
            all_total += res.prompt_len
            c_ms = compute_prefill_compute_ms(
                res.prompt_len, res.matched_tokens, page_size, spec
            )
            compute_times.append(c_ms)
            if not req.is_noisy:
                comp_count += 1
                comp_matched += res.matched_tokens
                comp_total += res.prompt_len
                comp_compute_times.append(c_ms)
                if res.matched_tokens >= req.sys_prefix_len:
                    comp_sys_survived += 1
            if res.used_pages_snapshot > 0:
                frag_samples.append(
                    res.wasted_slots_snapshot / (res.used_pages_snapshot * page_size)
                )

    write_frac = writes / max(1, len(trace))

    # Calibrated lock-contention parameters
    if policy == "no_cache":
        lock_wait_ms, rho, saturated = (0.0, 0.0, False)
    elif policy == "global_lock_radix_lru":
        # Global mutex holds lock across radix walk + CoW split + global LRU eviction
        evict_penalty_ms = 0.015 * (total_evictions / max(1, len(trace)))
        t_cs_ms = 4.2 + evict_penalty_ms
        lock_wait_ms, rho, saturated = compute_lock_wait_ms(
            qps=qps,
            num_shards=1,
            critical_section_ms=t_cs_ms,
            write_fraction=1.0,
            lock_free_reads=False,
        )
    elif policy == "flat_hash":
        # Coarse global hash-table lock (faster per-op than radix walk, still single-mutex)
        t_cs_ms = 1.6
        lock_wait_ms, rho, saturated = compute_lock_wait_ms(
            qps=qps,
            num_shards=1,
            critical_section_ms=t_cs_ms,
            write_fraction=1.0,
            lock_free_reads=False,
        )
    else:
        # TenantGuard-RadixKV: S shards + lock-free RCU reads + fine-grained per-shard CAS writes
        t_cs_ms = 0.75
        lock_wait_ms, rho, saturated = compute_lock_wait_ms(
            qps=qps,
            num_shards=num_shards,
            critical_section_ms=t_cs_ms,
            write_fraction=max(0.1, write_frac),
            lock_free_reads=True,
        )

    ttfts = [c + lock_wait_ms for c in compute_times]
    comp_ttfts = [c + lock_wait_ms for c in comp_compute_times]
    ttfts_sorted = sorted(ttfts)
    p99_idx = min(len(ttfts_sorted) - 1, int(math.ceil(0.99 * len(ttfts_sorted))) - 1)

    mean_compute = sum(compute_times) / max(1, len(compute_times))
    mean_ttft = sum(ttfts) / max(1, len(ttfts))
    p99_ttft = ttfts_sorted[p99_idx] if ttfts_sorted else 0.0
    comp_mean_ttft = sum(comp_ttfts) / max(1, len(comp_ttfts))
    frag_pct = 100.0 * (sum(frag_samples) / max(1, len(frag_samples)))

    return PolicySummary(
        policy=policy,
        page_size=page_size,
        qps=qps,
        total_requests=len(compute_times),
        compliant_requests=comp_count,
        overall_hit_rate=all_matched / max(1, all_total),
        compliant_hit_rate=comp_matched / max(1, comp_total),
        sys_prompt_survival_rate=comp_sys_survived / max(1, comp_count),
        parity_mismatches=parity_mismatches,
        zero_copy_reused_pages=zero_copy_pages,
        cow_splits=cow_splits,
        total_evictions=total_evictions,
        victim_evictions=victim_evictions,
        fragmentation_pct=frag_pct,
        mean_compute_ms=mean_compute,
        mean_lock_wait_ms=lock_wait_ms,
        mean_ttft_ms=mean_ttft,
        p99_ttft_ms=p99_ttft,
        compliant_mean_ttft_ms=comp_mean_ttft,
        lock_rho=rho,
        lock_saturated=saturated,
        speedup_vs_no_cache=1.0,
    )


def run_main_comparison(
    page_size: int = 32,
    qps: float = 180.0,
    max_tokens: int = 8192,
    noisy_fraction: float = 0.45,
    seed: int = 42,
) -> Dict[str, PolicySummary]:
    """Compare all 4 policies head-to-head on identical multi-tenant noisy-neighbor trace."""
    trace = generate_multi_tenant_trace(
        num_requests=240,
        num_tenants=8,
        noisy_fraction=noisy_fraction,
        seed=seed,
    )
    policies = (
        "no_cache",
        "global_lock_radix_lru",
        "flat_hash",
        "tenant_guard_radix_kv",
    )
    results: Dict[str, PolicySummary] = {}
    for pol in policies:
        results[pol] = evaluate_policy(
            policy=pol,
            trace=trace,
            max_tokens=max_tokens,
            page_size=page_size,
            qps=qps,
        )
    base_ttft = results["no_cache"].compliant_mean_ttft_ms
    for pol in results:
        results[pol].speedup_vs_no_cache = base_ttft / max(
            1e-9, results[pol].compliant_mean_ttft_ms
        )
    return results


def run_page_granularity_sweep(
    page_sizes: Tuple[int, ...] = PAGE_SIZES,
    qps: float = 180.0,
    max_tokens: int = 8192,
    seed: int = 42,
) -> Dict[int, PolicySummary]:
    """Sweep page size `P in [16, 32, 64, 128, 256]` on `TenantGuard-RadixKV`."""
    trace = generate_multi_tenant_trace(
        num_requests=240,
        num_tenants=8,
        noisy_fraction=0.45,
        seed=seed,
    )
    out: Dict[int, PolicySummary] = {}
    base_no_cache = evaluate_policy(
        "no_cache", trace, max_tokens=max_tokens, page_size=32, qps=qps
    ).compliant_mean_ttft_ms
    for p in page_sizes:
        res = evaluate_policy(
            policy="tenant_guard_radix_kv",
            trace=trace,
            max_tokens=max_tokens,
            page_size=p,
            qps=qps,
        )
        res.speedup_vs_no_cache = base_no_cache / max(1e-9, res.compliant_mean_ttft_ms)
        out[p] = res
    return out


def run_noisy_neighbor_sweep(
    noisy_fractions: Tuple[float, ...] = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75),
    page_size: int = 32,
    qps: float = 120.0,
    max_tokens: int = 8192,
    seed: int = 42,
) -> Dict[float, Dict[str, PolicySummary]]:
    """Sweep noisy-neighbor traffic share to find Global-LRU system-prompt wipe `breaks_at`."""
    out: Dict[float, Dict[str, PolicySummary]] = {}
    for nf in noisy_fractions:
        trace = generate_multi_tenant_trace(
            num_requests=240,
            num_tenants=8,
            noisy_fraction=nf,
            seed=seed,
        )
        base = evaluate_policy("no_cache", trace, max_tokens=max_tokens, page_size=page_size, qps=qps)
        gl = evaluate_policy(
            "global_lock_radix_lru", trace, max_tokens=max_tokens, page_size=page_size, qps=qps
        )
        tg = evaluate_policy(
            "tenant_guard_radix_kv", trace, max_tokens=max_tokens, page_size=page_size, qps=qps
        )
        gl.speedup_vs_no_cache = base.compliant_mean_ttft_ms / max(1e-9, gl.compliant_mean_ttft_ms)
        tg.speedup_vs_no_cache = base.compliant_mean_ttft_ms / max(1e-9, tg.compliant_mean_ttft_ms)
        out[nf] = {"no_cache": base, "global_lock_radix_lru": gl, "tenant_guard_radix_kv": tg}
    return out


def run_qps_contention_sweep(
    qps_levels: Tuple[int, ...] = QPS_LEVELS,
    page_size: int = 32,
    max_tokens: int = 8192,
    seed: int = 42,
) -> Dict[int, Dict[str, PolicySummary]]:
    """Sweep arrival QPS to find global mutex saturation & speedup inversion `breaks_at`."""
    trace = generate_multi_tenant_trace(
        num_requests=240,
        num_tenants=8,
        noisy_fraction=0.35,
        seed=seed,
    )
    out: Dict[int, Dict[str, PolicySummary]] = {}
    for q in qps_levels:
        base = evaluate_policy("no_cache", trace, max_tokens=max_tokens, page_size=page_size, qps=float(q))
        gl = evaluate_policy(
            "global_lock_radix_lru", trace, max_tokens=max_tokens, page_size=page_size, qps=float(q)
        )
        tg = evaluate_policy(
            "tenant_guard_radix_kv", trace, max_tokens=max_tokens, page_size=page_size, qps=float(q)
        )
        gl.speedup_vs_no_cache = base.compliant_mean_ttft_ms / max(1e-9, gl.compliant_mean_ttft_ms)
        tg.speedup_vs_no_cache = base.compliant_mean_ttft_ms / max(1e-9, tg.compliant_mean_ttft_ms)
        out[q] = {"no_cache": base, "global_lock_radix_lru": gl, "tenant_guard_radix_kv": tg}
    return out
