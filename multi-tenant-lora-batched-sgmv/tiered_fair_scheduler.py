"""Three-Tier SRAM/HBM/PCIe Multi-Tenant LoRA Serving Simulator & Fair Scheduler.

Implements:
- Novel Algorithm 2 (`DualTier-CSF-DRF`): Coupled SRAM/L2-persistent + HBM-pinned
  utility-density adapter placement, bounded-window prefix-aware coalescing, and
  Deficit-Bounded Tail-SLO Fair Scheduling.
- Strong Baseline (`S-LoRA-MBGMM-LRU`): Zero-padding heterogeneous MBGMM with
  HBM LRU pool (no SRAM pinning, no prefix coalescing, FIFO batching).
- Dead End 1 (`Uniform-Pad64-BGMV`): Uniform r_max=64 padded BGMV with HBM LRU.
- Dead End 2 (`Greedy-SRAM-NoFairness`): Greedy SRAM/HBM hit + prefix-affinity
  batching without tail-SLO slack guard or fair-share deficit bounds (starves
  cold / high-rank tenants).
- Dead End 3 (`Static-HBM-LRU-NoSRAM`): Standard HBM LRU eviction with cyclic
  working-set thrashing and zero SRAM/prefix optimization.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple
import numpy as np


@dataclass(frozen=True)
class GPUHardwareSpec:
    """Analytical hardware roofline spec for 3-tier adapter residency."""

    name: str
    bw_sram_gbps: float      # On-chip L2/SRAM persistent bandwidth (GB/s)
    bw_hbm_gbps: float       # HBM3/HBM3e bandwidth (GB/s)
    bw_pcie_gbps: float      # Host-to-Device PCIe Gen5 bandwidth (GB/s)
    t_dma_fixed_ms: float    # Fixed PCIe DMA launch latency per adapter swap (ms)
    sram_cap_mb: float       # Persistent L2/SRAM adapter cache budget (MB)
    hbm_cap_mb: float        # Dedicated HBM LoRA adapter pool budget (MB)
    base_step_ms: float      # Base model projection step time per micro-batch (ms)
    base_prefill_ms_per_tok: float  # Base prefill time per token (ms/tok)
    flops_tflops: float      # Effective FP16/BF16 Tensor Core TFLOPS


H100_SXM5 = GPUHardwareSpec(
    name="H100-SXM5-80GB",
    bw_sram_gbps=12000.0,
    bw_hbm_gbps=3350.0,
    bw_pcie_gbps=64.0,
    t_dma_fixed_ms=0.18,
    sram_cap_mb=32.0,
    hbm_cap_mb=2048.0,
    base_step_ms=1.60,
    base_prefill_ms_per_tok=0.012,
    flops_tflops=989.0,
)

B200_SXM = GPUHardwareSpec(
    name="B200-SXM-192GB",
    bw_sram_gbps=20000.0,
    bw_hbm_gbps=8000.0,
    bw_pcie_gbps=128.0,
    t_dma_fixed_ms=0.14,
    sram_cap_mb=64.0,
    hbm_cap_mb=4096.0,
    base_step_ms=0.95,
    base_prefill_ms_per_tok=0.006,
    flops_tflops=2250.0,
)


@dataclass(frozen=True)
class AdapterProfile:
    adapter_id: int
    tenant_id: int
    rank: int
    size_mb: float
    arrival_rate: float  # estimated req/s


@dataclass(frozen=True)
class WorkloadRequest:
    req_id: int
    tenant_id: int
    adapter_id: int
    rank: int
    prefix_id: int
    prefix_len: int
    suffix_len: int
    arrival_ms: float
    slo_ttft_ms: float


@dataclass(frozen=True)
class ServingMetrics:
    policy: str
    throughput_tok_s: float
    mean_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    slo_attainment_pct: float
    jain_fairness: float
    cold_tenant_p99_ms: float
    sram_hit_rate: float
    hbm_hit_rate: float
    pcie_swap_rate: float
    prefix_coalesce_factor: float
    padding_waste_factor: float


def adapter_size_mb(rank: int, d_model: int = 4096, num_layers: int = 32, num_proj: int = 4) -> float:
    """Exact FP16 LoRA adapter footprint in MB (10^6 bytes)."""
    total_bytes = num_layers * num_proj * rank * (2 * d_model) * 2
    return total_bytes / 1e6


def compute_dual_tier_pinning(
    profiles: Sequence[AdapterProfile],
    hw: GPUHardwareSpec,
) -> Tuple[Set[int], Set[int]]:
    """Novel Algorithm 2a: Coupled 2-tier (SRAM + HBM) utility-density pinning.

    - Tier 0 (SRAM/L2 persistent): maximizes saved HBM-to-SRAM latency per MB:
        u_sram(a) = lambda_a * (1 / BW_hbm - 1 / BW_sram)
      Note: since bytes cancel in latency/size, pure arrival rate lambda_a orders
      SRAM utility density; ties broken by smaller size_mb for tighter packing.
    - Tier 1 (HBM pinned pool): maximizes saved PCIe swap time per MB:
        u_hbm(a) = lambda_a * (t_dma_fixed / size_mb + 1 / BW_pcie)
      Note: fixed DMA overhead t_dma_fixed makes small-rank hot adapters strictly
      higher utility density than large-rank adapters of equal arrival rate.
    """
    # Tier 0: SRAM pinning
    sram_sorted = sorted(
        profiles,
        key=lambda p: (
            p.arrival_rate * (1.0 / hw.bw_hbm_gbps - 1.0 / hw.bw_sram_gbps),
            -p.size_mb,
            -p.adapter_id,
        ),
        reverse=True,
    )
    sram_pinned: Set[int] = set()
    sram_used = 0.0
    for p in sram_sorted:
        if sram_used + p.size_mb <= hw.sram_cap_mb + 1e-9:
            sram_pinned.add(p.adapter_id)
            sram_used += p.size_mb

    # Tier 1: HBM pinning (includes SRAM-pinned adapters as resident in HBM backing store
    # plus additional high-density adapters up to hbm_cap_mb)
    hbm_pinned: Set[int] = set(sram_pinned)
    hbm_used = sram_used
    remaining = [p for p in profiles if p.adapter_id not in sram_pinned]
    hbm_sorted = sorted(
        remaining,
        key=lambda p: (
            p.arrival_rate * (hw.t_dma_fixed_ms / max(p.size_mb, 1e-6) + 1.0 / hw.bw_pcie_gbps),
            -p.size_mb,
            -p.adapter_id,
        ),
        reverse=True,
    )
    for p in hbm_sorted:
        if hbm_used + p.size_mb <= hw.hbm_cap_mb + 1e-9:
            hbm_pinned.add(p.adapter_id)
            hbm_used += p.size_mb

    return sram_pinned, hbm_pinned


def generate_multitenant_workload(
    num_requests: int = 1200,
    num_adapters: int = 240,
    zipf_s: float = 1.15,
    arrival_rate_rps: float = 180.0,
    prefix_share_prob: float = 0.65,
    num_shared_prefixes_per_adapter: int = 2,
    slo_ttft_ms: float = 80.0,
    seed: int = 2026,
) -> Tuple[List[AdapterProfile], List[WorkloadRequest]]:
    """Generate a realistic heterogeneous-rank Zipfian multi-tenant LoRA trace."""
    rng = np.random.default_rng(seed)
    ranks_choices = np.array([4, 8, 16, 32, 64])
    rank_probs = np.array([0.35, 0.30, 0.20, 0.10, 0.05])
    adapter_ranks = rng.choice(ranks_choices, size=num_adapters, p=rank_probs)
    # Ensure top adapters have heterogeneous ranks including r=4,8,16,32,64
    for i, r in enumerate([4, 8, 16, 8, 4, 32, 8, 4, 16, 64]):
        if i < num_adapters:
            adapter_ranks[i] = r

    # Zipfian popularity across adapters
    ranks_idx = np.arange(1, num_adapters + 1, dtype=np.float64)
    if zipf_s > 0.0:
        weights = 1.0 / np.power(ranks_idx, zipf_s)
    else:
        weights = np.ones(num_adapters, dtype=np.float64)
    probs = weights / weights.sum()

    # Group adapters into 12 tenants (top 3 hot tenants, 9 warm/cold tenants)
    profiles: List[AdapterProfile] = []
    for aid in range(num_adapters):
        if aid < 15:
            tid = aid % 3
        else:
            tid = 3 + ((aid - 15) % 9)
        sz = adapter_size_mb(int(adapter_ranks[aid]))
        profiles.append(
            AdapterProfile(
                adapter_id=aid,
                tenant_id=tid,
                rank=int(adapter_ranks[aid]),
                size_mb=sz,
                arrival_rate=float(arrival_rate_rps * probs[aid]),
            )
        )

    # Poisson arrivals with burstiness
    inter_arrivals_ms = rng.exponential(1000.0 / arrival_rate_rps, size=num_requests)
    arrivals_ms = np.cumsum(inter_arrivals_ms)
    chosen_aids = rng.choice(num_adapters, size=num_requests, p=probs)

    requests: List[WorkloadRequest] = []
    for i in range(num_requests):
        aid = int(chosen_aids[i])
        prof = profiles[aid]
        if rng.random() < prefix_share_prob:
            pid = aid * 10 + int(rng.integers(0, num_shared_prefixes_per_adapter))
            pref_len = 256
        else:
            pid = -1
            pref_len = 128
        suf_len = int(rng.integers(16, 48))
        requests.append(
            WorkloadRequest(
                req_id=i,
                tenant_id=prof.tenant_id,
                adapter_id=aid,
                rank=prof.rank,
                prefix_id=pid,
                prefix_len=pref_len,
                suffix_len=suf_len,
                arrival_ms=float(arrivals_ms[i]),
                slo_ttft_ms=slo_ttft_ms,
            )
        )
    return profiles, requests


def jain_fairness_index(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(arr == 0.0):
        return 1.0
    return float((arr.sum() ** 2) / (arr.size * np.sum(arr ** 2)))


def simulate_serving(
    profiles: Sequence[AdapterProfile],
    requests: Sequence[WorkloadRequest],
    hw: GPUHardwareSpec,
    policy: str,
    max_batch_size: int = 16,
    coalesce_window_ms: float = 4.0,
    slack_guard_ms: float = 28.0,
    r_max_pad: int = 64,
) -> ServingMetrics:
    """Deterministic discrete-event simulator for multi-tenant LoRA SGMV serving.

    Supported policies:
    - 'DualTier-CSF-DRF': Novel Algorithm 1+2 (SRAM+HBM pinning, prefix coalescing,
      zero-padding heterogeneous SGMV, Deficit-Bounded Tail-SLO Fair Scheduler).
    - 'S-LoRA-MBGMM-LRU': Strong baseline (zero-padding MBGMM, HBM LRU, FIFO).
    - 'Uniform-Pad64-BGMV': Dead End 1 (uniform r_max=64 padding, HBM LRU, FIFO).
    - 'Greedy-SRAM-NoFairness': Dead End 2 (SRAM+HBM pinning + greedy affinity batching
      with NO tail-SLO slack guard and NO fair-share deficit bound).
    - 'Static-HBM-LRU-NoSRAM': Dead End 3 (HBM LRU only, no SRAM tier, no prefix coalescing).
    """
    prof_by_id = {p.adapter_id: p for p in profiles}
    use_sram_tier = policy in ("DualTier-CSF-DRF", "Greedy-SRAM-NoFairness")
    use_prefix_coalesce = policy in ("DualTier-CSF-DRF", "Greedy-SRAM-NoFairness")
    use_pad64 = policy == "Uniform-Pad64-BGMV"
    use_fair_guard = policy == "DualTier-CSF-DRF"
    use_greedy_affinity = policy == "Greedy-SRAM-NoFairness"

    if use_sram_tier:
        sram_pinned, hbm_pinned = compute_dual_tier_pinning(profiles, hw)
    else:
        sram_pinned, hbm_pinned = set(), set()

    # Dynamic HBM LRU pool for unpinned adapters (or entire pool for LRU-only policies)
    pinned_mb = sum(prof_by_id[a].size_mb for a in hbm_pinned)
    # Reserve at least 15% of HBM pool as dynamic LRU scratch if pinned_mb is near cap
    if use_sram_tier and pinned_mb > 0.85 * hw.hbm_cap_mb:
        # Trim lowest-priority HBM-only pinned adapters to leave 15% dynamic buffer
        hbm_only = sorted(
            [a for a in hbm_pinned if a not in sram_pinned],
            key=lambda a: prof_by_id[a].arrival_rate / max(prof_by_id[a].size_mb, 1e-6),
        )
        while hbm_only and pinned_mb > 0.85 * hw.hbm_cap_mb:
            rem = hbm_only.pop(0)
            hbm_pinned.remove(rem)
            pinned_mb -= prof_by_id[rem].size_mb

    dynamic_hbm_cap_mb = max(hw.hbm_cap_mb - pinned_mb, 64.0)
    lru_cache: OrderedDict[int, float] = OrderedDict()
    lru_used_mb = 0.0

    # Pre-warm LRU cache with top adapters for LRU policies
    if not use_sram_tier:
        for p in sorted(profiles, key=lambda x: x.arrival_rate, reverse=True):
            if lru_used_mb + p.size_mb <= dynamic_hbm_cap_mb:
                lru_cache[p.adapter_id] = p.size_mb
                lru_used_mb += p.size_mb

    def access_adapter(aid: int) -> Tuple[str, float]:
        """Return (tier_hit, swap_latency_ms)."""
        nonlocal lru_used_mb
        if aid in sram_pinned:
            return "SRAM", 0.0
        if aid in hbm_pinned:
            return "HBM", 0.0
        if aid in lru_cache:
            lru_cache.move_to_end(aid)
            return "HBM", 0.0
        # PCIe miss -> evict LRU until fit
        sz = prof_by_id[aid].size_mb
        while lru_cache and (lru_used_mb + sz > dynamic_hbm_cap_mb):
            _, ev_sz = lru_cache.popitem(last=False)
            lru_used_mb -= ev_sz
        lru_cache[aid] = sz
        lru_used_mb += sz
        swap_ms = hw.t_dma_fixed_ms + (sz / (hw.bw_pcie_gbps * 1e3)) * 1e3  # MB / (MB/ms)
        return "PCIE", swap_ms

    # Discrete-event queue simulation
    pending: List[WorkloadRequest] = []
    req_idx = 0
    n_total = len(requests)
    now_ms = 0.0

    ttfts: List[float] = []
    tenant_ttfts: Dict[int, List[float]] = {}
    tenant_service_ms: Dict[int, float] = {}
    sram_hits = 0
    hbm_hits = 0
    pcie_swaps = 0
    total_tokens = 0
    uncoalesced_pref_tok = 0
    coalesced_pref_tok = 0
    actual_rank_tokens = 0
    executed_rank_tokens = 0

    while req_idx < n_total or pending:
        if not pending:
            now_ms = max(now_ms, requests[req_idx].arrival_ms)
        # Admit all requests arrived up to now_ms
        while req_idx < n_total and requests[req_idx].arrival_ms <= now_ms:
            pending.append(requests[req_idx])
            req_idx += 1

        # Bounded coalescing window for DualTier-CSF-DRF when queue is small and slack is healthy
        if use_fair_guard and len(pending) < max_batch_size and req_idx < n_total:
            min_slack = min(r.arrival_ms + r.slo_ttft_ms - now_ms for r in pending)
            if min_slack > slack_guard_ms:
                next_arr = requests[req_idx].arrival_ms
                if next_arr - now_ms <= coalesce_window_ms:
                    now_ms = next_arr
                    while req_idx < n_total and requests[req_idx].arrival_ms <= now_ms:
                        pending.append(requests[req_idx])
                        req_idx += 1

        # Select micro-batch up to max_batch_size
        if use_fair_guard:
            # Split into urgent (tail-SLO guard or high fair-share deficit) vs normal
            urgent: List[WorkloadRequest] = []
            normal: List[WorkloadRequest] = []
            avg_service = (
                sum(tenant_service_ms.values()) / max(len(tenant_service_ms), 1)
                if tenant_service_ms
                else 0.0
            )
            for r in pending:
                slack = (r.arrival_ms + r.slo_ttft_ms) - now_ms
                t_serv = tenant_service_ms.get(r.tenant_id, 0.0)
                if slack <= slack_guard_ms or (t_serv < 0.70 * avg_service and (now_ms - r.arrival_ms) > 10.0):
                    urgent.append(r)
                else:
                    normal.append(r)
            urgent.sort(key=lambda r: (r.arrival_ms + r.slo_ttft_ms, r.req_id))
            # Sort normal by (in_sram, in_hbm, prefix_group_freq, arrival_ms)
            pref_counts: Dict[Tuple[int, int], int] = {}
            for r in normal:
                if r.prefix_id >= 0:
                    k = (r.prefix_id, r.adapter_id)
                    pref_counts[k] = pref_counts.get(k, 0) + 1
            normal.sort(
                key=lambda r: (
                    1 if r.adapter_id in sram_pinned else 0,
                    1 if r.adapter_id in hbm_pinned else 0,
                    pref_counts.get((r.prefix_id, r.adapter_id), 0) if r.prefix_id >= 0 else 0,
                    -r.arrival_ms,
                ),
                reverse=True,
            )
            batch = (urgent + normal)[:max_batch_size]
        elif use_greedy_affinity:
            # Dead End 2: Always prioritize SRAM/HBM resident hot adapters & shared prefixes
            # regardless of waiting time / SLO slack -> starves cold/high-rank tenants!
            pref_counts = {}
            for r in pending:
                if r.prefix_id >= 0:
                    k = (r.prefix_id, r.adapter_id)
                    pref_counts[k] = pref_counts.get(k, 0) + 1
            pending.sort(
                key=lambda r: (
                    1 if r.adapter_id in sram_pinned else 0,
                    1 if r.adapter_id in hbm_pinned else 0,
                    pref_counts.get((r.prefix_id, r.adapter_id), 0) if r.prefix_id >= 0 else 0,
                    -r.rank,
                ),
                reverse=True,
            )
            batch = pending[:max_batch_size]
        else:
            # FIFO order for S-LoRA-MBGMM-LRU, Uniform-Pad64-BGMV, Static-HBM-LRU
            batch = pending[:max_batch_size]

        batch_ids = {r.req_id for r in batch}
        pending = [r for r in pending if r.req_id not in batch_ids]

        # Compute batch execution time (3-tier memory + prefix coalescing + rank padding)
        unique_adapters = sorted({r.adapter_id for r in batch})
        swap_ms_total = 0.0
        adapter_tiers: Dict[int, str] = {}
        for aid in unique_adapters:
            tier, sw = access_adapter(aid)
            adapter_tiers[aid] = tier
            swap_ms_total += sw
            if tier == "SRAM":
                sram_hits += 1
            elif tier == "HBM":
                hbm_hits += 1
            else:
                pcie_swaps += 1

        # Prefix coalescing accounting
        seen_prefixes: Set[Tuple[int, int]] = set()
        eff_pref_tokens = 0
        raw_pref_tokens = 0
        suf_tokens = 0
        lora_mem_ms = 0.0
        lora_compute_ms = 0.0

        for r in batch:
            raw_pref_tokens += r.prefix_len
            suf_tokens += r.suffix_len
            total_tokens += r.prefix_len + r.suffix_len

            if use_prefix_coalesce and r.prefix_id >= 0:
                pkey = (r.prefix_id, r.adapter_id)
                if pkey not in seen_prefixes:
                    seen_prefixes.add(pkey)
                    eff_pref_tokens += r.prefix_len
                    r_eff_pref = r.prefix_len
                else:
                    r_eff_pref = 0
            else:
                eff_pref_tokens += r.prefix_len
                r_eff_pref = r.prefix_len

            eff_tok = r_eff_pref + r.suffix_len
            exec_rank = r_max_pad if use_pad64 else r.rank
            actual_rank_tokens += (r.prefix_len + r.suffix_len) * r.rank
            executed_rank_tokens += (r.prefix_len + r.suffix_len) * exec_rank

            # LoRA compute FLOPs (32 layers * 4 projections * 2 * eff_tok * exec_rank * 2 * 4096)
            flops = 32 * 4 * 2 * eff_tok * exec_rank * (2 * 4096)
            lora_compute_ms += (flops / (hw.flops_tflops * 1e12)) * 1e3

        uncoalesced_pref_tok += raw_pref_tokens
        coalesced_pref_tok += eff_pref_tokens

        # Per-unique-adapter weight read latency (SRAM vs HBM bandwidth)
        for aid in unique_adapters:
            prof = prof_by_id[aid]
            sz_mb = adapter_size_mb(r_max_pad) if use_pad64 else prof.size_mb
            bw_gbps = hw.bw_sram_gbps if adapter_tiers[aid] == "SRAM" else hw.bw_hbm_gbps
            # MB / (GB/s) = ms
            lora_mem_ms += sz_mb / bw_gbps

        # Base model time + roof-lined LoRA time + PCIe swap overhead (partially overlapped: 75% exposed on miss)
        base_ms = hw.base_step_ms + hw.base_prefill_ms_per_tok * (eff_pref_tokens + suf_tokens)
        lora_ms = max(lora_mem_ms, lora_compute_ms)
        batch_ms = base_ms + lora_ms + 0.75 * swap_ms_total

        finish_ms = now_ms + batch_ms
        now_ms = finish_ms

        per_req_share = batch_ms / max(len(batch), 1)
        for r in batch:
            ttft = finish_ms - r.arrival_ms
            ttfts.append(ttft)
            tenant_ttfts.setdefault(r.tenant_id, []).append(ttft)
            tenant_service_ms[r.tenant_id] = tenant_service_ms.get(r.tenant_id, 0.0) + per_req_share

    ttft_arr = np.asarray(ttfts, dtype=np.float64)
    total_time_s = max((now_ms - requests[0].arrival_ms) / 1000.0, 1e-6)
    throughput = float(total_tokens) / total_time_s
    slo_att = 100.0 * float(np.mean(ttft_arr <= requests[0].slo_ttft_ms))

    # Per-tenant inverse mean TTFT (SLO-normalized service rate) for Jain's fairness
    tenant_scores = [
        1.0 / max(float(np.mean(vals)), 1e-3)
        for tid, vals in sorted(tenant_ttfts.items())
    ]
    fairness = jain_fairness_index(tenant_scores)

    # Cold tenants are tenants 3..11
    cold_ttfts = [v for tid, vals in tenant_ttfts.items() if tid >= 3 for v in vals]
    cold_p99 = float(np.percentile(cold_ttfts, 99)) if cold_ttfts else float(np.percentile(ttft_arr, 99))

    total_accesses = max(sram_hits + hbm_hits + pcie_swaps, 1)
    return ServingMetrics(
        policy=policy,
        throughput_tok_s=throughput,
        mean_ttft_ms=float(np.mean(ttft_arr)),
        p95_ttft_ms=float(np.percentile(ttft_arr, 95)),
        p99_ttft_ms=float(np.percentile(ttft_arr, 99)),
        slo_attainment_pct=slo_att,
        jain_fairness=fairness,
        cold_tenant_p99_ms=cold_p99,
        sram_hit_rate=float(sram_hits) / total_accesses,
        hbm_hit_rate=float(sram_hits + hbm_hits) / total_accesses,
        pcie_swap_rate=float(pcie_swaps) / total_accesses,
        prefix_coalesce_factor=float(uncoalesced_pref_tok) / max(coalesced_pref_tok, 1),
        padding_waste_factor=float(executed_rank_tokens) / max(actual_rank_tokens, 1),
    )


def run_cyclic_thrashing_stress(
    cache_capacity: int = 16,
    cycles: int = 10,
) -> Dict[str, float]:
    """Demonstrate Dead End 3 (LRU cyclic thrashing on W = C + 1 working set)."""
    working_set = cache_capacity + 1
    sequence = [i % working_set for i in range(working_set * cycles)]

    # LRU
    lru: OrderedDict[int, None] = OrderedDict()
    lru_hits = 0
    for aid in sequence:
        if aid in lru:
            lru_hits += 1
            lru.move_to_end(aid)
        else:
            if len(lru) >= cache_capacity:
                lru.popitem(last=False)
            lru[aid] = None

    # Pinning C adapters (DualTier-CSF-DRF steady-state)
    pinned = set(range(cache_capacity))
    pin_hits = sum(1 for aid in sequence if aid in pinned)

    return {
        "working_set": float(working_set),
        "cache_capacity": float(cache_capacity),
        "lru_hit_rate": lru_hits / float(len(sequence)),
        "pinned_hit_rate": pin_hits / float(len(sequence)),
        "swap_reduction_factor": float(len(sequence) - lru_hits) / max(float(len(sequence) - pin_hits), 1.0),
    }
