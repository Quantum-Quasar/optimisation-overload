"""Deterministic discrete-event 3-tier KV-cache memory-hierarchy simulator.

Tracks per-tier disjoint occupancy (Tier 0 HBM3e, Tier 1 Host DRAM / CXL 3.0,
Tier 2 Gen5 NVMe SSD), exact capacity conservation, PCIe/CXL/NVMe bandwidth
queueing delays, layer-lookahead prefetch overlap, fetch-vs-recompute routing,
TTFT, p50/p95/p99 ITL, SLO attainment, and NVMe write amplification (bytes written).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Set

from hardware_model import HardwareProfile, LLAMA3_70B_FP8, ModelKVSpec
from policies import (
    PageRuntimeStats,
    PolicyConfig,
    compute_effective_lookahead,
    select_eviction_victim,
    should_admit_to_nvme,
)
from workloads import WorkloadTrace


@dataclass(frozen=True)
class TierCapacities:
    """Logical page capacities for the 3-tier hierarchy (disjoint sets)."""

    hbm_pages: int = 36
    dram_pages: int = 96
    nvme_pages: int = 600


@dataclass(frozen=True)
class SimulationResult:
    """Comprehensive deterministic telemetry from a 3-tier simulation run."""

    policy_name: str
    hardware_name: str
    workload_name: str
    num_requests: int
    # Hit breakdown across all page accesses
    total_page_accesses: int
    hbm_hits: int
    dram_hits: int
    nvme_hits: int
    recompute_misses: int
    nvme_skipped_for_recompute: int
    # Latency metrics (milliseconds)
    mean_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    mean_itl_ms: float
    p95_itl_ms: float
    p99_itl_ms: float
    # SLO attainment (ITL <= 50 ms, TTFT <= 2000 ms)
    itl_slo_attainment: float
    ttft_slo_attainment: float
    # Bandwidth & NVMe endurance telemetry (GB)
    dram_read_gb: float
    nvme_read_gb: float
    nvme_write_gb: float
    nvme_admitted_pages: int
    nvme_filtered_pages: int
    # Conservation & invariant checks
    max_total_resident: int
    total_capacity: int
    capacity_conserved: bool
    disjoint_tiers_verified: bool

    @property
    def hbm_hit_rate(self) -> float:
        return self.hbm_hits / max(1, self.total_page_accesses)

    @property
    def dram_hit_rate(self) -> float:
        return self.dram_hits / max(1, self.total_page_accesses)

    @property
    def nvme_hit_rate(self) -> float:
        return self.nvme_hits / max(1, self.total_page_accesses)


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def run_simulation(
    trace: WorkloadTrace,
    hw: HardwareProfile,
    policy: PolicyConfig,
    caps: TierCapacities = TierCapacities(),
    model: ModelKVSpec = LLAMA3_70B_FP8,
    itl_slo_ms: float = 50.0,
    ttft_slo_ms: float = 2000.0,
) -> SimulationResult:
    """Runs a deterministic discrete-event simulation of `trace` on `hw` with `policy`."""
    tier0: Set[int] = set()  # HBM3e
    tier1: Set[int] = set()  # Host DRAM / CXL 3.0
    tier2: Set[int] = set()  # Gen5 NVMe SSD

    stats_map: Dict[int, PageRuntimeStats] = {
        pid: PageRuntimeStats(page_id=pid) for pid in trace.pages
    }
    session_turn_counts: Dict[int, int] = {}
    next_use_cursor: Dict[int, int] = {}

    # Effective HBM capacity (reduced severely if unbounded over-aggressive prefetch pollutes HBM)
    if policy.pollute_hbm_unbounded and policy.enable_lookahead_prefetch:
        delta_val = policy.fixed_lookahead_delta or 18
        mispred_frac = 1.0 - policy.prefetch_accuracy
        pollute_pages = min(
            caps.hbm_pages - 4,
            int(math.ceil(caps.hbm_pages * min(0.75, 0.03 * delta_val * (1.0 + mispred_frac)))),
        )
        effective_hbm_cap = max(4, caps.hbm_pages - pollute_pages)
    else:
        # Bounded ring-buffer staging consumes at most 1-2 slots when prefetching
        reserve = 1 if policy.enable_lookahead_prefetch else 0
        effective_hbm_cap = max(4, caps.hbm_pages - reserve)

    total_accesses = 0
    hbm_hits = 0
    dram_hits = 0
    nvme_hits = 0
    recompute_misses = 0
    nvme_skipped_for_recompute = 0

    dram_read_bytes = 0
    nvme_read_bytes = 0
    nvme_write_bytes = 0
    nvme_admitted_pages = 0
    nvme_filtered_pages = 0

    ttft_ms_list: List[float] = []
    itl_ms_list: List[float] = []

    max_total_resident = 0
    capacity_conserved = True
    disjoint_tiers_verified = True

    # Online EWMA of global page reuse rate (0.0 on zero-reuse traffic)
    global_reuse_ewma = 0.0

    # Link queueing state (shared PCIe/NVMe bus congestion in microseconds)
    nvme_write_queue_us = 0.0
    prev_arrival_us = 0.0

    def _demote_from_tier1(step_idx: int, pinned: Set[int]) -> None:
        nonlocal nvme_write_bytes, nvme_admitted_pages, nvme_filtered_pages, nvme_write_queue_us
        while len(tier1) >= caps.dram_pages:
            victim = select_eviction_victim(
                policy,
                tier1,
                1,
                trace.pages,
                stats_map,
                session_turn_counts,
                global_reuse_ewma,
                step_idx,
                hw,
                model,
                trace,
                next_use_cursor,
                pinned,
            )
            tier1.remove(victim)
            meta = trace.pages[victim]
            if should_admit_to_nvme(
                policy, meta, stats_map[victim], session_turn_counts, global_reuse_ewma, step_idx, hw, model
            ):
                if len(tier2) >= caps.nvme_pages:
                    v2 = select_eviction_victim(
                        policy,
                        tier2,
                        2,
                        trace.pages,
                        stats_map,
                        session_turn_counts,
                        global_reuse_ewma,
                        step_idx,
                        hw,
                        model,
                        trace,
                        next_use_cursor,
                        pinned,
                    )
                    tier2.remove(v2)
                tier2.add(victim)
                nvme_admitted_pages += 1
                total_page_bytes = meta.size_bytes_per_layer * model.num_layers
                nvme_write_bytes += total_page_bytes
                t_w_layer = hw.nvme_write_time_us(meta.size_bytes_per_layer, policy.io_chunk_bytes)
                nvme_write_queue_us += t_w_layer * model.num_layers * 0.12
            else:
                nvme_filtered_pages += 1

    def _insert_into_hbm(pid: int, step_idx: int, pinned: Set[int]) -> None:
        if pid in tier0:
            return
        tier1.discard(pid)
        tier2.discard(pid)
        while len(tier0) >= effective_hbm_cap:
            victim = select_eviction_victim(
                policy,
                tier0,
                0,
                trace.pages,
                stats_map,
                session_turn_counts,
                global_reuse_ewma,
                step_idx,
                hw,
                model,
                trace,
                next_use_cursor,
                pinned,
            )
            tier0.remove(victim)
            _demote_from_tier1(step_idx, pinned)
            tier1.add(victim)
        tier0.add(pid)

    def _check_invariants() -> None:
        nonlocal max_total_resident, capacity_conserved, disjoint_tiers_verified
        if (tier0 & tier1) or (tier1 & tier2) or (tier0 & tier2):
            disjoint_tiers_verified = False
        if len(tier0) > caps.hbm_pages or len(tier1) > caps.dram_pages or len(tier2) > caps.nvme_pages:
            capacity_conserved = False
        tot = len(tier0) + len(tier1) + len(tier2)
        if tot > max_total_resident:
            max_total_resident = tot
        if tot > caps.hbm_pages + caps.dram_pages + caps.nvme_pages:
            capacity_conserved = False

    for step_idx, req in enumerate(trace.requests):
        dt_arrival = max(0.0, req.arrival_time_us - prev_arrival_us)
        nvme_write_queue_us = max(0.0, nvme_write_queue_us - dt_arrival)
        prev_arrival_us = req.arrival_time_us

        session_turn_counts[req.session_id] = session_turn_counts.get(req.session_id, 0) + 1

        active_kv_bytes_per_layer = len(req.page_ids) * model.page_bytes_per_layer
        t_layer_us = hw.layer_decode_time_us(model, active_kv_bytes_per_layer)

        prefill_time_us = 0.0
        req_pages = list(req.page_ids)
        pinned: Set[int] = set()
        req_reused_pages = 0

        for p_idx, pid in enumerate(req_pages):
            total_accesses += 1
            meta = trace.pages[pid]
            st = stats_map[pid]
            if st.access_count >= 1:
                req_reused_pages += 1
            t_recomp_layer = hw.page_recompute_time_us(model, meta.context_pos_tokens)
            total_page_bytes = meta.size_bytes_per_layer * model.num_layers

            if pid in tier0:
                hbm_hits += 1
                t_hbm_layer = hw.fetch_time_us(0, meta.size_bytes_per_layer)
                prefill_time_us += t_hbm_layer * model.num_layers
            elif pid in tier1:
                dram_hits += 1
                dram_read_bytes += total_page_bytes
                t_dram_layer = hw.fetch_time_us(1, meta.size_bytes_per_layer)
                if policy.enable_lookahead_prefetch:
                    delta = compute_effective_lookahead(
                        policy, 1, meta.size_bytes_per_layer, t_layer_us, hw
                    )
                    exposed_pred = max(0.0, t_dram_layer - delta * t_layer_us)
                    # Async DMA descriptor launch overhead ~0.5 us/layer
                    eff_layer = (
                        policy.prefetch_accuracy * (exposed_pred + 0.5)
                        + (1.0 - policy.prefetch_accuracy) * t_dram_layer
                    )
                    prefill_time_us += eff_layer * model.num_layers
                else:
                    prefill_time_us += t_dram_layer * model.num_layers
                _insert_into_hbm(pid, step_idx, pinned)
            elif pid in tier2:
                t_nvme_layer = hw.fetch_time_us(2, meta.size_bytes_per_layer, policy.io_chunk_bytes)
                queue_penalty_layer = min(t_nvme_layer * 1.5, nvme_write_queue_us / max(1, model.num_layers * 4))
                eff_nvme_layer = t_nvme_layer + queue_penalty_layer

                if policy.enable_fetch_vs_recompute and eff_nvme_layer >= t_recomp_layer:
                    nvme_skipped_for_recompute += 1
                    recompute_misses += 1
                    prefill_time_us += t_recomp_layer * model.num_layers
                else:
                    nvme_hits += 1
                    nvme_read_bytes += total_page_bytes
                    if policy.enable_lookahead_prefetch:
                        delta = compute_effective_lookahead(
                            policy, 2, meta.size_bytes_per_layer, t_layer_us, hw
                        )
                        exposed_pred = max(0.0, eff_nvme_layer - delta * t_layer_us)
                        eff_layer = (
                            policy.prefetch_accuracy * (exposed_pred + 1.0)
                            + (1.0 - policy.prefetch_accuracy) * eff_nvme_layer
                        )
                        prefill_time_us += eff_layer * model.num_layers
                    else:
                        prefill_time_us += eff_nvme_layer * model.num_layers
                _insert_into_hbm(pid, step_idx, pinned)
            else:
                recompute_misses += 1
                prefill_time_us += t_recomp_layer * model.num_layers
                _insert_into_hbm(pid, step_idx, pinned)

            st.last_access_step = step_idx
            st.access_count += 1
            pinned.add(pid)
            if len(pinned) > max(2, effective_hbm_cap - 2):
                pinned.discard(req_pages[p_idx - (effective_hbm_cap - 2)])
            _check_invariants()

        # Update causal global reuse EWMA after observing this request
        req_reuse_frac = req_reused_pages / max(1, len(req_pages))
        global_reuse_ewma = 0.85 * global_reuse_ewma + 0.15 * req_reuse_frac

        ttft_ms = (prefill_time_us + t_layer_us * model.num_layers) / 1000.0
        ttft_ms_list.append(ttft_ms)

        # Decode phase (ITL): multi-step autoregressive token generation
        spilled_dram = [pid for pid in req_pages if pid in tier1]
        spilled_nvme = [pid for pid in req_pages if pid in tier2]

        for _d in range(req.decode_steps):
            base_decode_us = t_layer_us * model.num_layers
            stall_us = 0.0

            if policy.force_sync_nvme_decode:
                # Adversarial Dead End #1: synchronous blocking NVMe KV fetch during decode
                # Long-context decode with half of active KV chunks spilled to NVMe,
                # blocking every layer on NVMe reads without async lookahead.
                n_nvme_pages = max(len(spilled_nvme), max(8, len(req_pages) // 2))
                t_nvme_layer = hw.fetch_time_us(2, model.page_bytes_per_layer, policy.io_chunk_bytes)
                stall_us += n_nvme_pages * t_nvme_layer * model.num_layers
            else:
                if spilled_dram:
                    t_d = hw.fetch_time_us(1, model.page_bytes_per_layer)
                    if policy.enable_lookahead_prefetch:
                        delta = compute_effective_lookahead(policy, 1, model.page_bytes_per_layer, t_layer_us, hw)
                        exposed = max(0.0, t_d - delta * t_layer_us)
                        eff = policy.prefetch_accuracy * (exposed + 0.5) + (1.0 - policy.prefetch_accuracy) * t_d
                        stall_us += len(spilled_dram) * eff * model.num_layers
                    else:
                        stall_us += len(spilled_dram) * t_d * model.num_layers

                if spilled_nvme:
                    t_n = hw.fetch_time_us(2, model.page_bytes_per_layer, policy.io_chunk_bytes)
                    if policy.enable_lookahead_prefetch:
                        delta = compute_effective_lookahead(policy, 2, model.page_bytes_per_layer, t_layer_us, hw)
                        exposed = max(0.0, t_n - delta * t_layer_us)
                        eff = policy.prefetch_accuracy * (exposed + 1.0) + (1.0 - policy.prefetch_accuracy) * t_n
                        stall_us += len(spilled_nvme) * eff * model.num_layers
                    else:
                        stall_us += len(spilled_nvme) * t_n * model.num_layers

                if policy.pollute_hbm_unbounded and policy.enable_lookahead_prefetch:
                    delta_val = policy.fixed_lookahead_delta or 18
                    t_d = hw.fetch_time_us(1, model.page_bytes_per_layer)
                    t_n = hw.fetch_time_us(2, model.page_bytes_per_layer, policy.io_chunk_bytes)
                    mispred = 1.0 - policy.prefetch_accuracy
                    stall_us += mispred * (0.25 * delta_val) * (t_d + 0.5 * t_n) * model.num_layers

                # PCIe/NVMe write-back contention on decode when unfiltered NVMe writes saturate bus
                if nvme_write_queue_us > 0.0 and not policy.enable_tiergate_admission:
                    stall_us += min(18_000.0, nvme_write_queue_us * 0.10)

            itl_ms = (base_decode_us + stall_us) / 1000.0
            itl_ms_list.append(itl_ms)

    total_cap = caps.hbm_pages + caps.dram_pages + caps.nvme_pages
    itl_slo_att = sum(1 for x in itl_ms_list if x <= itl_slo_ms) / max(1, len(itl_ms_list))
    ttft_slo_att = sum(1 for x in ttft_ms_list if x <= ttft_slo_ms) / max(1, len(ttft_ms_list))

    return SimulationResult(
        policy_name=policy.name,
        hardware_name=hw.name,
        workload_name=trace.name,
        num_requests=len(trace.requests),
        total_page_accesses=total_accesses,
        hbm_hits=hbm_hits,
        dram_hits=dram_hits,
        nvme_hits=nvme_hits,
        recompute_misses=recompute_misses,
        nvme_skipped_for_recompute=nvme_skipped_for_recompute,
        mean_ttft_ms=sum(ttft_ms_list) / max(1, len(ttft_ms_list)),
        p95_ttft_ms=_percentile(ttft_ms_list, 0.95),
        p99_ttft_ms=_percentile(ttft_ms_list, 0.99),
        mean_itl_ms=sum(itl_ms_list) / max(1, len(itl_ms_list)),
        p95_itl_ms=_percentile(itl_ms_list, 0.95),
        p99_itl_ms=_percentile(itl_ms_list, 0.99),
        itl_slo_attainment=itl_slo_att,
        ttft_slo_attainment=ttft_slo_att,
        dram_read_gb=dram_read_bytes / 1e9,
        nvme_read_gb=nvme_read_bytes / 1e9,
        nvme_write_gb=nvme_write_bytes / 1e9,
        nvme_admitted_pages=nvme_admitted_pages,
        nvme_filtered_pages=nvme_filtered_pages,
        max_total_resident=max_total_resident,
        total_capacity=total_cap,
        capacity_conserved=capacity_conserved,
        disjoint_tiers_verified=disjoint_tiers_verified,
    )
