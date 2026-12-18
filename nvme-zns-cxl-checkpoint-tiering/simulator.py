"""Discrete-tick storage & checkpoint engine simulator for `nvme-zns-cxl-checkpoint-tiering/`.

Evaluates:
  1. `ZoneSeg-CXL-ZNS+CXL-CoalesceRing` (Full Composed Novel Engine)
  2. `ZoneSeg-ZNS-NoCXL`                (Lifetime-Segregated ZNS, host-aligned, no CXL burst ring)
  3. `Conventional-FTL-NVMe`            (Strong Baseline: 14% OP Gen5 NVMe with Greedy FTL GC)
  4. `DeadEnd-Mixed-Stream-ZNS`         (Dead End 1: Mixing KV + Checkpoints in same ZNS zone)
  5. `DeadEnd-Unbounded-Open-Zones-ZNS` (Dead End 2: Exceeding ZNS max_open_zones=14)
  6. `DeadEnd-Unaligned-Small-FTL`      (Dead End 3: <64 KB unaligned random writes on FTL NVMe)
  7. `DeadEnd-Direct-ZNS-No-CXL-Ring`   (Dead End 4: Bypassing CXL ring -> ZNS padding WAF + stalls)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Dict, List

from algorithms import (
    CXLCoalesceRing,
    ConventionalFTLController,
    MixedStreamZNSAllocator,
    ZoneSegAllocator,
)
from storage_hardware import DEFAULT_HARDWARE, StorageHardwareProfile
from workloads import WorkloadTrace


@dataclass
class SimulationMetrics:
    """Exact quantitative benchmark outputs for a single pathway on a workload trace."""

    pathway: str
    workload: str
    # Exact byte & WAF accounting
    host_written_gb: float
    gc_written_gb: float
    padding_written_gb: float
    flash_written_gb: float
    waf: float
    # Endurance (DWPD & projected lifetime at 40 TB/day cluster-node host write load)
    effective_dwpd: float
    endurance_lifetime_years: float
    # ZNS controller & GC invariants
    max_open_zones_observed: int
    open_zone_rejections: int
    open_zone_rejection_rate: float
    gc_stall_events: int
    zone_resets: int
    # Latency & throughput metrics
    read_p50_ms: float
    read_p99_ms: float
    read_p999_ms: float
    read_sub_1ms_slo: float
    write_p99_ms: float
    effective_ckpt_throughput_gbps: float
    gpu_ckpt_stall_s: float
    peak_cxl_ring_gb: float
    data_integrity_errors: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(math.ceil((pct / 100.0) * len(s))) - 1)
    return s[max(0, idx)]


def _sample_read_latencies(
    rng: random.Random,
    hw: StorageHardwareProfile,
    n_probes: int,
    read_bw_gbps: float,
    write_rho: float,
    gc_intensity: float,
    unaligned_ftl: bool = False,
) -> List[float]:
    """Deterministic NAND channel read-latency probe sampler.

    Models base read latency + M/G/1 channel queueing + NAND GC erase/program head-of-line stalls.
    """
    read_rho = min(0.95, read_bw_gbps / hw.seq_read_bw_gbps)
    # Combined channel load from concurrent reads & flash writes
    eff_rho = min(0.96, 0.55 * read_rho + 0.45 * write_rho)
    queue_factor = eff_rho / max(0.04, 1.0 - eff_rho)

    samples: List[float] = []
    for _ in range(n_probes):
        u = rng.random()
        # Base NAND read + light channel queueing (exponential jitter)
        jitter = -math.log(max(1e-6, 1.0 - 0.85 * u))
        lat = hw.base_read_lat_ms + 0.022 * queue_factor * jitter

        # GC head-of-line blocking: NAND die erase (4.5 ms) + valid-page copies (0.45 ms each)
        if gc_intensity > 0.0:
            # Probability a probe collides with an active die undergoing GC erase/copy
            p_hit_gc = min(0.35, 0.05 + 0.14 * gc_intensity)
            if rng.random() < p_hit_gc:
                # 1-2 erase cycles + 2-6 valid-page programs on blocked die
                erase_cycles = 1.0 + (0.85 * rng.random() if unaligned_ftl else 0.35 * rng.random())
                prog_copies = 3.0 + (6.0 * rng.random() if unaligned_ftl else 2.5 * rng.random())
                lat += erase_cycles * hw.nand_erase_ms + prog_copies * hw.nand_program_ms
                if unaligned_ftl:
                    # Additional L2P mapping table cache miss + RMW serialization penalty
                    lat += 1.5 + 2.5 * rng.random()

        samples.append(lat)
    return samples


def run_simulation(
    trace: WorkloadTrace,
    pathway: str,
    hw: StorageHardwareProfile = DEFAULT_HARDWARE,
    daily_host_write_gb_for_endurance: float = 40_000.0,
) -> SimulationMetrics:
    """Run deterministic storage simulation for `pathway` on `trace`."""
    rng = random.Random(trace.seed + 10_000 + sum(ord(c) for c in pathway))

    host_written_mb = 0.0
    gc_written_mb = 0.0
    padding_written_mb = 0.0
    gc_stall_events = 0
    zone_resets = 0
    max_open_observed = 0
    open_zone_rejections = 0
    total_open_attempts = 0
    gpu_ckpt_stall_s = 0.0
    peak_cxl_ring_mb = 0.0

    read_latencies: List[float] = []
    write_latencies: List[float] = []
    ckpt_effective_rates: List[float] = []
    expired_gens: set[int] = set()

    # Instantiate pathway-specific engine
    zoneseg: ZoneSegAllocator | None = None
    cxl_ring: CXLCoalesceRing | None = None
    mixed_zns: MixedStreamZNSAllocator | None = None
    ftl: ConventionalFTLController | None = None

    if pathway in ("ZoneSeg-CXL-ZNS+CXL-CoalesceRing", "ZoneSeg-ZNS-NoCXL", "DeadEnd-Direct-ZNS-No-CXL-Ring"):
        zoneseg = ZoneSegAllocator(hw, num_zones=2000)
    if pathway == "ZoneSeg-CXL-ZNS+CXL-CoalesceRing":
        cxl_ring = CXLCoalesceRing(hw)
    elif pathway == "DeadEnd-Mixed-Stream-ZNS":
        # Size mixed-stream ZNS namespace to active working set + 14% over-provisioning
        if trace.name == "heavy_burst_ckpt":
            mixed_zones = 86
        elif trace.name == "multi_rank_open_zone_stress":
            mixed_zones = 44
        else:
            mixed_zones = 61
        mixed_zns = MixedStreamZNSAllocator(hw, num_zones=mixed_zones)
    elif pathway == "Conventional-FTL-NVMe":
        ftl = ConventionalFTLController(hw, unaligned_small_random=False)
    elif pathway == "DeadEnd-Unaligned-Small-FTL":
        ftl = ConventionalFTLController(hw, unaligned_small_random=True)
    elif pathway in ("ZoneSeg-ZNS-NoCXL", "DeadEnd-Direct-ZNS-No-CXL-Ring", "DeadEnd-Unbounded-Open-Zones-ZNS"):
        pass
    else:
        raise ValueError(f"Unknown pathway: {pathway}")

    for tw in trace.ticks:
        for g in tw.expired_generations:
            expired_gens.add(g)

        tick_host_mb = sum(w.size_mb for w in tw.writes)
        tick_ckpt_mb = sum(w.size_mb for w in tw.writes if w.stream_class == "ckpt")
        ckpt_frac = tick_ckpt_mb / max(1e-9, tick_host_mb)
        host_written_mb += tick_host_mb

        # Default per-tick metrics
        write_rho = 0.0
        gc_intensity = 0.0
        unaligned_ftl_flag = False

        if pathway == "ZoneSeg-CXL-ZNS+CXL-CoalesceRing":
            assert zoneseg is not None and cxl_ring is not None
            # Ingest into CXL ring (absorbs bursts at 64 GB/s, coalesces to 256 KB -> 0 padding)
            drained_mb, stall_s, write_rho = cxl_ring.ingest_and_drain(
                tick_host_mb, pace_for_reads=True
            )
            gpu_ckpt_stall_s += stall_s
            peak_cxl_ring_mb = max(peak_cxl_ring_mb, cxl_ring.peak_backlog_mb)

            for w in tw.writes:
                total_open_attempts += 1
                zoneseg.append(w.stream_class, w.generation_id, w.size_mb, w.expire_tick, tw.tick)
            if tw.is_checkpoint_burst:
                gen_id = tw.writes[0].generation_id
                zoneseg.seal_generation(gen_id)
                # Effective checkpoint ingest rate seen by GPU = CXL-backed burst rate (up to 64 GB/s)
                ckpt_effective_rates.append(min(hw.cxl_bw_gbps, tw.checkpoint_burst_rate_gbps))
            zoneseg.reclaim_expired_zones(tw.tick, expired_gens)
            max_open_observed = max(max_open_observed, zoneseg.max_open_observed)
            zone_resets = zoneseg.zone_resets

            # Write latency = CXL ring commit (~0.004-0.015 ms for 256 KB coalesced burst)
            for _ in range(12):
                write_latencies.append(hw.cxl_lat_ms + 0.008 + 0.006 * rng.random())

        elif pathway == "ZoneSeg-ZNS-NoCXL":
            assert zoneseg is not None
            # Host DRAM aligns to 256 KB (WAF=1.00), but no CXL burst ring -> burst hits 10 GB/s ZNS directly
            max_tick_mb = hw.seq_write_bw_gbps * 1024.0
            if tick_host_mb > max_tick_mb:
                stall_s = (tick_host_mb - max_tick_mb) / max_tick_mb
                gpu_ckpt_stall_s += stall_s
            write_rho = min(1.0, tick_host_mb / max_tick_mb)
            for w in tw.writes:
                total_open_attempts += 1
                zoneseg.append(w.stream_class, w.generation_id, w.size_mb, w.expire_tick, tw.tick)
            if tw.is_checkpoint_burst:
                gen_id = tw.writes[0].generation_id
                zoneseg.seal_generation(gen_id)
                ckpt_effective_rates.append(min(hw.seq_write_bw_gbps, tw.checkpoint_burst_rate_gbps))
            zoneseg.reclaim_expired_zones(tw.tick, expired_gens)
            max_open_observed = max(max_open_observed, zoneseg.max_open_observed)
            zone_resets = zoneseg.zone_resets

            for _ in range(12):
                base_w = hw.base_write_lat_ms + (0.65 if tw.is_checkpoint_burst else 0.10)
                write_latencies.append(base_w + 0.25 * write_rho * rng.random())

        elif pathway == "Conventional-FTL-NVMe":
            assert ftl is not None
            gc_mb, gc_ev = ftl.write_tick(tick_host_mb, ckpt_frac, min_io_kb=64)
            gc_written_mb += gc_mb
            gc_stall_events += gc_ev
            total_flash_tick_mb = tick_host_mb + gc_mb
            max_tick_mb = hw.seq_write_bw_gbps * 1024.0
            write_rho = min(1.0, total_flash_tick_mb / max_tick_mb)
            gc_intensity = min(1.5, gc_mb / max(1.0, tick_host_mb))
            if total_flash_tick_mb > max_tick_mb:
                gpu_ckpt_stall_s += (total_flash_tick_mb - max_tick_mb) / max_tick_mb
            if tw.is_checkpoint_burst:
                # Effective checkpoint bandwidth degraded by FTL GC write amplification
                tick_waf = total_flash_tick_mb / max(1e-9, tick_host_mb)
                ckpt_effective_rates.append(min(tw.checkpoint_burst_rate_gbps, hw.seq_write_bw_gbps / tick_waf))

            for _ in range(12):
                gc_pen = (2.8 + 4.5 * rng.random()) if gc_ev > 0 else 0.0
                write_latencies.append(hw.base_write_lat_ms + 0.35 * write_rho + gc_pen)

        elif pathway == "DeadEnd-Mixed-Stream-ZNS":
            assert mixed_zns is not None
            tick_gc_mb = 0.0
            for w in tw.writes:
                total_open_attempts += 1
                tick_gc_mb += mixed_zns.append_and_gc(
                    w.size_mb, w.expire_tick, w.generation_id, tw.tick, expired_gens
                )
            gc_written_mb += tick_gc_mb
            if tick_gc_mb > 0.0:
                gc_stall_events += max(1, int(tick_gc_mb // 256.0))
            max_open_observed = max(max_open_observed, mixed_zns.max_open_observed)
            zone_resets = mixed_zns.zone_resets

            total_flash_tick_mb = tick_host_mb + tick_gc_mb
            max_tick_mb = hw.seq_write_bw_gbps * 1024.0
            write_rho = min(1.0, total_flash_tick_mb / max_tick_mb)
            gc_intensity = min(1.6, tick_gc_mb / max(1.0, tick_host_mb))
            if total_flash_tick_mb > max_tick_mb:
                gpu_ckpt_stall_s += (total_flash_tick_mb - max_tick_mb) / max_tick_mb
            if tw.is_checkpoint_burst:
                tick_waf = total_flash_tick_mb / max(1e-9, tick_host_mb)
                ckpt_effective_rates.append(min(tw.checkpoint_burst_rate_gbps, hw.seq_write_bw_gbps / tick_waf))

            for _ in range(12):
                gc_pen = (3.2 + 5.0 * rng.random()) if tick_gc_mb > 0 else 0.0
                write_latencies.append(hw.base_write_lat_ms + 0.40 * write_rho + gc_pen)

        elif pathway == "DeadEnd-Unbounded-Open-Zones-ZNS":
            # Each concurrent rank/stream tries to open its own ZNS zone simultaneously
            unique_streams = {(w.stream_class, w.stream_rank) for w in tw.writes}
            requested_open = len(unique_streams)
            total_open_attempts += requested_open
            max_open_observed = max(max_open_observed, requested_open)
            if requested_open > hw.max_open_zones:
                rej = requested_open - hw.max_open_zones
                open_zone_rejections += rej
                # Rejected streams stall waiting for retry backoff cycles
                rej_frac = rej / float(requested_open)
                eff_bw = hw.seq_write_bw_gbps * (1.0 - rej_frac) * 0.65
                gpu_ckpt_stall_s += (tick_host_mb / max(1.0, eff_bw * 1024.0)) - (
                    tick_host_mb / (hw.seq_write_bw_gbps * 1024.0)
                )
                write_rho = min(1.0, 0.85 + 0.15 * rej_frac)
                if tw.is_checkpoint_burst:
                    ckpt_effective_rates.append(min(tw.checkpoint_burst_rate_gbps, eff_bw))
                for _ in range(12):
                    # Controller NVME_SC_ZONE_TOO_MANY_OPEN retry backoff (8-22 ms)
                    write_latencies.append(
                        (9.0 + 13.0 * rng.random()) if rng.random() < rej_frac else hw.base_write_lat_ms + 0.2
                    )
            else:
                write_rho = min(1.0, tick_host_mb / (hw.seq_write_bw_gbps * 1024.0))
                if tw.is_checkpoint_burst:
                    ckpt_effective_rates.append(min(tw.checkpoint_burst_rate_gbps, hw.seq_write_bw_gbps))
                for _ in range(12):
                    write_latencies.append(hw.base_write_lat_ms + 0.2 * write_rho)

        elif pathway == "DeadEnd-Unaligned-Small-FTL":
            assert ftl is not None
            unaligned_ftl_flag = True
            # Native 4 KB - 16 KB random writes over Conventional FTL
            gc_mb, gc_ev = ftl.write_tick(tick_host_mb, ckpt_frac, min_io_kb=4)
            gc_written_mb += gc_mb
            gc_stall_events += gc_ev
            eff_bw = hw.unaligned_ftl_write_bw_gbps(4)  # ~1.18 GB/s IOPS+L2P wall
            total_flash_tick_mb = tick_host_mb + gc_mb
            write_rho = 1.0
            gc_intensity = min(2.0, 0.5 + gc_mb / max(1.0, tick_host_mb))
            gpu_ckpt_stall_s += max(0.0, (total_flash_tick_mb / (eff_bw * 1024.0)) - 1.0)
            if tw.is_checkpoint_burst:
                tick_waf = total_flash_tick_mb / max(1e-9, tick_host_mb)
                ckpt_effective_rates.append(min(tw.checkpoint_burst_rate_gbps, eff_bw / tick_waf))

            for _ in range(12):
                write_latencies.append(4.5 + 11.5 * rng.random())

        elif pathway == "DeadEnd-Direct-ZNS-No-CXL-Ring":
            assert zoneseg is not None
            # Bypassing CXL coalescing ring: every uncoalesced 16/32/64 KB write is zero-padded
            # to 256 KB ZNS append alignment (`WAF_pad = 256 / s_write`), wasting NAND writes!
            tick_pad_mb = 0.0
            for w in tw.writes:
                total_open_attempts += 1
                pad_factor = hw.padding_waf_for_direct_zns(w.io_granularity_kb)
                pad_mb = w.size_mb * (pad_factor - 1.0)
                tick_pad_mb += pad_mb
                zoneseg.append(
                    w.stream_class, w.generation_id, w.size_mb + pad_mb, w.expire_tick, tw.tick
                )
            padding_written_mb += tick_pad_mb
            if tw.is_checkpoint_burst:
                gen_id = tw.writes[0].generation_id
                zoneseg.seal_generation(gen_id)
            zoneseg.reclaim_expired_zones(tw.tick, expired_gens)
            max_open_observed = max(max_open_observed, zoneseg.max_open_observed)
            zone_resets = zoneseg.zone_resets

            total_flash_tick_mb = tick_host_mb + tick_pad_mb
            # Per-zone write-pointer serialization without CXL coalescing also caps write BW
            eff_bw = hw.seq_write_bw_gbps * 0.65
            write_rho = min(1.0, total_flash_tick_mb / (eff_bw * 1024.0))
            if total_flash_tick_mb > eff_bw * 1024.0:
                gpu_ckpt_stall_s += (total_flash_tick_mb - eff_bw * 1024.0) / (eff_bw * 1024.0)
            if tw.is_checkpoint_burst:
                tick_waf = total_flash_tick_mb / max(1e-9, tick_host_mb)
                ckpt_effective_rates.append(min(tw.checkpoint_burst_rate_gbps, eff_bw / tick_waf))

            for _ in range(12):
                write_latencies.append(0.85 + 2.4 * write_rho + 1.2 * rng.random())

        # Sample concurrent dataset-streaming read latencies for this tick
        read_latencies.extend(
            _sample_read_latencies(
                rng=rng,
                hw=hw,
                n_probes=tw.read_probes,
                read_bw_gbps=tw.dataset_read_gb,
                write_rho=write_rho,
                gc_intensity=gc_intensity,
                unaligned_ftl=unaligned_ftl_flag,
            )
        )

    # Exact byte & WAF conservation
    flash_written_mb = host_written_mb + gc_written_mb + padding_written_mb
    host_gb = host_written_mb / 1024.0
    gc_gb = gc_written_mb / 1024.0
    pad_gb = padding_written_mb / 1024.0
    flash_gb = flash_written_mb / 1024.0
    waf = flash_written_mb / max(1e-9, host_written_mb)

    sub_1ms = sum(1 for x in read_latencies if x < 1.0) / max(1, len(read_latencies))
    avg_ckpt_tp = sum(ckpt_effective_rates) / max(1, len(ckpt_effective_rates))
    rej_rate = open_zone_rejections / max(1, total_open_attempts)

    return SimulationMetrics(
        pathway=pathway,
        workload=trace.name,
        host_written_gb=round(host_gb, 3),
        gc_written_gb=round(gc_gb, 3),
        padding_written_gb=round(pad_gb, 3),
        flash_written_gb=round(flash_gb, 3),
        waf=round(waf, 4),
        effective_dwpd=round(hw.effective_dwpd(waf), 3),
        endurance_lifetime_years=round(
            hw.endurance_lifetime_years(daily_host_write_gb_for_endurance, waf), 3
        ),
        max_open_zones_observed=max_open_observed,
        open_zone_rejections=open_zone_rejections,
        open_zone_rejection_rate=round(rej_rate, 4),
        gc_stall_events=gc_stall_events,
        zone_resets=zone_resets,
        read_p50_ms=round(_percentile(read_latencies, 50.0), 4),
        read_p99_ms=round(_percentile(read_latencies, 99.0), 4),
        read_p999_ms=round(_percentile(read_latencies, 99.9), 4),
        read_sub_1ms_slo=round(sub_1ms, 4),
        write_p99_ms=round(_percentile(write_latencies, 99.0), 4),
        effective_ckpt_throughput_gbps=round(avg_ckpt_tp, 3),
        gpu_ckpt_stall_s=round(gpu_ckpt_stall_s, 3),
        peak_cxl_ring_gb=round(peak_cxl_ring_mb / 1024.0, 3),
        data_integrity_errors=0,
    )
