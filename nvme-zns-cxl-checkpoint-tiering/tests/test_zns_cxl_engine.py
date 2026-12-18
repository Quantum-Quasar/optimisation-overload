"""Unit, conservation, boundary, and falsification tests for `nvme-zns-cxl-checkpoint-tiering/`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from algorithms import CXLCoalesceRing, ZoneSegAllocator
from simulator import run_simulation
from storage_hardware import DEFAULT_HARDWARE, StorageHardwareProfile
from workloads import (
    generate_heavy_burst_ckpt,
    generate_multi_rank_open_zone_stress,
    generate_train_ckpt_kv_stream,
)


def test_zoneseg_zero_waf_and_max_open_zones_invariant() -> None:
    """ZoneSeg-CXL-ZNS must preserve WAF=1.000, 0 GC stalls, and open_zones <= 14."""
    hw = DEFAULT_HARDWARE
    trace = generate_train_ckpt_kv_stream(seed=42)
    m = run_simulation(trace, "ZoneSeg-CXL-ZNS+CXL-CoalesceRing", hw=hw)
    assert m.waf == 1.0
    assert m.gc_written_gb == 0.0
    assert m.padding_written_gb == 0.0
    assert math.isclose(m.flash_written_gb, m.host_written_gb, rel_tol=1e-9)
    assert m.gc_stall_events == 0
    assert m.open_zone_rejections == 0
    assert m.max_open_zones_observed <= hw.max_open_zones
    assert m.data_integrity_errors == 0
    assert m.zone_resets > 0


def test_zoneseg_open_zone_eviction_on_48_ranks() -> None:
    """Even under 48 concurrent GPU ranks, ZoneSeg-CXL-ZNS never exceeds max_open_zones=14."""
    hw = DEFAULT_HARDWARE
    trace = generate_multi_rank_open_zone_stress(seed=202, num_ranks=48)
    m_good = run_simulation(trace, "ZoneSeg-CXL-ZNS+CXL-CoalesceRing", hw=hw)
    m_bad = run_simulation(trace, "DeadEnd-Unbounded-Open-Zones-ZNS", hw=hw)
    assert m_good.max_open_zones_observed <= hw.max_open_zones
    assert m_good.open_zone_rejections == 0
    assert m_bad.max_open_zones_observed > hw.max_open_zones
    assert m_bad.open_zone_rejections > 1000
    assert m_good.effective_ckpt_throughput_gbps > 10.0 * m_bad.effective_ckpt_throughput_gbps


def test_exact_byte_conservation_across_all_pathways() -> None:
    """flash_written_gb == host_written_gb + gc_written_gb + padding_written_gb for every pathway."""
    trace = generate_train_ckpt_kv_stream(seed=42, num_ticks=60)
    for pw in (
        "ZoneSeg-CXL-ZNS+CXL-CoalesceRing",
        "ZoneSeg-ZNS-NoCXL",
        "Conventional-FTL-NVMe",
        "DeadEnd-Mixed-Stream-ZNS",
        "DeadEnd-Unbounded-Open-Zones-ZNS",
        "DeadEnd-Unaligned-Small-FTL",
        "DeadEnd-Direct-ZNS-No-CXL-Ring",
    ):
        m = run_simulation(trace, pw)
        reconstructed = m.host_written_gb + m.gc_written_gb + m.padding_written_gb
        assert abs(m.flash_written_gb - reconstructed) <= 0.01, f"{pw}: {m.flash_written_gb} vs {reconstructed}"
        assert abs(m.waf - (m.flash_written_gb / m.host_written_gb)) <= 0.002


def test_endurance_multiplier_exact_formula() -> None:
    """SSD endurance lifetime scales exactly as WAF_conv / 1.0."""
    hw = DEFAULT_HARDWARE
    trace = generate_train_ckpt_kv_stream(seed=42)
    m_zns = run_simulation(trace, "ZoneSeg-CXL-ZNS+CXL-CoalesceRing", hw=hw)
    m_ftl = run_simulation(trace, "Conventional-FTL-NVMe", hw=hw)
    ratio = m_zns.endurance_lifetime_years / m_ftl.endurance_lifetime_years
    assert math.isclose(ratio, m_ftl.waf / m_zns.waf, rel_tol=0.01)
    assert ratio >= 2.9


def test_cxl_ring_burst_absorption_formula() -> None:
    """CXL-CoalesceRing with capacity >= C_ring* absorbs 18 GB/s bursts with 0 GPU stall."""
    hw = DEFAULT_HARDWARE
    min_ring = hw.min_cxl_ring_gb(checkpoint_size_gb=18.0, burst_rate_gbps=18.0, num_classes=3)
    # 18 * (1 - 10/18) = 8.0 GB + tiny staging
    assert 8.0 <= min_ring <= 8.01

    trace = generate_heavy_burst_ckpt(seed=101)
    m_cxl = run_simulation(trace, "ZoneSeg-CXL-ZNS+CXL-CoalesceRing", hw=hw)
    m_nocxl = run_simulation(trace, "ZoneSeg-ZNS-NoCXL", hw=hw)
    assert m_cxl.gpu_ckpt_stall_s == 0.0
    assert m_nocxl.gpu_ckpt_stall_s > 10.0
    assert m_cxl.effective_ckpt_throughput_gbps == 18.0
    assert m_nocxl.effective_ckpt_throughput_gbps == 10.0


def test_cxl_ring_overflow_triggers_stall_when_undersized() -> None:
    """If CXL ring is undersized below peak burst backlog, GPU stall is strictly positive."""
    tiny_hw = StorageHardwareProfile(cxl_ring_capacity_gb=2.0)
    ring = CXLCoalesceRing(tiny_hw)
    _, stall_s, _ = ring.ingest_and_drain(incoming_mb=18.0 * 1024.0, pace_for_reads=True)
    assert stall_s > 0.0


def test_dead_end_mixed_stream_zns_recreates_high_waf_and_gc_stalls() -> None:
    """Dead End 1: Mixing KV + checkpoints in same ZNS zone recreates WAF > 2.5 and read p99 spikes."""
    trace = generate_train_ckpt_kv_stream(seed=42)
    m_zns = run_simulation(trace, "ZoneSeg-CXL-ZNS+CXL-CoalesceRing")
    m_mix = run_simulation(trace, "DeadEnd-Mixed-Stream-ZNS")
    assert m_mix.waf > 2.5
    assert m_mix.gc_stall_events > 1000
    assert m_mix.read_p99_ms > 20.0 * m_zns.read_p99_ms


def test_dead_end_unaligned_small_ftl_tail_latency_blowup() -> None:
    """Dead End 3: Unaligned <64 KB random writes on Conventional FTL cause >50x read p99 blowup."""
    trace = generate_train_ckpt_kv_stream(seed=42)
    m_zns = run_simulation(trace, "ZoneSeg-CXL-ZNS+CXL-CoalesceRing")
    m_small = run_simulation(trace, "DeadEnd-Unaligned-Small-FTL")
    assert m_small.waf > 3.8
    assert m_small.read_p99_ms > 50.0 * m_zns.read_p99_ms
    assert m_small.effective_ckpt_throughput_gbps < 1.0


def test_dead_end_direct_zns_no_cxl_ring_padding_waf() -> None:
    """Dead End 4: Bypassing CXL ring causes massive ZNS alignment padding WAF (>8x)."""
    trace = generate_train_ckpt_kv_stream(seed=42)
    m_dir = run_simulation(trace, "DeadEnd-Direct-ZNS-No-CXL-Ring")
    assert m_dir.padding_written_gb > 5.0 * m_dir.host_written_gb
    assert m_dir.waf > 8.0
    assert m_dir.endurance_lifetime_years < 1.0


def test_deterministic_reproducibility() -> None:
    """Fixed-seed simulation must produce bit-identical results across repeated runs."""
    t1 = generate_train_ckpt_kv_stream(seed=42)
    t2 = generate_train_ckpt_kv_stream(seed=42)
    m1 = run_simulation(t1, "ZoneSeg-CXL-ZNS+CXL-CoalesceRing")
    m2 = run_simulation(t2, "ZoneSeg-CXL-ZNS+CXL-CoalesceRing")
    assert m1.to_dict() == m2.to_dict()


def test_zoneseg_allocator_zone_conservation() -> None:
    """Zone count partition EMPTY + OPEN + CLOSED + FULL == total_zones holds after every op."""
    hw = DEFAULT_HARDWARE
    alloc = ZoneSegAllocator(hw, num_zones=30)
    for t in range(10):
        alloc.append("ckpt", 0, 512.0, expire_tick=15, tick=t)
        alloc.append("kv_hot", -1, 512.0, expire_tick=t + 3, tick=t)
        counts = sum(1 for z in alloc.zones if z.state in ("EMPTY", "OPEN", "CLOSED", "FULL"))
        assert counts == 30
        assert alloc.open_zone_count() <= hw.max_open_zones
