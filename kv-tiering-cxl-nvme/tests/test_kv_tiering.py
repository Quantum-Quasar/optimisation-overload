"""Unit, analytical-parity, conservation, and falsification tests for kv-tiering-cxl-nvme."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from hardware_model import (
    B200_NVLINK_C2C_RAID0,
    H100_CXL3_RAID0,
    H100_PCIE5_NVME,
    LLAMA3_70B_FP8,
    exact_admission_threshold,
    exact_expected_read_threshold,
    exact_lookahead_depth,
    should_fetch_vs_recompute,
)
from policies import (
    POLICY_BELADY_ORACLE,
    POLICY_LOOKAHEAD_CN_BELADY,
    POLICY_LOOKAHEAD_TIERGATE,
    POLICY_OVER_AGGRESSIVE_PREFETCH,
    POLICY_REACTIVE_LRU,
    POLICY_SMALL_PAGE_4K,
    POLICY_SYNC_NVME_DECODE,
)
from simulator import TierCapacities, run_simulation
from workloads import (
    generate_long_context_rag_workload,
    generate_low_reuse_single_turn_workload,
    generate_multiturn_zipf_workload,
)


def test_exact_lookahead_depth_optimality():
    """Verify delta* = ceil(T_fetch / T_layer) satisfies both sufficiency and minimality."""
    for t_fetch in [1.0, 50.0, 280.0, 280.1, 560.0, 850.0]:
        for t_layer in [120.0, 280.0, 400.0]:
            delta = exact_lookahead_depth(t_fetch, t_layer)
            assert delta * t_layer >= t_fetch
            assert (delta - 1) * t_layer < t_fetch


def test_tiergate_threshold_conservatism():
    """Verify p*_reuse = (T_w + T_r)/T_rec strictly exceeds tight break-even when < 1."""
    t_w, t_r, t_rec = 107.66, 82.45, 2660.68
    p_star = exact_admission_threshold(t_w, t_r, t_rec)
    p_tight = exact_expected_read_threshold(t_w, t_r, t_rec)
    assert 0.0 < p_tight < p_star < 1.0
    # At p = p_star, expected net savings p*(T_rec - T_r) - T_w > 0
    net_savings = p_star * (t_rec - t_r) - t_w
    assert net_savings > 0.0
    assert should_fetch_vs_recompute(t_r, t_rec) is True
    assert should_fetch_vs_recompute(t_rec + 1.0, t_rec) is False


def test_iops_wall_bandwidth_collapse():
    """4 KB small-page NVMe reads collapse effective bandwidth 5x-15x vs 256 KB-2 MB chunks."""
    bw_4k_raid0 = H100_CXL3_RAID0.effective_nvme_read_bw_gbps(4 * 1024)
    bw_2m_raid0 = H100_CXL3_RAID0.effective_nvme_read_bw_gbps(2 * 1024 * 1024)
    ratio_raid0 = bw_2m_raid0 / bw_4k_raid0
    assert 5.0 <= ratio_raid0 <= 15.0

    bw_4k_single = H100_PCIE5_NVME.effective_nvme_read_bw_gbps(4 * 1024)
    bw_256k_single = H100_PCIE5_NVME.effective_nvme_read_bw_gbps(256 * 1024)
    ratio_single = bw_256k_single / bw_4k_single
    assert 5.0 <= ratio_single <= 15.0


def test_three_tier_capacity_conservation_and_determinism():
    """Exact disjointness, capacity conservation, and bitwise determinism across runs."""
    trace = generate_multiturn_zipf_workload(seed=42)
    caps = TierCapacities(hbm_pages=34, dram_pages=96, nvme_pages=600)

    r1 = run_simulation(trace, H100_CXL3_RAID0, POLICY_LOOKAHEAD_TIERGATE, caps)
    r2 = run_simulation(trace, H100_CXL3_RAID0, POLICY_LOOKAHEAD_TIERGATE, caps)

    assert r1 == r2
    assert r1.capacity_conserved is True
    assert r1.disjoint_tiers_verified is True
    assert r1.max_total_resident <= caps.hbm_pages + caps.dram_pages + caps.nvme_pages


def test_novel_methods_dominate_reactive_lru():
    """Lookahead-CN-Belady dominates Reactive-LRU on TTFT & p99 ITL; +TierGate-KV slashes NVMe writes."""
    trace = generate_multiturn_zipf_workload(seed=42)
    caps = TierCapacities(hbm_pages=34, dram_pages=96, nvme_pages=600)

    lru = run_simulation(trace, H100_CXL3_RAID0, POLICY_REACTIVE_LRU, caps)
    oracle = run_simulation(trace, H100_CXL3_RAID0, POLICY_BELADY_ORACLE, caps)
    lookahead = run_simulation(trace, H100_CXL3_RAID0, POLICY_LOOKAHEAD_CN_BELADY, caps)
    combined = run_simulation(trace, H100_CXL3_RAID0, POLICY_LOOKAHEAD_TIERGATE, caps)

    assert lookahead.mean_ttft_ms < lru.mean_ttft_ms
    assert lookahead.mean_ttft_ms < oracle.mean_ttft_ms
    assert lookahead.p99_itl_ms < lru.p99_itl_ms

    assert combined.mean_ttft_ms < lru.mean_ttft_ms
    assert combined.p99_itl_ms < lru.p99_itl_ms
    assert combined.nvme_write_gb < 0.30 * lru.nvme_write_gb  # >70% write reduction


def test_b200_nvlink_c2c_dominance():
    """Verify Lookahead-CN-Belady+TierGate-KV also dominates on B200 + NVLink-C2C."""
    trace = generate_multiturn_zipf_workload(seed=42)
    caps = TierCapacities(hbm_pages=34, dram_pages=96, nvme_pages=600)

    lru = run_simulation(trace, B200_NVLINK_C2C_RAID0, POLICY_REACTIVE_LRU, caps)
    combined = run_simulation(trace, B200_NVLINK_C2C_RAID0, POLICY_LOOKAHEAD_TIERGATE, caps)

    assert combined.mean_ttft_ms < lru.mean_ttft_ms
    assert combined.p99_itl_ms < lru.p99_itl_ms
    assert combined.nvme_write_gb < 0.30 * lru.nvme_write_gb


def test_adversarial_dead_ends_falsified():
    """Verify all 4 adversarial dead ends reproduce exact failure modes."""
    zipf_trace = generate_multiturn_zipf_workload(seed=42)
    rag_trace = generate_long_context_rag_workload(seed=101)
    zero_trace = generate_low_reuse_single_turn_workload(seed=202)
    caps_z = TierCapacities(hbm_pages=34, dram_pages=96, nvme_pages=600)
    caps_r = TierCapacities(hbm_pages=36, dram_pages=100, nvme_pages=600)
    caps_0 = TierCapacities(hbm_pages=24, dram_pages=60, nvme_pages=600)

    # Dead End 1: Synchronous blocking NVMe decode blows up ITL > 10x past 50 ms SLO on PCIe5/1x NVMe
    baseline_itl = run_simulation(zipf_trace, H100_PCIE5_NVME, POLICY_LOOKAHEAD_TIERGATE, caps_z).p99_itl_ms
    sync_nvme = run_simulation(zipf_trace, H100_PCIE5_NVME, POLICY_SYNC_NVME_DECODE, caps_z)
    assert sync_nvme.p99_itl_ms > 50.0
    assert sync_nvme.p99_itl_ms / baseline_itl >= 10.0
    assert sync_nvme.itl_slo_attainment == 0.0

    # Dead End 2: Unfiltered NVMe writes on zero-reuse traffic write >150 GB for 0 hits; TierGate writes 0 GB
    unfilt = run_simulation(zero_trace, H100_PCIE5_NVME, POLICY_REACTIVE_LRU, caps_0)
    gated = run_simulation(zero_trace, H100_PCIE5_NVME, POLICY_LOOKAHEAD_TIERGATE, caps_0)
    assert unfilt.nvme_write_gb > 100.0
    assert unfilt.nvme_hits == 0
    assert gated.nvme_write_gb == 0.0

    # Dead End 3: 4KB small-page reads inflate RAG TTFT significantly vs 2MB coalesced chunks
    rag_2m = run_simulation(rag_trace, H100_PCIE5_NVME, POLICY_REACTIVE_LRU, caps_r)
    rag_4k = run_simulation(rag_trace, H100_PCIE5_NVME, POLICY_SMALL_PAGE_4K, caps_r)
    assert rag_4k.mean_ttft_ms > 1.25 * rag_2m.mean_ttft_ms

    # Dead End 4: Over-aggressive prefetching pollutes HBM and regresses past Reactive-LRU
    lru_z = run_simulation(zipf_trace, H100_CXL3_RAID0, POLICY_REACTIVE_LRU, caps_z)
    over_pf = run_simulation(zipf_trace, H100_CXL3_RAID0, POLICY_OVER_AGGRESSIVE_PREFETCH, caps_z)
    assert over_pf.hbm_hit_rate < 0.05
    assert over_pf.p99_itl_ms > 50.0
    assert over_pf.mean_ttft_ms > lru_z.mean_ttft_ms
