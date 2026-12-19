"""Thorough pytest suite for `cxl3-pooled-memory-coherency-overhead` (Wave 33)."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    DEFAULT_CXL3,
    HOST_COUNTS,
    evaluate_cxl3_policy,
    run_host_scaling_sweep,
    run_migration_threshold_sweep,
)


def test_immutable_ro_pinning_eliminates_bi_snoops() -> None:
    """CXL3-PoolKV generates identically 0 BI-SnpInv messages across all host counts."""
    sw = run_host_scaling_sweep(HOST_COUNTS, DEFAULT_CXL3, seed=42)
    for h in HOST_COUNTS:
        assert sw[h]["cxl3_poolkv"].bi_snoop_messages == 0
        assert sw[h]["coherent_rw_pool"].bi_snoop_messages > 0


def test_coherent_rw_bi_storm_scales_superlinearly_with_hosts() -> None:
    """Coherent RW BI-SnpInv messages per access and P99 latency grow sharply with host count."""
    sw = run_host_scaling_sweep(HOST_COUNTS, DEFAULT_CXL3, seed=42)
    bi_per_op = [sw[h]["coherent_rw_pool"].bi_snoop_per_access for h in HOST_COUNTS]
    p99s = [sw[h]["coherent_rw_pool"].p99_latency_ns for h in HOST_COUNTS]
    assert all(bi_per_op[i] < bi_per_op[i + 1] for i in range(len(bi_per_op) - 1))
    assert all(p99s[i] < p99s[i + 1] for i in range(len(p99s) - 1))
    assert sw[16]["coherent_rw_pool"].p99_latency_ns > 4000.0


def test_breakeven_reuse_threshold_is_exact_global_optimum() -> None:
    """Theoretical break-even r* = ceil(C_mig / (L_cxl - L_loc)) = 5 minimizes mean latency."""
    r_star = DEFAULT_CXL3.breakeven_reuse
    assert r_star == 5
    msw = run_migration_threshold_sweep(num_hosts=8, spec=DEFAULT_CXL3, seed=42)
    best_th = min(msw.keys(), key=lambda k: msw[k].mean_latency_ns)
    assert best_th == r_star
    assert msw[r_star].wasted_cold_migrations == 0


def test_naive_unthrottled_migration_causes_cold_thrashing() -> None:
    """Promoting every CXL miss (r_thresh=1) wastes >1000 cold DMA migrations and >2.5x latency."""
    mig = evaluate_cxl3_policy("naive_unthrottled_migration", num_hosts=8, spec=DEFAULT_CXL3, seed=42)
    pool = evaluate_cxl3_policy("cxl3_poolkv", num_hosts=8, spec=DEFAULT_CXL3, seed=42)
    assert mig.wasted_cold_migrations > 1000
    assert mig.mean_latency_ns > 2.5 * pool.mean_latency_ns


def test_isolated_host_dram_suffers_burst_oom_recompute() -> None:
    """Isolated per-host DRAM lacks statistical multiplexing and suffers burst OOM recomputes."""
    sw = run_host_scaling_sweep(HOST_COUNTS, DEFAULT_CXL3, seed=42)
    for h in HOST_COUNTS:
        iso = sw[h]["isolated_host_dram"]
        pool = sw[h]["cxl3_poolkv"]
        assert iso.multiplexing_factor == 1.0
        assert pool.multiplexing_factor > 1.15
        assert iso.oom_recompute_rate > 0.05
        assert pool.oom_recompute_rate == 0.0
        assert iso.p99_latency_ns >= DEFAULT_CXL3.recompute_penalty_ns


def test_cxl3_poolkv_dominates_all_baselines_at_scale() -> None:
    """CXL3-PoolKV beats all 3 baselines in mean latency at every host count H=2..16."""
    sw = run_host_scaling_sweep(HOST_COUNTS, DEFAULT_CXL3, seed=42)
    for h in HOST_COUNTS:
        p = sw[h]["cxl3_poolkv"]
        assert p.mean_latency_ns < sw[h]["coherent_rw_pool"].mean_latency_ns
        assert p.mean_latency_ns < sw[h]["naive_unthrottled_migration"].mean_latency_ns
        assert p.mean_latency_ns < sw[h]["isolated_host_dram"].mean_latency_ns
    assert sw[16]["cxl3_poolkv"].speedup_vs_rw > 3.2
