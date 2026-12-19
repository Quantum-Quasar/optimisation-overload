"""Unit and numerical parity tests for `cxl-memory-pooling-tiered-moe`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    MoeClusterWorkload,
    eval_cxl31_ro_shared_cold_pool,
    eval_d1_local_hostdram_duplication,
    eval_d2_all_experts_cxl_nohbm,
    eval_d3_cxl_rw_snoop_storm,
    eval_router_speculative_cxl_prefetch,
    run_all_benchmarks,
    verify_exact_moe_dispatch_parity,
)


def test_exact_fp64_moe_dispatch_parity():
    p = verify_exact_moe_dispatch_parity(seed=101)
    assert p["alg1_max_err"] < 1e-13
    assert p["alg2_max_err"] < 1e-13


def test_cxl31_eliminates_16x_cold_ram_duplication():
    wl = MoeClusterWorkload("Test-16H", 16, 256, 60, 40.0, 0.25, 0.80, 16, 8000.0, 64.0, 0.85)
    a1 = eval_cxl31_ro_shared_cold_pool(wl)
    d1 = eval_d1_local_hostdram_duplication(wl)
    assert abs(d1.cluster_cold_ram_gb / a1.cluster_cold_ram_gb - 16.0) < 1e-9
    assert a1.ram_dedup_factor == 16.0


def test_speculative_prefetch_cuts_exposed_cxl_stall():
    wl = MoeClusterWorkload("Test-Spec", 16, 256, 60, 40.0, 0.25, 0.80, 16, 8000.0, 64.0, 0.85)
    a1 = eval_cxl31_ro_shared_cold_pool(wl)
    a2 = eval_router_speculative_cxl_prefetch(wl)
    assert a2.exposed_cxl_ms < 0.25 * a1.exposed_cxl_ms
    assert a2.layer_latency_ms < a1.layer_latency_ms


def test_d2_all_cxl_nohbm_saturates_link():
    wl = MoeClusterWorkload("Test-NoHBM", 16, 256, 60, 40.0, 0.25, 0.80, 16, 8000.0, 64.0, 0.85)
    a1 = eval_cxl31_ro_shared_cold_pool(wl)
    d2 = eval_d2_all_experts_cxl_nohbm(wl)
    assert d2.layer_latency_ms >= 3.5 * a1.layer_latency_ms


def test_d3_rw_snoop_storm_degrades_cxl_latency():
    wl = MoeClusterWorkload("Test-Snoop", 16, 256, 60, 40.0, 0.25, 0.80, 16, 8000.0, 64.0, 0.85)
    a1 = eval_cxl31_ro_shared_cold_pool(wl)
    d3 = eval_d3_cxl_rw_snoop_storm(wl)
    assert d3.layer_latency_ms >= 2.0 * a1.layer_latency_ms


def test_all_benchmarks_complete():
    rows = run_all_benchmarks()
    assert len(rows) == 4
    for r in rows:
        assert r["alg2"].layer_latency_ms < r["alg1"].layer_latency_ms < r["d3"].layer_latency_ms < r["d2"].layer_latency_ms
