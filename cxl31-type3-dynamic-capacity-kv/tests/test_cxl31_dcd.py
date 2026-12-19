"""Unit and parity tests for `cxl31-type3-dynamic-capacity-kv`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    CXL31DCDSpec,
    DEFAULT_WORKLOADS,
    align_to_flit,
    evaluate_policy,
    run_all_benchmarks,
    verify_exact_kv_attention_parity,
)


def test_cxl31_flit_alignment() -> None:
    for n in [0, 1, 64, 255, 256, 257, 1025]:
        aligned = align_to_flit(n, 256)
        assert aligned % 256 == 0
        assert aligned >= n
        assert aligned - n < 256


def test_exact_kv_attention_parity() -> None:
    res = verify_exact_kv_attention_parity(prefix_len=48, suffix_len=24, head_dim=64, seed=7)
    assert res["alg1_max_err"] < 1e-13
    assert res["alg2_max_err"] < 1e-13


def test_alg2_beats_alg1_and_all_dead_ends() -> None:
    wl = DEFAULT_WORKLOADS[1]
    a1 = evaluate_policy(wl, "DCD-Watermark-PreAlloc-Extent")
    a2 = evaluate_policy(wl, "CXL31-SharedRO-PrefixExtent-Coalesce")
    d1 = evaluate_policy(wl, "Sync-OnDemand-FineExtent-4MB")
    d2 = evaluate_policy(wl, "Static-Equal-Host-Partition")
    d3 = evaluate_policy(wl, "Coherent-RW-Shared-NoROLock")
    assert a2.total_time_ms * 2.0 <= a1.total_time_ms
    assert a2.total_time_ms * 4.0 <= d1.total_time_ms
    assert a2.total_time_ms * 3.0 <= d2.total_time_ms
    assert a2.total_time_ms * 1.8 <= d3.total_time_ms


def test_ro_extent_eliminates_bi_snoops() -> None:
    for r in run_all_benchmarks():
        assert r["alg2"].bi_snoop_count == 0
        assert r["d3"].bi_snoop_count > 100_000


def test_watermark_eliminates_p99_hotadd_stall() -> None:
    wl = DEFAULT_WORKLOADS[0]
    a1 = evaluate_policy(wl, "DCD-Watermark-PreAlloc-Extent")
    a2 = evaluate_policy(wl, "CXL31-SharedRO-PrefixExtent-Coalesce")
    d1 = evaluate_policy(wl, "Sync-OnDemand-FineExtent-4MB")
    assert a1.p99_alloc_latency_us < 10.0
    assert a2.p99_alloc_latency_us < 5.0
    assert d1.p99_alloc_latency_us > 150.0


def test_shared_ro_saves_pool_capacity() -> None:
    spec = CXL31DCDSpec()
    wl = DEFAULT_WORKLOADS[2]
    a1 = evaluate_policy(wl, "DCD-Watermark-PreAlloc-Extent", spec)
    a2 = evaluate_policy(wl, "CXL31-SharedRO-PrefixExtent-Coalesce", spec)
    assert a2.pool_utilization_frac < a1.pool_utilization_frac
    assert a2.oom_recompute_gib == 0.0
