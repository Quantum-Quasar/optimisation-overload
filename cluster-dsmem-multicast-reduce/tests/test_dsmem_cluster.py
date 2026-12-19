"""Unit and parity tests for `cluster-dsmem-multicast-reduce`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import run_all_benchmarks, verify_splitk_dsmem_reduction_parity


def test_exact_fp64_splitk_dsmem_parity() -> None:
    p = verify_splitk_dsmem_reduction_parity(seed=77)
    assert p["alg1_max_err"] < 1e-13
    assert p["alg2_max_err"] < 1e-13


def test_exact_4x_hbm_traffic_reduction_vs_atomic() -> None:
    for r in run_all_benchmarks():
        a1, a2, d1 = r["alg1"], r["alg2"], r["d1"]
        assert d1.hbm_splitk_traffic_bytes == 4 * a1.hbm_splitk_traffic_bytes
        assert d1.hbm_splitk_traffic_bytes == 4 * a2.hbm_splitk_traffic_bytes


def test_exact_9x_hbm_traffic_reduction_vs_two_kernel() -> None:
    for r in run_all_benchmarks():
        a1, d2 = r["alg1"], r["d2"]
        assert d2.hbm_splitk_traffic_bytes == 9 * a1.hbm_splitk_traffic_bytes


def test_cluster4_zero_sm_quantization_vs_cluster16() -> None:
    for r in run_all_benchmarks():
        a1, d3 = r["alg1"], r["d3"]
        assert a1.idle_sms_quantization == 0
        assert d3.idle_sms_quantization == 4


def test_ring_overlap_beats_tree_on_reduction_latency() -> None:
    for r in run_all_benchmarks():
        a1, a2 = r["alg1"], r["alg2"]
        assert a2.reduction_latency_us < a1.reduction_latency_us * 0.5
        assert a2.total_latency_us < a1.total_latency_us


def test_dsmem_beats_all_three_dead_ends() -> None:
    for r in run_all_benchmarks():
        a2, d1, d2, d3 = r["alg2"], r["d1"], r["d2"], r["d3"]
        assert d1.total_latency_us > a2.total_latency_us
        assert d2.total_latency_us > a2.total_latency_us
        assert d3.total_latency_us > a2.total_latency_us
