"""Unit and numerical-parity tests for `moe-alltoall-hierarchical-2tier`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import run_all_benchmarks, verify_exact_2tier_combine_parity


def test_exact_fp64_2tier_combine_parity_and_8x_dedup():
    p = verify_exact_2tier_combine_parity(seed=42)
    assert p["max_err"] < 1e-13
    assert abs(p["exact_ib_reduction"] - 8.0) < 1e-9


def test_alg2_cuts_ib_traffic_at_least_3_5x_across_clusters():
    for row in run_all_benchmarks():
        assert row["alg2"].ib_reduction_vs_d1 >= 3.5


def test_alg1_and_alg2_beat_flat_ib_d1_latency():
    for row in run_all_benchmarks():
        assert row["alg1"].comm_latency_ms < row["d1"].comm_latency_ms
        assert row["d1"].comm_latency_ms / row["alg2"].comm_latency_ms >= 3.0


def test_local_nvlink_combine_beats_uncombined_return_d2():
    for row in run_all_benchmarks():
        assert row["alg1"].ib_combine_mb < row["d2"].ib_combine_mb
        assert row["d2"].comm_latency_ms / row["alg2"].comm_latency_ms >= 1.8


def test_hierarchical_a2a_beats_allgather_broadcast_d3():
    for row in run_all_benchmarks():
        assert row["alg2"].ib_total_mb < row["d3"].ib_total_mb * 0.40
        assert row["d3"].comm_latency_ms / row["alg2"].comm_latency_ms >= 2.5


def test_symmetric_dispatch_and_combine_ib_bytes_for_2tier():
    for row in run_all_benchmarks():
        assert abs(row["alg1"].ib_dispatch_mb - row["alg1"].ib_combine_mb) < 1e-9
        assert abs(row["alg2"].ib_dispatch_mb - row["alg2"].ib_combine_mb) < 1e-9
