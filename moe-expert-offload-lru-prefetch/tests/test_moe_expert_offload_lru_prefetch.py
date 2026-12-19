"""Unit and numerical-parity tests for `moe-expert-offload-lru-prefetch`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    run_all_benchmarks,
    verify_exact_prefetch_fp64_parity,
)


def test_exact_fp64_prefetch_parity():
    p = verify_exact_prefetch_fp64_parity(seed=42)
    assert p["alg1_max_err"] < 1e-13
    assert p["alg2_max_err"] < 1e-13
    assert p["lookahead_recall"] >= 0.90


def test_both_novel_algorithms_exceed_95pct_overlap():
    for row in run_all_benchmarks():
        assert row["alg1"].overlap_fraction > 0.95
        assert row["alg2"].overlap_fraction > 0.95


def test_lfu_pinning_beats_pure_lru_hit_rate():
    for row in run_all_benchmarks():
        assert row["alg2"].vram_hit_rate > row["d2"].vram_hit_rate
        assert row["alg2"].transferred_mb_per_layer < row["d2"].transferred_mb_per_layer


def test_lookahead_beats_demand_only_synchronous():
    for row in run_all_benchmarks():
        assert row["d1"].overlap_fraction == 0.0
        assert row["d1"].total_layer_ms / row["alg2"].total_layer_ms >= 1.50


def test_selective_offload_crushes_sequential_streaming():
    for row in run_all_benchmarks():
        assert row["d3"].total_layer_ms / row["alg2"].total_layer_ms >= 5.5


def test_exposed_stall_cut_by_over_20x_vs_d1():
    for row in run_all_benchmarks():
        assert row["alg2"].exposed_stall_ms < row["d1"].exposed_stall_ms * 0.05
