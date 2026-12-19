"""Unit and parity tests for `jit-specialized-sparse-mask-gen`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    PatternSpec,
    classify_pattern_tiles,
    eval_all_methods,
    run_all_benchmarks,
    verify_attention_parity,
)


def test_exact_fp64_attention_parity_all_patterns():
    max_err, mm = verify_attention_parity(seed=99)
    assert max_err < 1e-13
    assert mm == 0


def test_causal_16k_tile_counts_match_closed_form():
    cm = classify_pattern_tiles(PatternSpec("Causal-16K", 16384, 64, "causal"))
    assert cm.num_tiles_q == 256
    assert cm.full_tiles == 32640
    assert cm.empty_tiles == 32640
    assert cm.partial_tiles == 256
    assert cm.full_runs == 255


def test_zero_warp_divergence_for_both_jit_algorithms():
    for row in run_all_benchmarks():
        assert row["alg1"].divergent_warp_fraction == 0.0
        assert row["alg2"].divergent_warp_fraction == 0.0
        assert row["d2"].divergent_warp_fraction > 0.0


def test_rle_beats_csr_metadata_and_d3_hbm_wall():
    for row in run_all_benchmarks():
        assert row["alg2"].metadata_bytes < row["alg1"].metadata_bytes
        assert row["alg1"].metadata_bytes / row["alg2"].metadata_bytes >= 4.5
        assert row["alg2"].metadata_compression_vs_d3 >= 25000.0


def test_document_packed_and_sliding_window_massive_speedup_vs_dense():
    doc = eval_all_methods(PatternSpec("DocumentPacked-16K", 16384, 64, "doc_packed"))
    sw = eval_all_methods(PatternSpec("SlidingWindow+Sink-16K", 16384, 64, "sliding_sink"))
    assert doc["alg2"].speedup_vs_d1 >= 18.0
    assert sw["alg2"].speedup_vs_d1 >= 20.0


def test_jit_beats_mixed_warp_and_materialized_hbm_everywhere():
    for row in run_all_benchmarks():
        assert row["alg2"].effective_tile_cost < row["d2"].effective_tile_cost
        assert row["alg2"].effective_tile_cost < row["d3"].effective_tile_cost
        assert row["alg2"].effective_tile_cost < row["d1"].effective_tile_cost
