"""Unit and bit-exactness tests for `huffman-rans-weight-entropy-decode`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    RANS_M,
    WARP_LANES,
    build_rans_table,
    evaluate_workload,
    generate_int4_weights,
    huffman_avg_bits,
    rans_decode_interleaved,
    rans_encode_interleaved,
    run_all_benchmarks,
    shannon_entropy_bits,
)


def test_rans_table_exact_sum():
    w = generate_int4_weights(4096, 1.0, 1.8, 0.5, seed=7)
    tbl = build_rans_table(w)
    assert sum(tbl.freqs) == RANS_M
    assert tbl.cdfs[-1] == RANS_M
    assert all(f >= 1 for f in tbl.freqs)


def test_rans_32lane_bit_exact_roundtrip():
    w = generate_int4_weights(8192, 1.1, 1.9, 0.6, seed=99)
    tbl = build_rans_table(w)
    states, words = rans_encode_interleaved(w, tbl, lanes=WARP_LANES)
    dec = rans_decode_interleaved(states, words, tbl, len(w), lanes=WARP_LANES)
    assert np.array_equal(dec, w)


def test_rans_approaches_shannon_entropy():
    w = generate_int4_weights(16384, 1.0, 1.7, 0.65, seed=11)
    h = shannon_entropy_bits(w)
    tbl = build_rans_table(w)
    _, words = rans_encode_interleaved(w, tbl, lanes=WARP_LANES)
    bpw = (len(words) * 16) / len(w)
    assert bpw < h + 0.10
    assert bpw < 3.20


def test_adaptive_alg2_beats_alg1_and_int4():
    r = evaluate_workload("Test-Mixed", 0.65, 2.30, 0.65, seed=42)
    assert r["alg1"].exact_mismatches == 0
    assert r["alg2"].exact_mismatches == 0
    assert r["alg2"].bits_per_weight < r["alg1"].bits_per_weight
    assert r["alg2"].speedup_vs_int4 >= 1.30


def test_d2_serial_rans_is_compute_stalled():
    r = evaluate_workload("Test-Serial", 1.0, 1.8, 0.65, seed=42)
    assert r["d2"].decode_alu_us > 5.0 * r["d2"].hbm_time_us
    assert r["d2"].speedup_vs_int4 < 0.25


def test_d3_huffman_divergent_underperforms():
    w = generate_int4_weights(8192, 1.0, 1.8, 0.6, seed=55)
    assert huffman_avg_bits(w) >= shannon_entropy_bits(w)
    r = evaluate_workload("Test-Huff", 1.0, 1.8, 0.65, seed=42)
    assert r["d3"].speedup_vs_int4 < 0.90
    assert r["alg2"].effective_int4_bw_gbs > 1.5 * r["d3"].effective_int4_bw_gbs


def test_all_benchmarks_pass_parity():
    rows = run_all_benchmarks()
    assert len(rows) == 4
    for r in rows:
        assert r["alg1"].exact_mismatches == 0
        assert r["alg2"].exact_mismatches == 0
