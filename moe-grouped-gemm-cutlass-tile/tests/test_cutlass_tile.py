"""Unit & parity tests for `moe-grouped-gemm-cutlass-tile`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    generate_skewed_expert_counts,
    run_all_benchmarks,
    verify_tiled_gemm_fp64_parity,
)


def test_exact_fp64_gemm_parity():
    p = verify_tiled_gemm_fp64_parity(seed=42)
    assert p["max_err_dynamic_tile"] < 1e-12
    assert p["max_err_splitk"] < 1e-12


def test_alg2_beats_static_bm128_and_bm16():
    for r in run_all_benchmarks():
        assert r["d1"].total_latency_us / r["alg2"].total_latency_us >= 1.40
        assert r["d2"].total_latency_us / r["alg2"].total_latency_us >= 1.30


def test_alg2_beats_sequential_launches_by_2x():
    for r in run_all_benchmarks():
        assert r["d3"].total_latency_us / r["alg2"].total_latency_us >= 2.00
        assert r["alg2"].num_launches == 1


def test_d1_bm128_high_mma_padding_waste():
    for r in run_all_benchmarks():
        assert r["d1"].mma_padding_waste_rate >= 0.45


def test_d2_bm16_hbm_traffic_blowup():
    for r in run_all_benchmarks():
        assert r["d2"].hbm_traffic_gb >= 1.35 * r["alg2"].hbm_traffic_gb


def test_skewed_counts_exact_conservation():
    c = generate_skewed_expert_counts(64, 2048, 1.3, seed=99)
    assert int(c.sum()) == 2048
    assert c.shape == (64,)
