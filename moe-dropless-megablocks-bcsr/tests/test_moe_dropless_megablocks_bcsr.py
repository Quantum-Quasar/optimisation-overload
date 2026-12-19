"""Unit and numerical-parity tests for `moe-dropless-megablocks-bcsr`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    WorkloadConfig,
    evaluate_workload,
    run_all_benchmarks,
    verify_exact_bcsr_parity,
)


def test_exact_fp64_bcsr_parity():
    p = verify_exact_bcsr_parity(seed=42)
    assert p["alg1_max_err"] < 1e-13
    assert p["alg2_max_err"] < 1e-13
    assert p["alg1_drops"] == 0.0
    assert p["alg2_drops"] == 0.0


def test_d1_static_cf1_drops_tokens_under_skew():
    p = verify_exact_bcsr_parity(seed=42)
    assert p["d1_drop_rate"] >= 0.25
    assert p["d1_max_err"] > 0.5


def test_alg2_reduces_padding_on_fine_grained_experts():
    cfg = WorkloadConfig("Fine-128E", num_tokens=2048, num_experts=128, top_k=4, d_model=4096, d_ff=1536, zipf_alpha=1.2)
    res = evaluate_workload(cfg, seed=7)
    assert res["alg2"].padded_assignments < res["alg1"].padded_assignments
    assert res["alg2"].padding_waste_frac < res["alg1"].padding_waste_frac


def test_alg2_beats_d2_overprovisioned_padding():
    for row in run_all_benchmarks():
        assert row["d2"].latency_ms / row["alg2"].latency_ms >= 1.8
        assert row["d2"].padding_waste_frac >= 0.55


def test_alg2_beats_d3_unpacked_scalar_loop():
    for row in run_all_benchmarks():
        assert row["d3"].latency_ms / row["alg2"].latency_ms >= 4.0


def test_zero_drops_across_all_workloads():
    for row in run_all_benchmarks():
        assert row["alg1"].dropped_tokens == 0
        assert row["alg2"].dropped_tokens == 0
