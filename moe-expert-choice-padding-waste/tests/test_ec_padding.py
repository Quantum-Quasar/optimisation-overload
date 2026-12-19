"""Unit & parity tests for `moe-expert-choice-padding-waste`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    generate_skewed_router_logits,
    run_all_benchmarks,
    verify_conservation_and_causality,
)


def test_exact_causality_and_zero_padding():
    res = verify_conservation_and_causality(seed=42)
    assert res["alg1_causal_leakage"] == 0.0
    assert res["alg2_causal_leakage"] == 0.0
    assert res["alg1_padding_waste"] == 0.0
    assert res["alg2_padding_waste"] == 0.0


def test_alg2_eliminates_token_starvation():
    res = verify_conservation_and_causality(seed=77)
    assert res["alg2_zero_expert_rate"] == 0.0
    assert res["alg2_conservation_err"] == 0.0


def test_d1_vanilla_seq_ec_leaks_future_tokens():
    rows = run_all_benchmarks()
    for r in rows:
        assert r["d1"].causal_leakage_rate >= 0.30


def test_d2_tc_cf1_drops_and_pads_under_zipf():
    rows = run_all_benchmarks()
    for r in rows:
        assert r["d2"].token_drop_rate >= 0.15
        assert r["d2"].padding_waste_rate >= 0.15


def test_d3_tc_cf2_wastes_half_compute():
    rows = run_all_benchmarks()
    for r in rows:
        assert r["d3"].padding_waste_rate >= 0.50


def test_deterministic_logit_generation():
    a = generate_skewed_router_logits(16, 16, 8, 1.2, seed=123)
    b = generate_skewed_router_logits(16, 16, 8, 1.2, seed=123)
    assert (a == b).all()
