"""Unit & parity tests for `moe-token-dropping-capacity-curve`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    run_all_benchmarks,
    verify_budget_conservation_and_pareto_dominance,
)


def test_exact_budget_conservation_and_pareto_dominance():
    p = verify_budget_conservation_and_pareto_dominance(seed=42)
    assert p["budget_conservation_err"] == 0.0
    assert p["alg2_eff_cf"] < p["d1_eff_cf"]
    assert p["alg2_drop_rate"] < p["d1_drop_rate"]


def test_alg1_heterogeneous_waterfill_cuts_drops_under_3pct():
    for r in run_all_benchmarks():
        assert r["alg1"].token_drop_rate <= 0.03
        assert r["alg1"].effective_cf < r["d1"].effective_cf


def test_alg2_overflow_reroute_under_1pct_drops():
    for r in run_all_benchmarks():
        assert r["alg2"].token_drop_rate <= 0.01
        assert r["alg2"].token_drop_rate <= r["alg1"].token_drop_rate


def test_d1_uniform_cf125_high_drops():
    for r in run_all_benchmarks():
        assert r["d1"].token_drop_rate >= 0.25


def test_d2_uniform_cf300_padding_waste_floor():
    for r in run_all_benchmarks():
        assert r["d2"].padding_waste_rate >= 0.66


def test_d3_random_drop_worse_mass_loss_than_score_sorted():
    for r in run_all_benchmarks():
        assert r["d3"].routing_mass_loss >= r["d1"].routing_mass_loss * 1.05
        assert r["d3"].routing_mass_loss >= 0.30
