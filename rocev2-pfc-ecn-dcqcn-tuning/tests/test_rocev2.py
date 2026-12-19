"""Unit and parity tests for `rocev2-pfc-ecn-dcqcn-tuning`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    bdp_kb,
    default_scenarios,
    run_all_benchmarks,
    simulate_policy,
    verify_bdp_conservation,
)


def test_bdp_formula_exact() -> None:
    # 400 Gbps * 16 us = 6400 kbits = 800 KB
    assert abs(bdp_kb(400.0, 16.0) - 800.0) < 1e-12
    # 800 Gbps * 20 us = 16000 kbits = 2000 KB
    assert abs(bdp_kb(800.0, 20.0) - 2000.0) < 1e-12


def test_fluid_queue_conservation() -> None:
    res = verify_bdp_conservation()
    assert res["queue_conservation_err_kb"] < 1e-12


def test_novel_algorithms_zero_pfc_pauses() -> None:
    for sc in default_scenarios():
        m1 = simulate_policy(sc, "alg1_bdp_dualslope")
        m2 = simulate_policy(sc, "alg2_predictive_slope")
        assert m1.pfc_pause_ticks == 0
        assert m2.pfc_pause_ticks == 0
        assert m1.goodput_util_pct >= 85.0
        assert m2.goodput_util_pct >= 85.0


def test_predictive_slope_reduces_tail_queue() -> None:
    for row in run_all_benchmarks():
        assert row["alg2"].p99_queue_kb < row["alg1"].p99_queue_kb


def test_dead_end_d1_late_ecn_triggers_pfc() -> None:
    for row in run_all_benchmarks():
        assert row["d1"].pfc_pause_ticks > 0


def test_dead_end_d2_hairtrigger_starves_link() -> None:
    for row in run_all_benchmarks():
        assert row["d2"].goodput_util_pct <= row["alg1"].goodput_util_pct - 10.0


def test_dead_end_d3_pfc_only_collapses() -> None:
    for row in run_all_benchmarks():
        assert row["d3"].pfc_pause_duty_pct >= 20.0
