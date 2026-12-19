"""Unit and TCO-accounting parity tests for `llm-cost-per-token-roofline-tco`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    HOURS_3_YEARS,
    compute_hourly_node_tco,
    get_default_hardware,
    run_all_benchmarks,
    verify_tco_accounting_identities,
)


def test_three_year_hours_constant() -> None:
    assert HOURS_3_YEARS == 26280


def test_tco_accounting_exact_fp64_parity() -> None:
    errs = verify_tco_accounting_identities()
    assert errs["max_hr_err"] < 1e-13
    assert errs["max_blend_err"] < 1e-13


def test_opex_strictly_positive_and_pue_monotone() -> None:
    hw_dlc = get_default_hardware()
    hw_air = hw_dlc.__class__(**{**hw_dlc.__dict__, "pue": 1.35})
    tot_dlc, cap_dlc, pow_dlc, _ = compute_hourly_node_tco(hw_dlc)
    tot_air, _, pow_air, _ = compute_hourly_node_tco(hw_air)
    assert tot_dlc > cap_dlc
    assert pow_air > pow_dlc
    assert tot_air > tot_dlc


def test_disaggregated_beats_colocated_and_d2() -> None:
    for row in run_all_benchmarks():
        assert row["alg2"].blended_usd_per_1m < row["alg1"].blended_usd_per_1m
        assert row["alg1"].blended_usd_per_1m * 3.0 <= row["d2"].blended_usd_per_1m


def test_dead_end_d1_catastrophic_underestimation() -> None:
    for row in run_all_benchmarks():
        assert row["alg2"].blended_usd_per_1m >= 2.5 * row["d1"].blended_usd_per_1m


def test_dead_end_d3_omits_opex() -> None:
    for row in run_all_benchmarks():
        assert row["d3"].power_hr_usd == 0.0
        assert row["d3"].colo_hr_usd == 0.0
        assert row["d3"].hourly_node_usd < 0.88 * row["alg1"].hourly_node_usd
