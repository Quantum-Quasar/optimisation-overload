"""Unit and optical-link parity tests for silicon-photonics-wdm-ring-mux."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    PhotonicLinkParams,
    algo1_cyclic_reassignment_tuning_mw,
    crosstalk_penalty_db,
    naive_fixed_order_tuning_mw,
    run_benchmark,
    sample_ring_resonances,
)


def test_cyclic_reassignment_strictly_dominates_fixed_order() -> None:
    p = PhotonicLinkParams()
    comb = [i * (p.fsr_nm / 32) for i in range(32)]
    for seed in (1, 7, 42, 99):
        rings = sample_ring_resonances(32, seed=seed, params=p)
        p_fixed = naive_fixed_order_tuning_mw(rings, comb, p)
        p_cyc, _ = algo1_cyclic_reassignment_tuning_mw(rings, comb, p)
        assert p_cyc < 0.30 * p_fixed


def test_crosstalk_increases_with_channel_density() -> None:
    xt16 = crosstalk_penalty_db(16, 10000.0)
    xt32 = crosstalk_penalty_db(32, 10000.0)
    xt64 = crosstalk_penalty_db(64, 10000.0)
    assert xt16 < xt32 < xt64


def test_algo1_heater_and_total_energy_savings() -> None:
    res = run_benchmark()
    assert res["algo1"].ber_compliant
    assert res["algo1"].p_heater_mw < 0.20 * res["f1"].p_heater_mw
    assert res["algo1"].energy_pj_per_bit < res["f1"].energy_pj_per_bit


def test_algo2_pareto_frontier_strictly_monotonic() -> None:
    res = run_benchmark()
    frontier = res["algo2_frontier"]
    assert len(frontier) >= 3
    for a, b in zip(frontier, frontier[1:]):
        assert a.energy_pj_per_bit < b.energy_pj_per_bit
        assert a.aggregate_bw_gbps < b.aggregate_bw_gbps


def test_f2_overdense_fails_ber_crosstalk() -> None:
    res = run_benchmark()
    assert not res["f2"].ber_compliant
    assert res["f2"].xtalk_penalty_db > 2.5


def test_f3_untracked_thermal_drift_fails_ber() -> None:
    res = run_benchmark()
    assert not res["f3"].ber_compliant
    assert res["f3"].total_loss_db > res["f1"].total_loss_db + 10.0
