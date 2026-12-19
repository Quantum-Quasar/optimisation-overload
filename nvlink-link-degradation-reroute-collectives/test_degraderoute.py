"""Pytest suite for `nvlink-link-degradation-reroute-collectives`."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    NVSWITCH_8GPU,
    IB_POD_512GPU,
    simulate_topology,
    run_all_scenarios,
    probe_graveyard_failures,
)


@pytest.mark.parametrize("topo", [NVSWITCH_8GPU, IB_POD_512GPU])
@pytest.mark.parametrize("n_degraded", [1, 2])
def test_degraderoute_beats_uniform_and_bypass(topo, n_degraded: int) -> None:
    r = simulate_topology(topo, n_degraded=n_degraded)
    assert r["degraderoute_ms"] < r["uniform_ms"] <= r["naive_bypass_ms"]
    assert abs(r["degraderoute_eff_pct"] - r["theoretical_mincut_pct"]) < 1.0
    if n_degraded == 1:
        assert r["degraderoute_eff_pct"] >= 93.0
        assert r["speedup_vs_uniform"] >= 1.82
    else:
        assert r["degraderoute_eff_pct"] >= 87.0
        assert r["speedup_vs_uniform"] >= 1.70
        assert r["speedup_vs_bypass"] >= 2.50


def test_healthy_zero_degradation_parity() -> None:
    for topo in [NVSWITCH_8GPU, IB_POD_512GPU]:
        r = simulate_topology(topo, n_degraded=0, reroute_overhead_pct=0.0)
        assert r["healthy_ms"] == pytest.approx(r["uniform_ms"])
        assert r["healthy_ms"] == pytest.approx(r["degraderoute_ms"])
        assert r["theoretical_mincut_pct"] == pytest.approx(100.0)


def test_uniform_ring_bottleneck_collapse_50pct() -> None:
    r_nv = simulate_topology(NVSWITCH_8GPU, n_degraded=1)
    r_ib = simulate_topology(IB_POD_512GPU, n_degraded=1)
    assert 49.0 < r_nv["uniform_eff_pct"] < 52.0
    assert 49.0 < r_ib["uniform_eff_pct"] < 52.0


def test_naive_bypass_collision_worse_than_uniform_at_d2() -> None:
    r = simulate_topology(IB_POD_512GPU, n_degraded=2)
    assert r["naive_bypass_ms"] > r["uniform_ms"]
    assert r["naive_bypass_eff_pct"] < 35.0


def test_horizon_extension_over_uniform() -> None:
    for r in run_all_scenarios():
        assert r["crossover_steps_dr"] > 6.0 * r["crossover_steps_uniform"]


def test_graveyard_failure_modes_quantified() -> None:
    gv = probe_graveyard_failures()
    assert gv["G1_uniform_ring_straggler_collapse"]["speedup_dr_vs_uniform"] > 1.82
    assert gv["G2_naive_single_bypass_saturation"]["d2_speedup_dr_vs_bypass"] > 2.50
    assert gv["G3_blind_abort_and_restart_short_horizon"]["wasted_time_ratio_x"] > 800.0
    assert gv["G4_degraded_continue_under_severe_collapse"]["should_restart_for_50000_steps"] is True
