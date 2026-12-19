"""Unit and energy-conservation tests for battery-bess-peak-shaving-ai."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    CampusConfig,
    generate_ai_campus_load_mw,
    run_coordinated_dr_dvfs_bess,
    run_full_benchmark,
    run_lookahead_mpc_peakshaver,
    run_myopic_threshold_bess,
    run_no_bess_grid_direct,
    run_overcycled_arbitrage_bess,
)


def test_load_trace_has_100mw_plus_peak_and_bursty_ramps() -> None:
    cfg = CampusConfig()
    loads = generate_ai_campus_load_mw(cfg)
    assert len(loads) == 96
    assert max(loads) >= 128.0
    max_jump = max(abs(loads[i] - loads[i - 1]) for i in range(1, len(loads)))
    assert max_jump >= 25.0


def test_coordinated_dr_dvfs_zero_violations_and_high_throughput() -> None:
    cfg = CampusConfig()
    loads = generate_ai_campus_load_mw(cfg)
    a2 = run_coordinated_dr_dvfs_bess(loads, cfg)
    assert a2.dr_violations == 0
    assert a2.ramp_violations == 0
    assert a2.peak_grid_mw <= cfg.grid_contract_cap_mw + 1e-6
    assert a2.throughput_retention_pct >= 94.0


def test_lookahead_mpc_eliminates_ramp_violations() -> None:
    cfg = CampusConfig()
    loads = generate_ai_campus_load_mw(cfg)
    a1 = run_lookahead_mpc_peakshaver(loads, cfg)
    f2 = run_no_bess_grid_direct(loads, cfg)
    assert a1.ramp_violations == 0
    assert f2.ramp_violations >= 5


def test_myopic_threshold_hits_soc_cliff_during_dr() -> None:
    cfg = CampusConfig()
    loads = generate_ai_campus_load_mw(cfg)
    f1 = run_myopic_threshold_bess(loads, cfg)
    assert f1.dr_violations >= 4
    assert f1.min_soc <= cfg.soc_min + 1e-6
    assert f1.peak_grid_mw >= 120.0


def test_overcycled_arbitrage_wear_explosion() -> None:
    cfg = CampusConfig()
    loads = generate_ai_campus_load_mw(cfg)
    a2 = run_coordinated_dr_dvfs_bess(loads, cfg)
    f3 = run_overcycled_arbitrage_bess(loads, cfg)
    assert f3.wear_cost_usd >= 3.0 * a2.wear_cost_usd


def test_full_benchmark_cost_dominance() -> None:
    res = run_full_benchmark()
    assert res["algo2"].net_daily_cost_usd < res["f1"].net_daily_cost_usd
    assert res["algo2"].net_daily_cost_usd < res["f2"].net_daily_cost_usd
    assert res["algo2"].net_daily_cost_usd < res["f3"].net_daily_cost_usd
