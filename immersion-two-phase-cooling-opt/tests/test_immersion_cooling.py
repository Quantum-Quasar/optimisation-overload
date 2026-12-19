"""Unit and physics-parity tests for immersion-two-phase-cooling-opt."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    TankConfig,
    chf_base_enhanced,
    cooling_power_w,
    evaluate_columns,
    nominal_workload_powers_w,
    optimize_subcool_flow_pareto,
    place_chf_blind_top_heavy,
    place_vapor_plume_aware,
    run_full_benchmark,
    run_reactive_throttle_baseline,
)


def test_cubic_pump_affinity_exact() -> None:
    cfg = TankConfig()
    p1, _, _ = cooling_power_w(cfg, 10000.0, 1.0, 5.0)
    p2, _, _ = cooling_power_w(cfg, 10000.0, 2.0, 5.0)
    assert abs(p2 - 8.0 * p1) < 1e-9


def test_bottom_heavy_strictly_beats_top_heavy_in_single_column() -> None:
    cfg = TankConfig(num_columns=1, slots_per_column=2)
    r_bot = evaluate_columns("bot", [[1100.0, 400.0]], cfg, 1.0, 6.0)
    r_top = evaluate_columns("top", [[400.0, 1100.0]], cfg, 1.0, 6.0)
    assert r_bot.max_chf_ratio < r_top.max_chf_ratio


def test_vapor_plume_aware_eliminates_f1_violations() -> None:
    cfg = TankConfig()
    res = run_full_benchmark(cfg)
    assert res["f1"].margin_violations >= 4
    assert res["algo1"].margin_violations == 0
    assert res["algo1"].dryout_slots == 0


def test_pareto_optimizer_beats_fixed_max_flow_power() -> None:
    cfg = TankConfig()
    res = run_full_benchmark(cfg)
    assert res["algo2"].total_cooling_w < 0.45 * res["f2"].total_cooling_w
    assert res["algo2"].max_chf_ratio <= 1.0 - cfg.safety_margin


def test_reactive_throttle_creates_straggler_loss() -> None:
    cfg = TankConfig()
    blind_cols = place_chf_blind_top_heavy(nominal_workload_powers_w(), cfg)
    f3 = run_reactive_throttle_baseline(blind_cols, cfg, 1.0, 6.0)
    assert f3.margin_violations == 0
    assert f3.effective_throughput_ratio < 0.85


def test_chf_monotone_in_flow_and_subcooling() -> None:
    cfg = TankConfig()
    c_low = chf_base_enhanced(cfg, 0.6, 3.0)
    c_mid = chf_base_enhanced(cfg, 1.2, 3.0)
    c_hi = chf_base_enhanced(cfg, 1.2, 10.0)
    assert c_low < c_mid < c_hi


def test_pareto_frontier_non_dominated() -> None:
    cfg = TankConfig()
    cols = place_vapor_plume_aware(nominal_workload_powers_w(), cfg)
    best, frontier = optimize_subcool_flow_pareto(cols, cfg)
    assert best.margin_violations == 0
    for i in range(1, len(frontier)):
        assert frontier[i].total_cooling_w < frontier[i - 1].total_cooling_w
