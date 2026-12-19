"""Unit and optimality tests for `carbon-aware-geo-training-sched/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from carbon_models import (  # noqa: E402
    ClusterCarbonConfig,
    evaluate_schedule,
    generate_geo_carbon_traces,
    migration_breakeven_delta_ci,
)
from schedulers import (  # noqa: E402
    run_all_benchmarks,
    schedule_embodied_opt_dp,
    schedule_naive_greedy_chasing,
    schedule_static_single_region,
    schedule_temporal_pause_resume,
)


def test_geo_carbon_traces_shape_and_bounds() -> None:
    """Generated 4-region diurnal traces are deterministic and within realistic [35, 500] g/kWh."""
    t1 = generate_geo_carbon_traces(horizon_h=168, seed=42)
    t2 = generate_geo_carbon_traces(horizon_h=168, seed=42)
    assert t1.shape == (168, 4)
    assert np.array_equal(t1, t2)
    assert float(np.min(t1)) >= 35.0
    assert float(np.max(t1)) <= 500.0


def test_migration_breakeven_delta_ci_exact() -> None:
    """Break-even Delta_CI* matches (1000 * C_mig) / (P_active * dwell_h)."""
    assert migration_breakeven_delta_ci(45.0, 500.0, 1.0) == pytest.approx(90.0)
    assert migration_breakeven_delta_ci(12.0, 500.0, 2.0) == pytest.approx(12.0)


def test_lifecycle_carbon_identity_in_evaluator() -> None:
    """evaluate_schedule satisfies exact total_co2 = op + emb + mig."""
    cfg = ClusterCarbonConfig()
    traces = generate_geo_carbon_traces(horizon_h=24, seed=7)
    actions = [("run", 0)] * 10 + [("pause", 0)] * 4 + [("run", 1)] * 10
    m = evaluate_schedule(actions, traces, cfg, required_work_h=20, sync_migration=False)
    assert m["total_co2_kg"] == pytest.approx(m["op_co2_kg"] + m["emb_co2_kg"] + m["mig_co2_kg"])
    assert m["n_migrations"] == 1.0
    assert m["n_pauses"] == 4.0


def test_embodied_opt_dp_dominates_all_baselines() -> None:
    """EmbodiedOpt-CarbonSched beats Static, Naive Chasing, and Temporal Pause with 100% SLO."""
    cfg = ClusterCarbonConfig()
    traces = generate_geo_carbon_traces(horizon_h=168, seed=42)
    W = 120
    st = schedule_static_single_region(traces, cfg, W, region=0)
    naive = schedule_naive_greedy_chasing(traces, cfg, W)
    tp = schedule_temporal_pause_resume(traces, cfg, W, region=0)
    dp = schedule_embodied_opt_dp(traces, cfg, W, hysteresis_dwell_h=2.0)

    assert dp["deadline_met"] == 1.0
    assert dp["total_co2_kg"] < st["total_co2_kg"] * 0.66
    assert dp["total_co2_kg"] < naive["total_co2_kg"]
    assert dp["total_co2_kg"] < tp["total_co2_kg"]
    assert dp["mig_co2_kg"] < naive["mig_co2_kg"] * 0.25


def test_temporal_pausing_inflates_lifecycle_co2_above_embodied_threshold() -> None:
    """Graveyard 2: Pure temporal pausing inflates total CO2 once E_emb >= 40 kg/h."""
    res = run_all_benchmarks(seed=42)
    sw = {r["embodied_kg_per_h"]: r for r in res["embodied_sweep"]}
    assert sw[10.0]["temporal_delta_vs_static_pct"] < -5.0
    assert sw[40.0]["temporal_delta_vs_static_pct"] > 1.0
    assert sw[100.0]["temporal_delta_vs_static_pct"] > 10.0
    assert sw[100.0]["dp_savings_vs_static_pct"] > 25.0


def test_zero_slack_deadline_violation_vs_dp_compliance() -> None:
    """Graveyard 3: Threshold temporal pausing fails SLO at 0h slack while DP meets SLO."""
    cfg = ClusterCarbonConfig()
    traces = generate_geo_carbon_traces(horizon_h=120, seed=42)
    tp = schedule_temporal_pause_resume(traces, cfg, required_work_h=120, region=0, ci_pause_threshold=200.0)
    dp = schedule_embodied_opt_dp(traces, cfg, required_work_h=120, hysteresis_dwell_h=2.0)
    assert tp["deadline_met"] == 0.0
    assert tp["active_hours"] < 60.0
    assert dp["deadline_met"] == 1.0
