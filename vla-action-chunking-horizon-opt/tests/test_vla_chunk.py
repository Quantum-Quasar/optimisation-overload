"""Unit and parity tests for `vla-action-chunking-horizon-opt`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, run_vla_workload, simulate_vla_controller


def test_receding_horizon_zero_stalls_and_4x_reduction():
    r = run_vla_workload("PickPlace-MildContact", disturbance_intensity=0.8, seed=42)
    assert r["alg1"].realtime_stall_ticks == 0
    assert r["alg1"].call_reduction_ratio >= 3.9


def test_adaptive_horizon_fewer_calls_than_fixed_stride():
    r = run_vla_workload("PegInsert-ModerateShock", disturbance_intensity=1.2, seed=42)
    assert r["alg2"].realtime_stall_ticks == 0
    assert r["alg2"].vla_calls < r["alg1"].vla_calls
    assert r["alg2"].call_reduction_ratio >= 5.0


def test_dead_end_d1_single_step_stalls_realtime():
    r = run_vla_workload("PickPlace-MildContact", disturbance_intensity=0.8, seed=42)
    assert r["d1"].realtime_stall_ticks >= 100


def test_dead_end_d2_open_loop_h32_rmse_blowup():
    r = run_vla_workload("DynamicCatch-HighDist", disturbance_intensity=1.6, seed=42)
    assert r["d2"].tracking_rmse > 1.8 * r["alg1"].tracking_rmse


def test_dead_end_d3_uncompensated_latency_phase_lag():
    r = run_vla_workload("PegInsert-ModerateShock", disturbance_intensity=1.2, seed=42)
    assert r["d3"].tracking_rmse > 1.8 * r["alg1"].tracking_rmse


def test_temporal_ensembling_reduces_action_jerk():
    ens = simulate_vla_controller("ens", use_ensembling=True, base_stride=4, horizon=16, seed=42)
    no_ens = simulate_vla_controller("no_ens", use_ensembling=False, base_stride=4, horizon=16, seed=42)
    assert ens.mean_action_jerk < no_ens.mean_action_jerk


def test_all_benchmarks_deterministic():
    r1 = run_all_benchmarks(seed=42)
    r2 = run_all_benchmarks(seed=42)
    assert r1 == r2
