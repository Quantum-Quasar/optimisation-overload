"""Unit and invariant tests for `online-crc-agent-drift`."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from workload import DEFAULT_STAGE_COSTS, generate_stream
from algorithms import (
    run_naive_confidence,
    run_online_acd_crc,
    run_periodic_recal_crc,
    run_static_split_crc,
    solve_kkt_dag_budget,
    split_crc_threshold,
)


def test_split_crc_threshold_monotone_in_alpha() -> None:
    rng = np.random.default_rng(7)
    conf = rng.uniform(0.1, 0.99, size=600)
    err = (rng.random(600) < (1.0 - conf)).astype(np.float64)
    t_strict = split_crc_threshold(conf, err, alpha=0.03)
    t_mid = split_crc_threshold(conf, err, alpha=0.05)
    t_loose = split_crc_threshold(conf, err, alpha=0.10)
    assert t_strict >= t_mid >= t_loose


def test_kkt_dag_budget_feasibility_and_stationarity() -> None:
    for pressure in (0.0, 0.25, 0.5, 1.0, 2.0):
        eps, res = solve_kkt_dag_budget(0.05, DEFAULT_STAGE_COSTS, ood_pressure=pressure)
        assert np.all(eps > 0.0)
        assert abs(float(np.sum(eps)) - 0.05) < 1e-12
        assert res < 1e-12
        # Dominant cascade stage gets largest error budget (asymmetric KKT property)
        assert eps[2] > eps[1] > eps[0]


def test_stream_determinism() -> None:
    s1 = generate_stream("abrupt_shift", n_queries=1000, seed=123)
    s2 = generate_stream("abrupt_shift", n_queries=1000, seed=123)
    assert np.array_equal(s1.difficulties, s2.difficulties)
    assert np.allclose(s1.conf_8b, s2.conf_8b)
    assert np.array_equal(s1.err_8b, s2.err_8b)


def test_online_acd_crc_dominates_under_abrupt_shift() -> None:
    st = generate_stream("abrupt_shift", n_queries=5000, seed=20261218)
    r_static = run_static_split_crc(st, alpha=0.05)
    r_naive = run_naive_confidence(st, alpha=0.05)
    r_period = run_periodic_recal_crc(st, alpha=0.05, recal_period=500)
    r_online = run_online_acd_crc(st, alpha=0.05)

    assert r_online.empirical_risk < 0.06
    assert r_online.peak_window_risk < 0.12
    assert r_online.peak_window_risk < r_period.peak_window_risk / 3.0
    assert r_online.post_shift_risk < r_static.post_shift_risk / 5.0
    assert r_online.post_shift_risk < r_naive.post_shift_risk / 5.0
    assert r_online.recovery_time < r_period.recovery_time
    assert len(r_online.shift_detections) >= 1


def test_online_acd_crc_bursty_spikes_risk_and_savings() -> None:
    st = generate_stream("bursty_spikes", n_queries=5000, seed=20261218)
    r_period = run_periodic_recal_crc(st, alpha=0.05, recal_period=500)
    r_online = run_online_acd_crc(st, alpha=0.05)

    assert r_online.empirical_risk <= 0.05
    assert r_online.peak_window_risk < 0.12
    assert r_online.peak_window_risk < r_period.peak_window_risk / 4.0
    assert r_online.savings_vs_frontier_pct >= 50.0


def test_online_acd_crc_stationary_low_risk_and_cost_savings() -> None:
    st = generate_stream("stationary", n_queries=5000, seed=20261218)
    r_online = run_online_acd_crc(st, alpha=0.05)

    assert r_online.empirical_risk <= 0.05
    assert r_online.savings_vs_frontier_pct >= 70.0
    assert float(np.max(r_online.kkt_residuals)) < 1e-12


def test_delayed_feedback_degrades_peak_risk() -> None:
    st = generate_stream("bursty_spikes", n_queries=5000, seed=20261218)
    r_live = run_online_acd_crc(st, alpha=0.05, feedback_delay=0)
    r_delayed = run_online_acd_crc(st, alpha=0.05, feedback_delay=150)
    assert r_delayed.peak_window_risk > r_live.peak_window_risk + 0.15


def test_thresholds_always_clipped_in_bounds() -> None:
    st = generate_stream("gradual_drift", n_queries=3000, seed=20261218)
    r_online = run_online_acd_crc(st, alpha=0.05)
    assert np.all(r_online.taus >= 0.45)
    assert np.all(r_online.taus <= 0.995)
