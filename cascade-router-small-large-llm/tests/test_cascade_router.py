"""Unit and parity tests for Wave 59 Lab 1: cascade-router-small-large-llm."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    CascadeConfig,
    compute_ece,
    fit_isotonic_calibrator,
    generate_dataset,
    run_benchmark,
    solve_dp_thresholds,
)


def test_isotonic_calibrator_is_monotone_and_reduces_ece() -> None:
    cfg = CascadeConfig(n_train=2000, n_test=2000)
    train = generate_dataset(cfg.n_train, cfg, seed=7)
    test = generate_dataset(cfg.n_test, cfg, seed=1007)
    cal0 = fit_isotonic_calibrator(train, 0, cfg.n_bins)
    assert all(cal0[i] <= cal0[i + 1] + 1e-12 for i in range(len(cal0) - 1))
    ece_raw = compute_ece(test, 0, None, cfg.n_bins)
    ece_cal = compute_ece(test, 0, cal0, cfg.n_bins)
    assert ece_cal < ece_raw * 0.35


def test_tier_share_conservation() -> None:
    res = run_benchmark(seed=42)
    for m in res.values():
        assert abs(sum(m.tier_shares_pct) - 100.0) < 1e-9


def test_dp_and_conformal_meet_cost_and_quality_contract() -> None:
    res = run_benchmark(seed=42)
    dp = res["Calibrated-DP-Cascade-Router"]
    cf = res["Risk-Controlled-Conformal-Cascade"]
    assert dp.cost_reduction_x >= 4.0
    assert dp.quality_loss_pct < 0.50
    assert cf.cost_reduction_x >= 4.0
    assert cf.quality_loss_pct < 0.50


def test_uncalibrated_and_length_baselines_fail_quality_sla() -> None:
    res = run_benchmark(seed=42)
    assert res["Uncalibrated-Raw-Threshold-Cascade"].quality_loss_pct > 3.0
    assert res["Static-2Tier-Length-Heuristic"].quality_loss_pct > 10.0
    assert res["Always-70B-Uniform"].quality_loss_pct > 4.0


def test_dp_thresholds_in_valid_probability_range() -> None:
    cfg = CascadeConfig(n_train=2000)
    train = generate_dataset(cfg.n_train, cfg, seed=11)
    cal0 = fit_isotonic_calibrator(train, 0, cfg.n_bins)
    cal1 = fit_isotonic_calibrator(train, 1, cfg.n_bins)
    tau0, tau1 = solve_dp_thresholds(train, cal0, cal1, cfg)
    assert 0.0 < tau0 <= 1.0
    assert 0.0 < tau1 <= 1.0


def test_determinism_across_repeated_runs() -> None:
    r1 = run_benchmark(seed=99)
    r2 = run_benchmark(seed=99)
    assert r1["Calibrated-DP-Cascade-Router"] == r2["Calibrated-DP-Cascade-Router"]
