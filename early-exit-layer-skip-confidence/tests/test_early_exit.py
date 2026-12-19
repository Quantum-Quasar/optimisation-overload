"""Unit and parity tests for `early-exit-layer-skip-confidence/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    calibrate_conformal_thresholds,
    generate_multilayer_tokens,
    run_early_exit_policy,
    simulate_kv_state_filling,
)


def test_conformal_calibration_controls_risk_and_saves_layers():
    cal = generate_multilayer_tokens(500, n_layers=32, seed=10)
    test = generate_multilayer_tokens(500, n_layers=32, seed=20)
    thresh = calibrate_conformal_thresholds(cal["logits"], cal["full_preds"], alpha=0.05)
    m, _ = run_early_exit_policy("Algo1", test["logits"], test["full_preds"], test["is_hard"], thresh)
    assert m.overall_error_rate <= 0.065
    assert m.compute_speedup >= 1.5


def test_state_filling_eliminates_kv_holes_vs_zero_fill():
    exits = np.array([8 if i % 4 != 0 else 32 for i in range(96)], dtype=np.int64)
    holes_sf, err_sf = simulate_kv_state_filling(exits, n_layers=32, mode="state_filled", seed=7)
    holes_zf, err_zf = simulate_kv_state_filling(exits, n_layers=32, mode="zero_fill", seed=7)
    assert holes_sf == 0
    assert holes_zf > 1000
    assert err_sf < 0.05
    assert err_zf > err_sf * 3.0


def test_f1_uncalibrated_threshold_violates_alpha():
    test = generate_multilayer_tokens(300, n_layers=32, overconf_temp=0.45, seed=9)
    thresh = np.full(32, 0.80, dtype=np.float64)
    thresh[-1] = 0.0
    m, _ = run_early_exit_policy("F1", test["logits"], test["full_preds"], test["is_hard"], thresh)
    assert m.overall_error_rate > 0.15


def test_f3_static_pruning_collapses_on_hard_tokens():
    test = generate_multilayer_tokens(300, n_layers=32, seed=11)
    thresh = np.zeros(32, dtype=np.float64)
    m, _ = run_early_exit_policy("F3", test["logits"], test["full_preds"], test["is_hard"], thresh, static_cap=16)
    assert m.hard_token_error_rate > 0.50
    assert m.mean_depth == 16.0


def test_full_depth_exits_have_zero_kv_error():
    exits = np.full(64, 32, dtype=np.int64)
    holes, err = simulate_kv_state_filling(exits, n_layers=32, mode="state_filled", seed=3)
    assert holes == 0
    assert err == 0.0


def test_conformal_monotonicity_with_stricter_alpha():
    cal = generate_multilayer_tokens(300, n_layers=32, seed=4)
    t_loose = calibrate_conformal_thresholds(cal["logits"], cal["full_preds"], alpha=0.15)
    t_strict = calibrate_conformal_thresholds(cal["logits"], cal["full_preds"], alpha=0.02)
    assert t_strict[0] >= t_loose[0]
