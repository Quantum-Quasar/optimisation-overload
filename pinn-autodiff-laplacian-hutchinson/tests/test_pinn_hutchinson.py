"""Unit and numerical-parity tests for `pinn-autodiff-laplacian-hutchinson/`."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    compare_hutchinson_estimators,
    evaluate_pinn_roofline,
    exact_analytical_hessian,
    finite_difference_fp32_error,
    make_pinn,
    pinn_forward,
    run_all_experiments,
    taylor_mode_exact_laplacian,
    taylor_mode_jet2_directional,
)


def test_taylor_jet2_directional_matches_analytical_hessian():
    rng = np.random.default_rng(7)
    net = make_pinn(d=16, hidden=24, seed=7)
    x = rng.standard_normal(16)
    V = rng.standard_normal((10, 16))
    H = exact_analytical_hessian(net, x)
    u0, _, curv = taylor_mode_jet2_directional(net, x, V)
    assert abs(u0[0] - pinn_forward(net, x)) < 1e-13
    expected = np.einsum("mi,ij,mj->m", V, H, V)
    assert np.max(np.abs(curv - expected)) < 1e-13


def test_taylor_mode_exact_laplacian_parity():
    rng = np.random.default_rng(19)
    net = make_pinn(d=24, hidden=32, seed=19)
    x = rng.standard_normal(24)
    lap_ref = float(np.trace(exact_analytical_hessian(net, x)))
    lap_jet = taylor_mode_exact_laplacian(net, x)
    assert abs(lap_ref - lap_jet) < 1e-13


def test_rademacher_and_cv_strictly_beat_gaussian_variance():
    rng = np.random.default_rng(42)
    net = make_pinn(d=32, hidden=32, seed=42)
    x = rng.standard_normal(32)
    h = compare_hutchinson_estimators(net, x, M=8, n_trials=200, seed=42)
    assert h["var_cv_m"] < h["var_rad_m"] < h["var_gauss_m1"]
    assert h["var_reduction_vs_gauss_m1"] > 1000.0


def test_double_sampling_eliminates_squared_residual_bias():
    rng = np.random.default_rng(42)
    net = make_pinn(d=32, hidden=32, seed=42)
    x = rng.standard_normal(32)
    h = compare_hutchinson_estimators(net, x, M=8, n_trials=400, seed=42)
    assert h["gauss_mse_bias"] > 100.0
    assert h["cv_mse_bias"] < 0.1


def test_fp32_finite_difference_cancellation_wall():
    rng = np.random.default_rng(42)
    net = make_pinn(d=32, hidden=32, seed=42)
    x = rng.standard_normal(32)
    err = finite_difference_fp32_error(net, x, h=1e-3)
    assert err > 0.10


def test_roofline_and_full_suite():
    rf = evaluate_pinn_roofline(d=256, B=4096, hidden=256, M=8)
    assert rf["Naive-Dense-Hessian-RevOverRev"].b200_ms / rf["ControlVariate-Rademacher-SDGD"].b200_ms > 18.0
    res = run_all_experiments(seed=42)
    assert res["taylor_err"] < 1e-13
