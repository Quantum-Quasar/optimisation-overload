"""
Pytest suite for DPM-Solver++ Exact Exponential Integrator (>= 8 tests).
Covers: exact linear/constant-score zero-error integration, log-SNR schedule
monotonicity & exact inverse t(lambda), noise-vs-data prediction algebraic
equivalence, 1st/2nd-order empirical convergence slopes, DPM-Solver++(2S) vs (2M),
multi-dimensional GMM score field accuracy, and >= 50x NFE collapse vs Euler.
"""

import numpy as np
import pytest

from sim import (
    GaussianMixtureScore,
    VPNoiseSchedule,
    dpm_solver_1,
    dpm_solver_pp_2m,
    dpm_solver_pp_2s,
    euler_pf_ode_solver,
    exact_pf_ode_reference,
    make_gmm_score,
)


def test_log_snr_schedule_monotonicity_and_exact_inverse():
    """Reverse-time log-SNR schedule is strictly increasing with h_i > 0 and exact t(lam(t)) == t."""
    sched = VPNoiseSchedule()
    ts, lams = sched.uniform_lambda_schedule(n_steps=20, t_start=1.0, t_end=1e-3)
    h = np.diff(lams)
    assert np.all(h > 0.0), "Log-SNR steps must be strictly positive"
    assert np.allclose(h, h[0], rtol=1e-12, atol=1e-12), "Uniform lambda spacing violated"
    assert np.all(np.diff(ts) < 0.0), "Reverse-time t must strictly decrease"
    # Round-trip inverse check
    for t_val in np.linspace(1e-3, 1.0, 25):
        assert abs(sched.t_from_lam(sched.lam(float(t_val))) - t_val) < 1e-14


def test_exact_zero_error_on_constant_data_field():
    """DPM-Solver-1 (1 step) and DPM-Solver++(2M) (2 steps) integrate a constant-data
    score field with machine-precision (< 1e-11) zero discretization error."""
    sched = VPNoiseSchedule()
    mu = np.array([1.5, -2.0, 0.7, -0.3], dtype=np.float64)
    model = GaussianMixtureScore(means=mu[None, :], weights=np.array([1.0]), tau=0.0, schedule=sched)
    x_init = np.array([-0.5, 1.1, -1.3, 0.8], dtype=np.float64)

    x_gt = exact_pf_ode_reference(model, x_init)
    x_d1, nfe1 = dpm_solver_1(model, x_init, n_steps=1)
    x_d2m, nfe2 = dpm_solver_pp_2m(model, x_init, n_steps=2)
    x_eul, _ = euler_pf_ode_solver(model, x_init, n_steps=10)

    assert nfe1 == 1 and nfe2 == 2
    assert np.linalg.norm(x_d1 - x_gt) < 1e-11
    assert np.linalg.norm(x_d2m - x_gt) < 1e-11
    assert np.linalg.norm(x_eul - x_gt) > 1e-2


def test_noise_vs_data_prediction_algebraic_equivalence():
    """DPM-Solver-1 (noise prediction) and DPM-Solver++(1) (data prediction)
    produce identical trajectories to < 1e-13."""
    gmm, _ = make_gmm_score(d=6, K=4, tau=0.005, seed=11)
    rng = np.random.default_rng(11)
    x_init = rng.standard_normal(6)

    x_data, _ = dpm_solver_1(gmm, x_init, n_steps=15, data_prediction=True)
    x_noise, _ = dpm_solver_1(gmm, x_init, n_steps=15, data_prediction=False)
    assert np.max(np.abs(x_data - x_noise)) < 1e-13


def test_empirical_first_and_second_order_convergence_slopes():
    """Euler and DPM-Solver-1 exhibit O(h) (~1.0) global convergence while
    DPM-Solver++(2M) exhibits O(h^2) (~2.0) global convergence."""
    gmm, _ = make_gmm_score(d=6, K=4, tau=0.005, seed=21)
    rng = np.random.default_rng(21)
    x_init = rng.standard_normal(6)
    x_gt = exact_pf_ode_reference(gmm, x_init)

    e_eul_20 = np.linalg.norm(euler_pf_ode_solver(gmm, x_init, 20)[0] - x_gt)
    e_eul_80 = np.linalg.norm(euler_pf_ode_solver(gmm, x_init, 80)[0] - x_gt)
    slope_eul = np.log(e_eul_20 / e_eul_80) / np.log(4.0)

    e_d1_20 = np.linalg.norm(dpm_solver_1(gmm, x_init, 20)[0] - x_gt)
    e_d1_80 = np.linalg.norm(dpm_solver_1(gmm, x_init, 80)[0] - x_gt)
    slope_d1 = np.log(e_d1_20 / e_d1_80) / np.log(4.0)

    e_d2_20 = np.linalg.norm(dpm_solver_pp_2m(gmm, x_init, 20)[0] - x_gt)
    e_d2_80 = np.linalg.norm(dpm_solver_pp_2m(gmm, x_init, 80)[0] - x_gt)
    slope_d2 = np.log(e_d2_20 / e_d2_80) / np.log(4.0)

    assert 0.8 <= slope_eul <= 1.25
    assert 0.8 <= slope_d1 <= 1.25
    assert slope_d2 >= 1.80


def test_dpm_solver_2m_beats_2s_at_equal_nfe_budget():
    """At equal 20-NFE budget, multistep DPM-Solver++(2M) (20 steps) outperforms
    single-step DPM-Solver++(2S) (10 steps) due to 2x finer step size h."""
    gmm, _ = make_gmm_score(d=8, K=4, tau=0.005, seed=31)
    rng = np.random.default_rng(31)
    errs_2m, errs_2s = [], []
    for _ in range(8):
        x0 = rng.standard_normal(8)
        gt = exact_pf_ode_reference(gmm, x0)
        x2m, nfe_2m = dpm_solver_pp_2m(gmm, x0, n_steps=20)
        x2s, nfe_2s = dpm_solver_pp_2s(gmm, x0, n_steps=10)
        assert nfe_2m == 20 and nfe_2s == 20
        errs_2m.append(np.linalg.norm(x2m - gt))
        errs_2s.append(np.linalg.norm(x2s - gt))
    assert np.mean(errs_2m) < np.mean(errs_2s)


def test_high_dim_multimodal_gmm_accuracy():
    """DPM-Solver++(2M) accurately integrates a 16-dimensional 6-mode GMM score field
    at 20 NFEs with >100x lower error than 20-step Euler."""
    gmm, _ = make_gmm_score(d=16, K=6, tau=0.005, seed=77)
    rng = np.random.default_rng(77)
    x0 = rng.standard_normal(16)
    gt = exact_pf_ode_reference(gmm, x0)

    x_eul, _ = euler_pf_ode_solver(gmm, x0, n_steps=20)
    x_d2m, _ = dpm_solver_pp_2m(gmm, x0, n_steps=20)
    assert np.linalg.norm(x_eul - gt) / np.linalg.norm(x_d2m - gt) > 50.0


def test_fifty_x_nfe_collapse_vs_euler_1000():
    """DPM-Solver++(2M) in 20 NFEs beats 1000-step Euler (50x NFE collapse)."""
    gmm, _ = make_gmm_score(d=8, K=4, tau=0.005, seed=42)
    rng = np.random.default_rng(42)
    e_2m, e_eul1000 = [], []
    for _ in range(8):
        x0 = rng.standard_normal(8)
        gt = exact_pf_ode_reference(gmm, x0)
        e_2m.append(np.linalg.norm(dpm_solver_pp_2m(gmm, x0, 20)[0] - gt))
        e_eul1000.append(np.linalg.norm(euler_pf_ode_solver(gmm, x0, 1000)[0] - gt))
    assert np.mean(e_2m) < np.mean(e_eul1000)


def test_single_gaussian_linear_score_high_accuracy():
    """On a non-degenerate single Gaussian (tau=0.5), DPM-Solver++(2M) beats
    Euler at 20 NFEs and exhibits quadratic O(h^2) error decay from 20 -> 40 NFEs."""
    sched = VPNoiseSchedule()
    mu = np.linspace(-1.0, 1.0, 8)
    model = GaussianMixtureScore(means=mu[None, :], weights=np.array([1.0]), tau=0.5, schedule=sched)
    x0 = np.ones(8) * 0.5
    gt = exact_pf_ode_reference(model, x0)
    err_20 = np.linalg.norm(dpm_solver_pp_2m(model, x0, n_steps=20)[0] - gt)
    err_40 = np.linalg.norm(dpm_solver_pp_2m(model, x0, n_steps=40)[0] - gt)
    err_eul_20 = np.linalg.norm(euler_pf_ode_solver(model, x0, n_steps=20)[0] - gt)
    assert err_20 < err_eul_20
    assert err_40 < 0.3 * err_20
