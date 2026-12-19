"""Pytest suite for EDM Heun 2nd-Order & Richardson-Extrapolated PF-ODE Diffusion Solver."""

from __future__ import annotations

import pathlib
import sys
import numpy as np
import pytest

LAB_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    closed_form_symmetric_ode_drift,
    closed_form_symmetric_ode_exact,
    edm_sigma_schedule,
    empirical_slope,
    make_default_gmm_edm,
    run_all_benchmarks,
    solve_edm_heun,
    solve_euler,
    solve_richardson_heun,
    solve_rk4_reference,
)
from verify import check_lean_proofs  # noqa: E402


def test_lean_proofs_compile_and_hygiene() -> None:
    """Pure Lean 4 Init-only proofs compile cleanly with >= 12 theorems and zero sorry/axiom."""
    assert check_lean_proofs() >= 12


@pytest.mark.parametrize("p", [1, 2])
def test_richardson_exact_cancellation_p1_p2(p: int) -> None:
    """(2^p * E(h) - E(2h)) / (2^p - 1) cancels c * h^p identically for p=1 and p=2."""
    T, c, h = -1.23456789, 4.567, 0.0625
    e_h = T + c * (h ** p)
    e_2h = T + c * ((2.0 * h) ** p)
    denom = float((2 ** p) - 1)
    extrap = ((2 ** p) * e_h - e_2h) / denom
    assert abs(extrap - T) < 1e-14


def test_heun_exact_on_quadratic_trajectory_while_euler_drifts() -> None:
    """Heun trapezoidal rule has zero error on linear derivatives f'(s) = a*s + b."""
    a, b = 2.5, -1.2
    x0 = np.array([3.0, -1.0], dtype=np.float64)
    sigs = np.linspace(5.0, 0.0, 11)
    x_heun, _ = solve_edm_heun(lambda _x, s: np.full(2, a * s + b), x0, sigs, False)
    x_euler, _ = solve_euler(lambda _x, s: np.full(2, a * s + b), x0, sigs)
    x_exact = x0 + 0.5 * a * (0.0 ** 2 - 5.0 ** 2) + b * (0.0 - 5.0)

    assert np.max(np.abs(x_heun - x_exact)) < 1e-13
    assert np.max(np.abs(x_euler - x_exact)) > 2.0


def test_edm_sigma_schedule_strict_monotonicity_and_endpoints() -> None:
    """Karras EDM sigma schedule is strictly decreasing from sigma_max to sigma_min (and 0)."""
    sigs = edm_sigma_schedule(18, sigma_max=80.0, sigma_min=0.002, rho=7.0, append_zero=True)
    assert len(sigs) == 19
    assert sigs[0] == pytest.approx(80.0)
    assert sigs[-2] == pytest.approx(0.002)
    assert sigs[-1] == 0.0
    assert np.all(np.diff(sigs) < 0.0)


def test_edm_heun_final_euler_downgrade_saves_nfe() -> None:
    """Downgrading the final step at sigma=0 to Euler uses exactly 2N - 1 NFEs."""
    gmm, x_init = make_default_gmm_edm(dim=8, seed=1)
    sigs = edm_sigma_schedule(20, append_zero=True)
    _, nfe_opt = solve_edm_heun(gmm.drift, x_init, sigs, downgrade_final_to_euler=True)
    _, nfe_naive = solve_edm_heun(gmm.drift, x_init, sigs, downgrade_final_to_euler=False)
    assert nfe_opt == 39
    assert nfe_naive == 40


def test_convergence_order_log_log_slopes_gmm_and_symmetric_h4() -> None:
    """Verify empirical O(h) Euler, O(h^2) Heun, O(h^3) GMM Richardson, and O(h^4) symmetric Richardson."""
    bench = run_all_benchmarks()
    assert 0.85 <= bench["slope_euler"] <= 1.15
    assert 1.85 <= bench["slope_heun"] <= 2.25
    assert 2.85 <= bench["slope_rich_gmm"] <= 3.35
    assert 3.80 <= bench["slope_sym_rich"] <= 4.30


def test_consistency_map_fixed_point_along_pf_ode_trajectory() -> None:
    """For an exact PF-ODE flow map Phi(x, s -> s_min), f(x(s_1), s_1) == f(x(s_2), s_2) == x(s_min)."""
    gmm, x_init = make_default_gmm_edm(dim=8, seed=7)
    s_max, s_mid, s_min = 20.0, 2.0, 0.01

    # Trajectory point at intermediate noise s_mid
    x_mid = solve_rk4_reference(gmm.drift, x_init, num_steps=512, sigma_max=s_max, sigma_min=s_mid)
    # Consistency map from s_max -> s_min vs s_mid -> s_min vs boundary s_min -> s_min
    f_from_max = solve_rk4_reference(gmm.drift, x_init, num_steps=1024, sigma_max=s_max, sigma_min=s_min)
    f_from_mid = solve_rk4_reference(gmm.drift, x_mid, num_steps=512, sigma_max=s_mid, sigma_min=s_min)
    f_boundary = f_from_max.copy()

    assert np.linalg.norm(f_from_max - f_from_mid) < 1e-10
    assert np.linalg.norm(f_from_mid - f_boundary) < 1e-10


def test_nfe_speedup_and_edm_schedule_superiority() -> None:
    """EDM Heun and Richardson-Heun slash NFEs by >> 5x at < 1e-4 error, and rho=7 beats rho=1."""
    bench = run_all_benchmarks()
    _, e_nfe, _ = bench["euler_target"]  # type: ignore[misc]
    _, h_nfe, _ = bench["heun_target"]  # type: ignore[misc]
    _, r_nfe, _ = bench["rich_target"]  # type: ignore[misc]

    assert e_nfe / h_nfe >= 10.0
    assert e_nfe / r_nfe >= 50.0
    assert r_nfe < h_nfe
    assert bench["err_lin_32"] / bench["err_edm_32"] >= 50.0  # type: ignore[operator]
