"""Pytest suite for pinn-spectral-bias-ntk-reweighting."""

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import sim


def test_exact_manufactured_pde_residual():
    # Verify exact_solution satisfies u_xx + omega^2 u = exact_rhs numerically via 4th-order FD
    omega = 12.0
    h = 1e-4
    x = np.linspace(0.05, 0.95, 50)
    u = sim.exact_solution(x, omega)
    u_xx = (sim.exact_solution(x + h, omega) - 2.0 * u + sim.exact_solution(x - h, omega)) / (h * h)
    lhs = u_xx + (omega * omega) * u
    rhs = sim.exact_rhs(x, omega)
    assert float(np.max(np.abs(lhs - rhs))) < 1e-4


def test_analytical_jacobians_match_finite_differences():
    model = sim.SinusoidalPINN(hidden=16, omega=8.0, seed=5)
    x = np.array([0.2, 0.7], dtype=np.float64)
    u0, r0, J_u, J_r = model.forward_and_jacobians(x)
    theta0 = model.get_params()
    eps = 1e-6
    for idx in (0, 5, 16, 21, 32):
        tp = theta0.copy()
        tm = theta0.copy()
        tp[idx] += eps
        tm[idx] -= eps
        model.set_params(tp)
        up, rp, _, _ = model.forward_and_jacobians(x)
        model.set_params(tm)
        um, rm, _, _ = model.forward_and_jacobians(x)
        assert np.allclose((up - um) / (2 * eps), J_u[:, idx], atol=1e-6)
        assert np.allclose((rp - rm) / (2 * eps), J_r[:, idx], atol=1e-4)
    model.set_params(theta0)


def test_quartic_ntk_trace_disparity_scaling():
    x_bc = np.array([0.0, 1.0])
    x_int = np.linspace(0.02, 0.98, 64)
    ratios = []
    for omega in (6.0, 12.0, 18.0):
        m = sim.SinusoidalPINN(hidden=64, omega=omega, seed=42)
        _, _, Ju, _ = m.forward_and_jacobians(x_bc)
        _, _, _, Jr = m.forward_and_jacobians(x_int)
        stats = sim.compute_ntk_stats(Ju, Jr)
        ratios.append(stats["trace_ratio_r_over_u"])
    assert ratios[0] > 1e4
    assert ratios[1] > 15.0 * ratios[0]  # Quartic ~ 2^4 = 16x scaling
    assert ratios[2] > 1e6


def test_ntk_reweighting_equalizes_weighted_trace():
    res = sim.train_pinn(omega=12.0, method="ntk_trace_adaptive", steps=400)
    assert abs(res["final_weighted_trace_ratio"] - 1.0) < 0.02
    assert res["final_bc_err"] < 0.02


def test_ntk_dominates_fixed_and_gradnorm_all_regimes():
    data = sim.run_all_benchmarks()["rows"]
    for omega in sim.STIFFNESS_REGIMES:
        by_m = {r["method"]: r for r in data if r["omega"] == omega}
        assert by_m["ntk_trace_adaptive"]["final_l2_rel_err"] < by_m["gradnorm_causal"]["final_l2_rel_err"]
        assert by_m["gradnorm_causal"]["final_l2_rel_err"] < by_m["fixed_weight"]["final_l2_rel_err"]
        assert by_m["ntk_trace_adaptive"]["l2_improvement_vs_fixed"] > 2.30


def test_graveyard_failures_reproduced():
    diag = sim.run_graveyard_diagnostics()
    assert diag["oversized_bc_1e6_l2_err"] > 0.90
    assert diag["unscaled_lr_omega18_diverged"] == 1.0


def test_deterministic_reproducibility():
    r1 = sim.train_pinn(omega=6.0, method="ntk_trace_adaptive", steps=100, seed=19)
    r2 = sim.train_pinn(omega=6.0, method="ntk_trace_adaptive", steps=100, seed=19)
    assert r1 == r2
