"""
Pytest suite for frontier-opt-r8-nesterov-agm-momentum-accel (9 tests).
"""

from __future__ import annotations

import os
import subprocess
import numpy as np

import sim


def test_nesterov_sequence_recurrence_and_growth():
    """Exact Nesterov sequence t_{k+1} = (1 + sqrt(1 + 4 t_k^2))/2 satisfies
    t_{k+1}^2 - t_{k+1} == t_k^2, t_k >= (k+1)/2, and 0 <= beta_k < 1."""
    t = 1.0
    for k in range(200):
        assert t >= 0.5 * (k + 1)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        assert np.isclose(t_next * t_next - t_next, t * t, rtol=1e-12, atol=1e-12)
        beta = (t - 1.0) / t_next
        assert 0.0 <= beta < 1.0
        t = t_next


def test_quadratic_convergence_to_1e8():
    """All methods converge to <= 1e-8 gap on kappa = 100 quadratic, with NAG+Restart fastest."""
    f, grad, x0, L, f_star, _, _ = sim.make_diagonal_quadratic(100)
    r_gd = sim.run_gd(f, grad, x0, L, f_star, tol=1e-8)
    r_hb = sim.run_heavy_ball(f, grad, x0, L, f_star, beta=0.9, tol=1e-8)
    r_nag = sim.run_nesterov_agm(f, grad, x0, L, f_star, adaptive_restart=False, tol=1e-8)
    r_nagr = sim.run_nesterov_agm(f, grad, x0, L, f_star, adaptive_restart=True, tol=1e-8)

    assert r_gd.converged and r_hb.converged and r_nag.converged and r_nagr.converged
    assert r_nagr.iters < r_hb.iters < r_nag.iters < r_gd.iters
    assert r_nagr.non_monotone_steps == 0


def test_ill_conditioned_sqrt_kappa_scaling():
    """NAG+Restart achieves >= 60x speedup over GD at kappa = 10^4 and scales as O(sqrt(kappa))."""
    res = sim.run_full_benchmark()
    qs = {r["kappa"]: r for r in res["quad_sweep"]}
    # Ratio of iterations when kappa increases 100x (100 -> 10,000): sqrt(100) = 10x for NAG+Restart vs ~100x for GD
    nagr_ratio = qs[10_000]["nag_restart_iters"] / qs[100]["nag_restart_iters"]
    gd_ratio = qs[10_000]["gd_iters"] / qs[100]["gd_iters"]
    assert 8.0 <= nagr_ratio <= 13.0
    assert gd_ratio >= 90.0
    assert qs[10_000]["speedup_vs_gd"] >= 60.0


def test_adaptive_restart_eliminates_ripples():
    """O'Donoghue-Candes gradient restart eliminates oscillation ripples on kappa = 1000."""
    f, grad, x0, L, f_star, _, _ = sim.make_diagonal_quadratic(1000)
    r_nag = sim.run_nesterov_agm(f, grad, x0, L, f_star, adaptive_restart=False, tol=1e-8, max_iters=10_000)
    r_nagr = sim.run_nesterov_agm(f, grad, x0, L, f_star, adaptive_restart=True, tol=1e-8, max_iters=10_000)
    assert r_nag.non_monotone_steps > 500
    assert r_nagr.non_monotone_steps == 0
    assert r_nagr.restarts >= 3
    assert r_nagr.iters * 5 < r_nag.iters


def test_smooth_convex_o_1_over_k2_rate():
    """Nesterov AGM beats GD empirical log-log rate slope and achieves >100x smaller gap at k=400."""
    sl = sim.measure_smooth_rate_slopes()
    assert sl["nesterov_slope"] < -2.0
    assert sl["nesterov_slope"] < sl["gd_slope"] - 1.5
    assert sl["gap_ratio_at_400"] > 100.0


def test_l2_logistic_regression_acceleration():
    """NAG+Restart accelerates non-quadratic L2-logistic regression >4x over GD with 0 ripples."""
    res = sim.run_full_benchmark()
    lg = res["logistic"]
    assert lg["speedup_vs_gd"] >= 4.0
    assert lg["nag_restart_ripples"] == 0
    assert lg["nag_restart_iters"] < lg["hb_iters"] < lg["gd_iters"]


def test_step_size_instability_diverges():
    """Step size eta > 1/L causes Nesterov AGM blow-up and eta > 2/L causes GD blow-up."""
    f, grad, x0, L, f_star, _, _ = sim.make_diagonal_quadratic(100)
    r_nag_bad = sim.run_nesterov_agm(f, grad, x0, L, f_star, adaptive_restart=False, max_iters=200, eta_scale=1.5)
    r_gd_bad = sim.run_gd(f, grad, x0, L, f_star, max_iters=200, eta_scale=2.05)
    assert not r_nag_bad.converged and r_nag_bad.final_gap > 1e6
    assert not r_gd_bad.converged and r_gd_bad.final_gap > 1e6


def test_deterministic_reproducibility():
    """Repeated benchmark runs produce identical summaries."""
    r1 = sim.run_full_benchmark()
    r2 = sim.run_full_benchmark()
    assert r1 == r2


def test_lean_proofs_compile_cleanly():
    """Lean 4 proofs compile with zero errors using /home/spark/.elan/bin/lean."""
    lab_dir = os.path.dirname(os.path.abspath(__file__))
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", os.path.join(lab_dir, "proofs.lean")],
        cwd=lab_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed: {proc.stdout}\n{proc.stderr}"
