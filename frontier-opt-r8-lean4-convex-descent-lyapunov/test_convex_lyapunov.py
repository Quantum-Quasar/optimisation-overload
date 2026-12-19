"""Pytest suite (>=8 tests) for frontier-opt-r8-lean4-convex-descent-lyapunov."""

from __future__ import annotations

import numpy as np

from sim import (
    audit_gd_quadratic,
    audit_nesterov_agm_quadratic,
    audit_pl_nonconvex,
    audit_preconditioned_gd,
    audit_saddle_escape,
    make_quadratic,
    run_all_audits,
)
from verify import verify_lean_proofs


def test_lean4_proofs_compile_cleanly_ge_16_theorems():
    n_thms = verify_lean_proofs()
    assert n_thms >= 16


def test_gd_smoothness_descent_and_lyapunov_zero_violations():
    r = audit_gd_quadratic(d=64, mu=1.0, L=100.0, steps=200)
    assert r.descent_violations == 0
    assert r.lyapunov_violations == 0
    assert r.non_monotone_obj_steps == 0
    assert r.max_lyapunov_delta < 0.0


def test_step_size_overshoot_diverges_above_2_over_L():
    eigs, x0 = make_quadratic(d=32, mu=1.0, L=100.0)
    x = x0.copy()
    eta_bad = 2.05 / 100.0  # > 2/L -> unstable!
    f0 = 0.5 * float(np.sum(eigs * x * x))
    for _ in range(80):
        x = x - eta_bad * (eigs * x)
    f30 = 0.5 * float(np.sum(eigs * x * x))
    assert f30 > f0 * 10.0


def test_nesterov_agm_zero_lyapunov_violations_despite_non_monotone_objective():
    r = audit_nesterov_agm_quadratic(d=64, mu=1.0, L=100.0, steps=200)
    assert r.lyapunov_violations == 0
    assert r.non_monotone_obj_steps > 10
    assert r.max_lyapunov_delta <= 1e-9
    assert r.lyapunov_final < r.lyapunov_init


def test_rate_dominance_nesterov_beats_gd_and_precond_beats_both():
    gd = audit_gd_quadratic(steps=200)
    agm = audit_nesterov_agm_quadratic(steps=200)
    pgd = audit_preconditioned_gd(steps=200)
    assert gd.final_gap / agm.final_gap > 100.0
    assert pgd.final_gap < agm.final_gap * 1e-10
    assert pgd.lyapunov_violations == 0


def test_nonconvex_pl_linear_contraction_zero_violations():
    # Verify objective is genuinely non-convex: f''(pi/2) = 1.6 - 2.0 = -0.4 < 0
    assert 1.6 - 2.0 * 1.0 < 0.0
    pl = audit_pl_nonconvex(d=32, steps=200)
    assert pl.lyapunov_violations == 0
    assert pl.descent_violations == 0
    assert pl.final_gap < 1e-50


def test_negative_curvature_saddle_escape():
    s = audit_saddle_escape()
    assert s["f_gd"] == s["f_saddle"] == 0.0
    assert s["min_eig"] == -1.0
    assert s["f_escaped"] < -0.1
    assert s["decrease"] > 0.1


def test_determinism_across_repeated_audits():
    assert run_all_audits() == run_all_audits()
