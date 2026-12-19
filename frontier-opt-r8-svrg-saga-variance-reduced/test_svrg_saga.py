"""Pytest suite for `frontier-opt-r8-svrg-saga-variance-reduced` (>= 8 tests)."""

from __future__ import annotations

import pathlib
import re
import subprocess
import numpy as np

from sim import (
    empirical_estimator_variance,
    make_logistic_problem,
    make_ridge_problem,
    run_full_batch_gd,
    run_saga,
    run_sgd,
    run_svrg,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def test_svrg_saga_unbiasedness_exact() -> None:
    """Control-variate estimators must satisfy E[v_t] = grad F(w) to machine precision."""
    rng = np.random.default_rng(101)
    for prob in (make_ridge_problem(n=500, d=24, lam=1e-3, seed=1),
                 make_logistic_problem(n=500, d=24, lam=5e-4, seed=2)):
        w_cur = rng.standard_normal(24) * 0.3
        w_snap = rng.standard_normal(24) * 0.3
        tab = prob.all_sample_grads_fn(w_snap)

        bias_svrg, _ = empirical_estimator_variance(prob, w_cur, w_snap=w_snap)
        bias_saga, _ = empirical_estimator_variance(prob, w_cur, saga_table=tab)
        assert bias_svrg < 1e-14
        assert bias_saga < 1e-14


def test_zero_variance_fixed_point_at_optimum() -> None:
    """At w = w_tilde = w*, SVRG/SAGA variance is identically 0 while SGD retains a noise floor."""
    prob = make_ridge_problem(n=500, d=24, lam=1e-3, seed=7)
    _, var_svrg = empirical_estimator_variance(prob, prob.w_star, w_snap=prob.w_star)
    _, var_saga = empirical_estimator_variance(
        prob, prob.w_star, saga_table=prob.all_sample_grads_fn(prob.w_star)
    )
    _, var_sgd = empirical_estimator_variance(prob, prob.w_star)

    assert var_svrg < 1e-28
    assert var_saga < 1e-28
    assert var_sgd > 0.1


def test_svrg_linear_convergence_ridge_and_logistic() -> None:
    """SVRG reaches < 1e-8 suboptimality on both strongly convex ridge and logistic regression."""
    for prob in (make_ridge_problem(n=1000, d=32, lam=1e-3, seed=42),
                 make_logistic_problem(n=800, d=32, lam=5e-4, seed=123)):
        res = run_svrg(prob, target_eps=1e-8, max_epochs=50, seed=42)
        assert res.reached_target
        assert res.final_subopt <= 1e-8
        assert res.final_grad_var < res.init_grad_var * 1e-5


def test_saga_linear_convergence_ridge_and_logistic() -> None:
    """SAGA reaches < 1e-8 suboptimality on both ridge and logistic regression."""
    for prob in (make_ridge_problem(n=1000, d=32, lam=1e-3, seed=42),
                 make_logistic_problem(n=800, d=32, lam=5e-4, seed=123)):
        res, drift = run_saga(prob, target_eps=1e-8, max_passes=100, seed=42)
        assert res.reached_target
        assert res.final_subopt <= 1e-8
        assert drift < 1e-12


def test_saga_incremental_table_update_exactness() -> None:
    """O(1) incremental SAGA table mean update must match full recomputation to < 1e-13."""
    prob = make_ridge_problem(n=600, d=24, lam=1e-3, seed=9)
    rng = np.random.default_rng(99)
    w = np.zeros(24, dtype=np.float64)
    table = prob.all_sample_grads_fn(w)
    running_mean = np.mean(table, axis=0)
    eta = 1.0 / (3.0 * prob.L_max)

    for _ in range(1500):
        i = int(rng.integers(0, 600))
        g_new = prob.sample_grad_fn(w, i)
        g_old = table[i]
        w = w - eta * (g_new - g_old + running_mean)
        running_mean = running_mean + (g_new - g_old) / 600.0
        table[i] = g_new

    exact_mean = np.mean(table, axis=0)
    assert float(np.max(np.abs(running_mean - exact_mean))) < 1e-13


def test_oracle_cost_speedup_over_full_batch_gd() -> None:
    """Both SVRG and SAGA strictly beat Full-Batch GD in exact gradient evaluations."""
    prob = make_ridge_problem(n=1500, d=48, lam=1e-3, seed=42)
    r_gd = run_full_batch_gd(prob, target_eps=1e-8, max_iters=3000)
    r_svrg = run_svrg(prob, target_eps=1e-8, max_epochs=50, seed=42)
    r_saga, _ = run_saga(prob, target_eps=1e-8, max_passes=100, seed=42)

    assert r_gd.reached_target and r_svrg.reached_target and r_saga.reached_target
    assert r_svrg.grad_evals_to_target < r_gd.grad_evals_to_target / 5.0
    assert r_saga.grad_evals_to_target < r_gd.grad_evals_to_target / 10.0


def test_sgd_noise_floor_and_sublinear_slowdown() -> None:
    """Constant-step SGD hits a noise floor and diminishing-step SGD stalls above 1e-8."""
    prob = make_ridge_problem(n=1000, d=32, lam=1e-3, seed=42)
    r_const = run_sgd(prob, mode="constant", target_eps=1e-8, max_passes=40, seed=42)
    r_dim = run_sgd(prob, mode="diminishing", target_eps=1e-8, max_passes=40, seed=42)

    assert not r_const.reached_target
    assert r_const.final_subopt > 1e-3
    assert r_const.final_grad_var > 0.1
    assert not r_dim.reached_target
    assert r_dim.final_subopt > 1e-4


def test_memory_tradeoff_and_determinism() -> None:
    """SVRG uses O(2d) auxiliary memory vs SAGA's O(nd), and runs are bit-exact deterministic."""
    prob = make_logistic_problem(n=600, d=24, lam=5e-4, seed=123)
    r1 = run_svrg(prob, target_eps=1e-8, max_epochs=50, seed=7)
    r2 = run_svrg(prob, target_eps=1e-8, max_epochs=50, seed=7)
    s1, _ = run_saga(prob, target_eps=1e-8, max_passes=80, seed=7)

    assert r1.grad_evals_to_target == r2.grad_evals_to_target
    assert r1.final_subopt == r2.final_subopt
    assert r1.aux_memory_floats == 2 * 24
    assert s1.aux_memory_floats == 600 * 24
    assert r1.aux_memory_floats < s1.aux_memory_floats


def test_lean_proofs_pure_init_compile() -> None:
    """proofs.lean compiles with Lean 4 Init only (>= 12 theorems, no Mathlib/sorry/axiom)."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text
    assert not re.search(r"\bsorry\b", text)
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE)
    assert len(re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", text, re.MULTILINE)) >= 12

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
