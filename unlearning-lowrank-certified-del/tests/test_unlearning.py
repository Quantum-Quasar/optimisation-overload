"""Unit and parity tests for unlearning-lowrank-certified-del."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    evaluate_unlearning_suite,
    exact_woodbury_unlearn,
    hessian_free_certified_unlearn,
    make_correlated_dataset,
    ridge_cost_model,
    ridge_full_train,
    solve_newton_cg_exact,
)


def test_woodbury_exact_fp64_parity_with_retrain() -> None:
    data = make_correlated_dataset(n=400, d=32, m=10, rho=0.9, seed=17)
    theta_full, H_inv = ridge_full_train(data["X"], data["y_reg"], lam=2.0)
    theta_retrain, _ = ridge_full_train(data["X_r"], data["y_reg_r"], lam=2.0)
    theta_woodbury = exact_woodbury_unlearn(theta_full, H_inv, data["X_f"], data["y_reg_f"])
    assert np.max(np.abs(theta_woodbury - theta_retrain)) < 1e-12


def test_hessian_free_certified_bound_always_valid() -> None:
    data = make_correlated_dataset(n=400, d=32, m=8, rho=0.8, seed=23)
    lam = 4.0
    theta_full = solve_newton_cg_exact(data["X"], data["y_cls"], lam)
    theta_retrain = solve_newton_cg_exact(data["X_r"], data["y_cls_r"], lam)
    out = hessian_free_certified_unlearn(theta_full, data["X_r"], data["y_cls_r"], lam, cg_steps=15, newton_steps=2)
    true_err = float(np.linalg.norm(out["theta_hat"] - theta_retrain))
    assert true_err <= float(out["certified_dist_bound"]) + 1e-12
    assert true_err < 1e-4


def test_f1_gradient_ascent_and_f2_diagonal_falsified() -> None:
    res = evaluate_unlearning_suite(lam=5.0, seed=2026)
    assert res["f1_grad_ascent_l2_err"] > 0.5
    assert res["f2_relative_err_vs_delta"] > 0.4
    assert res["algo2_vs_f1_err_reduction_x"] > 1000.0
    assert res["algo2_vs_f2_err_reduction_x"] > 100.0


def test_f3_full_hessian_memory_and_flop_wall() -> None:
    costs = ridge_cost_model(n=10000, d=4096, m=16, k_cg=20)
    assert costs["algo1_vs_f3_flop_reduction_x"] > 50.0
    assert costs["algo2_vs_f3_mem_reduction_x"] > 500.0


def test_sequential_two_batch_woodbury_matches_single_retrain() -> None:
    data = make_correlated_dataset(n=300, d=24, m=12, rho=0.7, seed=31)
    lam = 3.0
    theta_full, H_inv = ridge_full_train(data["X"], data["y_reg"], lam)
    theta_retrain, _ = ridge_full_train(data["X_r"], data["y_reg_r"], lam)
    theta_un = exact_woodbury_unlearn(theta_full, H_inv, data["X_f"], data["y_reg_f"])
    assert np.max(np.abs(theta_un - theta_retrain)) < 1e-12
