"""Unit and parity tests for `recurrent-depth-latent-reasoning/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    build_contractive_operator,
    generate_mixed_difficulty_queries,
    run_explicit_cot_linear_kv,
    run_noncontractive_recurrence,
    run_recurrent_constant_kv,
    solve_exact_fixed_point,
)


def test_contractive_operator_exact_spectral_radius():
    W, _ = build_contractive_operator(d_model=24, target_rho=0.70, seed=1)
    svals = np.linalg.svd(W, compute_uv=False)
    assert abs(float(np.max(svals)) - 0.70) < 1e-12


def test_algo1_converges_to_exact_fixed_point_with_constant_kv():
    W, W_out, inputs = generate_mixed_difficulty_queries(n_queries=40, d_model=24, seed=2)
    res = run_recurrent_constant_kv(W, W_out, inputs, k_max=36, adaptive_halting=False)
    assert res.reasoning_kv_slots == 1
    assert res.mean_fixed_point_err < 1e-5
    assert not res.diverged


def test_algo2_adaptive_halting_certificate_and_savings():
    W, W_out, inputs = generate_mixed_difficulty_queries(n_queries=80, d_model=32, seed=99)
    res = run_recurrent_constant_kv(
        W, W_out, inputs, k_max=32, adaptive_halting=True, eps_fp=1e-3, eps_kl=1e-4, rho_bound=0.65
    )
    assert res.reasoning_kv_slots == 1
    assert res.mean_fixed_point_err <= 1e-3
    assert res.compute_savings_vs_fixed > 0.40


def test_f1_explicit_cot_linear_kv_blowup():
    f1 = run_explicit_cot_linear_kv(k_steps=64, prompt_len=128)
    assert f1["kv_ratio_reasoning_only"] == 64.0
    assert f1["attn_pair_overhead_ratio"] > 2.0


def test_f2_noncontractive_recurrence_explodes():
    f2 = run_noncontractive_recurrence(d_model=24, rho=1.3, k_steps=32, seed=5)
    assert f2.diverged
    assert f2.max_state_norm > 5000.0


def test_exact_fixed_point_equation_residual():
    W, _ = build_contractive_operator(d_model=16, target_rho=0.6, seed=12)
    b = np.ones(16, dtype=np.float64)
    h_star = solve_exact_fixed_point(W, b)
    assert float(np.linalg.norm((W @ h_star + b) - h_star)) < 1e-13
