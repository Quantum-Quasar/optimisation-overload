"""Unit and parity tests for `grpo-group-size-variance-opt/`."""

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    GRPOBudgetConfig,
    analytical_grpo_mse,
    compute_advantages_loo_explicit,
    compute_advantages_loo_unbiased,
    non_degenerate_prob,
    optimize_group_size_flop_budget,
    simulate_length_and_difficulty_bias,
    simulate_two_stage_adaptive_allocator,
)


def test_loo_exact_fp64_parity():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(32, 12))
    fast = compute_advantages_loo_unbiased(r, global_scale=0.5)
    explicit = compute_advantages_loo_explicit(r, global_scale=0.5)
    assert np.max(np.abs(fast - explicit)) < 1e-13


def test_loo_zero_sum_invariant():
    rng = np.random.default_rng(1)
    r = rng.binomial(1, 0.3, size=(50, 8)).astype(np.float64)
    adv = compute_advantages_loo_unbiased(r, global_scale=0.5)
    assert np.max(np.abs(np.sum(adv, axis=-1))) < 1e-13


def test_g2_degeneracy_universal_bound():
    ps = np.linspace(0.0, 1.0, 1001)
    active = non_degenerate_prob(ps, g=2)
    assert np.max(active) <= 0.5 + 1e-12


def test_optimal_g_dominates_extremes():
    cfg = GRPOBudgetConfig()
    p_grid = np.concatenate([np.full(300, 0.9), np.full(400, 0.5), np.full(300, 0.1)])
    opt = optimize_group_size_flop_budget(p_grid, cfg)
    g2 = analytical_grpo_mse(2, p_grid, cfg)
    g64 = analytical_grpo_mse(64, p_grid, cfg)
    assert opt["best_metrics"]["total_mse"] < g2["total_mse"]
    assert opt["best_metrics"]["total_mse"] < g64["total_mse"]


def test_adaptive_allocator_budget_conservation():
    p_grid = np.concatenate([np.full(300, 0.9), np.full(400, 0.5), np.full(300, 0.1)])
    out = simulate_two_stage_adaptive_allocator(p_grid, b_tot=256, g_probe=4, g_expand=12, seed=42)
    assert out["budget_used"] <= 256.0
    assert out["adaptive_informative_prompts"] > out["static_g16_informative_prompts"]


def test_length_and_difficulty_bias_elimination():
    out = simulate_length_and_difficulty_bias(n_trials=1000, g=8, l_max=512, seed=123)
    assert out["std_grpo_length_bias_ratio"] == pytest.approx(8.0)
    assert out["loo_unbiased_length_bias_ratio"] == pytest.approx(1.0)
    assert out["loo_unbiased_spurious_len_drift"] < 1e-12
    assert out["std_grpo_spurious_len_drift"] > 0.05


def test_invalid_group_size_raises():
    cfg = GRPOBudgetConfig(b_tot=64)
    with pytest.raises(ValueError):
        analytical_grpo_mse(1, np.array([0.5]), cfg)
    with pytest.raises(ValueError):
        compute_advantages_loo_unbiased(np.ones((4, 1)))
