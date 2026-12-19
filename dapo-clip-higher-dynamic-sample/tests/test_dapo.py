"""Unit and parity tests for `dapo-clip-higher-dynamic-sample/`."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    compute_group_advantages,
    evaluate_clip_higher_exploration,
    evaluate_dynamic_sampling,
    evaluate_token_level_and_soft_overlong,
    hard_truncation_penalty,
    is_degenerate_group,
    ppo_clipped_surrogate,
    soft_overlong_reward_penalty,
)


def test_group_advantage_zero_sum_exact():
    for rewards in ([1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.2, 0.5, 0.9]):
        advs = compute_group_advantages(rewards)
        assert abs(sum(advs)) < 1e-14


def test_degenerate_group_detection():
    assert is_degenerate_group([1.0, 1.0, 1.0, 1.0])
    assert is_degenerate_group([0.0, 0.0, 0.0, 0.0])
    assert not is_degenerate_group([1.0, 0.0, 0.0, 0.0])


def test_clip_higher_preserves_explore_token_vs_symmetric():
    # ratio = 1.25 with positive advantage is clipped under eps=0.20, unclipped under eps_high=0.28
    sym_val = ppo_clipped_surrogate(1.25, 1.0, 0.20, 0.20)
    dapo_val = ppo_clipped_surrogate(1.25, 1.0, 0.20, 0.28)
    assert abs(sym_val - 1.20) < 1e-12
    assert abs(dapo_val - 1.25) < 1e-12


def test_soft_overlong_monotonicity_and_bounds():
    l_max, l_cache = 1024, 256
    prev = soft_overlong_reward_penalty(0, l_max, l_cache)
    assert prev == 0.0
    for L in range(1, l_max + 20):
        cur = soft_overlong_reward_penalty(L, l_max, l_cache)
        assert -1.0 <= cur <= 0.0
        assert cur <= prev + 1e-15
        prev = cur
    assert soft_overlong_reward_penalty(l_max, l_max, l_cache) == -1.0
    assert hard_truncation_penalty(l_max - 1, l_max) == 0.0
    assert hard_truncation_penalty(l_max, l_max) == -1.0


def test_dynamic_sampling_eliminates_zero_grad_waste():
    res = evaluate_dynamic_sampling(seed=4702)
    assert res["dapo_active_group_frac"] == 1.0
    assert res["f2_wasted_update_frac"] > 0.40
    assert res["grad_snr_gain_x"] > 3.0


def test_token_level_eliminates_length_asymmetry():
    res = evaluate_token_level_and_soft_overlong(seed=4703)
    assert res["algo2_token_level_weight_skew_x"] == 1.0
    assert res["f3_sample_level_weight_skew_x"] == 8.0
    assert res["algo2_mean_length_weight_asymmetry"] < 1e-12
    assert res["boundary_jump_reduction_x"] == 256.0
