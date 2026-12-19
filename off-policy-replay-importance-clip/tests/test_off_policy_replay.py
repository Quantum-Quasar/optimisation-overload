"""Unit and parity tests for `off-policy-replay-importance-clip/`."""

import math
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    clipped_is_exact_moments,
    clipped_is_mse,
    clipped_is_quadrature_moments,
    kish_ess,
    optimize_clip_threshold,
    simulate_async_replay_buffer,
)


def test_exact_vs_quadrature_fp64_parity():
    for sigma in (0.5, 1.0, 1.5):
        for c in (1.2, 3.0, 10.0):
            ex = clipped_is_exact_moments(c, sigma)
            qd = clipped_is_quadrature_moments(c, sigma, n_nodes=80)
            assert abs(ex["mean"] - qd["mean"]) < 1e-11
            assert abs(ex["variance"] - qd["variance"]) < 1e-10


def test_second_moment_ceiling():
    for sigma in (0.8, 1.5, 2.5):
        for c in (1.0, 2.0, 5.0):
            m = clipped_is_exact_moments(c, sigma)
            assert m["second_moment"] <= c * c + 1e-12


def test_bias_monotone_decreasing_in_clip():
    sigma = 1.5
    b1 = clipped_is_exact_moments(1.2, sigma)["bias"]
    b2 = clipped_is_exact_moments(3.0, sigma)["bias"]
    b3 = clipped_is_exact_moments(10.0, sigma)["bias"]
    assert b1 > b2 > b3 > 0.0


def test_optimizer_beats_unclipped_and_ppo_clip():
    sigma, n = 2.0, 1024
    c_opt, mse_opt = optimize_clip_threshold(sigma, n)
    mse_unclip = (math.exp(sigma * sigma) - 1.0) / n
    mse_ppo = clipped_is_mse(1.2, sigma, n)
    assert c_opt > 1.2
    assert mse_opt < mse_unclip
    assert mse_opt < mse_ppo


def test_kish_ess_bounds():
    w_uniform = np.ones(100)
    assert kish_ess(w_uniform) == pytest.approx(100.0)
    w_skewed = np.array([10.0, 1.0])
    assert kish_ess(w_skewed) < 2.0


def test_async_replay_staleness_per_beats_baselines():
    rep = simulate_async_replay_buffer(buffer_size=4096, batch_size=256, n_trials=60, seed=7)
    assert rep["algo2_mse"] < rep["unif_unclipped_mse"]
    assert rep["algo2_mse"] < rep["f3_uncorrected_per_mse"]
    assert rep["algo2_ess_frac"] > rep["unif_unclipped_ess_frac"]


def test_invalid_clip_raises():
    with pytest.raises(ValueError):
        clipped_is_exact_moments(0.0, 1.0)
