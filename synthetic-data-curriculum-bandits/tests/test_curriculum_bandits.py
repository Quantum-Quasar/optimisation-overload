"""Unit and numerical-parity tests for synthetic-data-curriculum-bandits."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

_LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from curriculum_env import (
    NonStationaryCurriculumEnv,
    PhaseShiftCurriculumEnv,
    simulate_real_anchor_variance,
)
from bandit_algorithms import (
    LearnProgressEXP3Floor,
    ProgressDUCBAdaptiveFloor,
    RawLossGreedyBandit,
    StaticMixturePolicy,
    apply_adaptive_floor,
    apply_uniform_floor,
    run_trajectory,
)
from benchmark import run_all_benchmarks


def test_reducible_progress_additive_noise_invariance() -> None:
    """Adding arbitrary irreducible entropy E_k must not change observed progress."""
    env1 = NonStationaryCurriculumEnv(p_crit=0.04, obs_noise_std=0.0, seed=7)
    env2 = NonStationaryCurriculumEnv(p_crit=0.04, obs_noise_std=0.0, seed=7)
    env2.E = env2.E + np.array([3.14, 15.0, 0.0, 42.0, 7.5, 999.0])
    env1.reset(seed=7)
    env2.reset(seed=7)

    w = np.array([0.30, 0.25, 0.20, 0.10, 0.10, 0.05])
    for _ in range(10):
        fb1 = env1.step(w)
        fb2 = env2.step(w)
        assert np.max(np.abs(fb1.observed_progress - fb2.observed_progress)) < 1e-13
        assert np.max(np.abs(fb1.reducible_losses - fb2.reducible_losses)) < 1e-14


def test_uniform_and_adaptive_floor_simplex_conservation() -> None:
    """Uniform and adaptive floor projections conserve sum=1 and honor floors."""
    q = np.array([0.6, 0.2, 0.1, 0.05, 0.05, 0.0])
    p_u = apply_uniform_floor(q, p_min=0.05)
    assert abs(float(np.sum(p_u)) - 1.0) < 1e-14
    assert np.all(p_u >= 0.05 - 1e-14)

    floors = np.array([0.045, 0.045, 0.045, 0.045, 0.045, 0.004])
    p_a = apply_adaptive_floor(q, floors)
    assert abs(float(np.sum(p_a)) - 1.0) < 1e-14
    assert np.all(p_a >= floors - 1e-14)
    # Adaptive floor leaves strictly more budget than uniform floor on unlearned arm
    assert p_a[5] < p_u[5]

    with pytest.raises(ValueError):
        apply_uniform_floor(q, p_min=0.20)  # 6 * 0.20 = 1.2 > 1.0


def test_forgetting_threshold_zero_above_and_positive_below() -> None:
    env = NonStationaryCurriculumEnv(p_crit=0.04, obs_noise_std=0.0, seed=42)
    env.reset(seed=42)
    # Train domain 0 first
    for _ in range(5):
        env.step(np.array([0.60, 0.10, 0.10, 0.08, 0.08, 0.04]))

    # Above p_crit -> exact 0 forgetting drift
    fb_safe = env.step(np.array([0.04, 0.20, 0.20, 0.20, 0.20, 0.16]))
    assert float(fb_safe.forgetting_drift[0]) == 0.0

    # At p = 0 -> strictly positive forgetting drift
    fb_drop = env.step(np.array([0.0, 0.20, 0.20, 0.20, 0.20, 0.20]))
    assert float(fb_drop.forgetting_drift[0]) > 0.0


def test_novel_algorithms_dominate_static_baselines() -> None:
    rep = run_all_benchmarks(steps=450, shift_steps=400, shift_at=220, seed=42, obs_noise_std=0.0)
    res = rep["results"]
    ducb = res["Progress-D-UCB-AdaptiveFloor"]
    exp3 = res["LearnProgress-EXP3-Floor"]
    regmix = res["Static-RegMix-Oracle"]
    unif = res["Static-Uniform"]

    assert ducb.final_eval_reducible_loss < exp3.final_eval_reducible_loss
    assert exp3.final_eval_reducible_loss < regmix.final_eval_reducible_loss
    assert regmix.final_eval_reducible_loss < unif.final_eval_reducible_loss
    assert exp3.max_forgetting_nats == 0.0
    assert ducb.noise_compute_fraction < 0.01


def test_dead_end_1_raw_loss_noise_trap() -> None:
    env = NonStationaryCurriculumEnv(p_crit=0.04, seed=42)
    pol = RawLossGreedyBandit(gamma=0.93, eta=1.60, p_min=0.01)
    res = run_trajectory(env, pol, steps=450, seed=42)
    assert res.noise_compute_fraction > 0.85
    assert res.final_eval_reducible_loss > 2.20


def test_dead_end_2_unfloored_catastrophic_forgetting() -> None:
    env = NonStationaryCurriculumEnv(p_crit=0.04, seed=42)
    pol = LearnProgressEXP3Floor(gamma=0.93, eta=1.60, p_min=0.0)
    res = run_trajectory(env, pol, steps=450, seed=42)
    assert res.max_forgetting_nats > 2.0
    assert res.final_eval_reducible_loss > 1.8


def test_dead_end_4_stationary_exp3_phase_shift_inertia() -> None:
    shift = 220
    T = 400
    res_disc = run_trajectory(
        PhaseShiftCurriculumEnv(shift_step=shift),
        LearnProgressEXP3Floor(gamma=0.93, eta=1.60, p_min=0.045),
        steps=T,
        seed=42,
    )
    res_stat = run_trajectory(
        PhaseShiftCurriculumEnv(shift_step=shift),
        LearnProgressEXP3Floor(gamma=1.0, eta=1.60, p_min=0.045),
        steps=T,
        seed=42,
    )
    post_disc = res_disc.weight_history[shift:, 3] + res_disc.weight_history[shift:, 4]
    post_stat = res_stat.weight_history[shift:, 3] + res_stat.weight_history[shift:, 4]
    lag_disc = int(np.where(post_disc >= 0.50)[0][0])
    hits_stat = np.where(post_stat >= 0.50)[0]
    lag_stat = int(hits_stat[0]) if len(hits_stat) > 0 else (T - shift)

    assert lag_disc <= 15
    assert lag_stat >= 150
    assert res_stat.final_reasoning_reducible_loss > 10.0 * res_disc.final_reasoning_reducible_loss


def test_real_anchor_variance_floor() -> None:
    traj_0, floor_0 = simulate_real_anchor_variance(generations=20, rho=0.891, alpha_real=0.0)
    traj_25, floor_25 = simulate_real_anchor_variance(generations=20, rho=0.891, alpha_real=0.25)
    assert floor_0 == 0.0
    assert traj_0[-1] < 0.11
    assert np.all(traj_25 >= floor_25 - 1e-12)
    assert abs(floor_25 - (0.25 / (1.0 - 0.75 * 0.891))) < 1e-12
