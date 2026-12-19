"""Unit and invariant tests for rlvr-reward-hacking-kl-barrier."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    RLVRProblem,
    build_rlvr_env,
    evaluate_all_rlvr_methods,
    kl_divergence,
    run_rlvr_method,
    shannon_entropy,
)


def test_kl_and_entropy_exact_identities() -> None:
    p = np.array([0.25, 0.25, 0.25, 0.25])
    assert abs(kl_divergence(p, p)) < 1e-15
    assert abs(shannon_entropy(p) - np.log(4.0)) < 1e-15


def test_f1_and_f3_falsified_by_reward_hacking() -> None:
    res = evaluate_all_rlvr_methods(RLVRProblem())
    assert res["f1_zero_kl"]["final_hack_mass"] > 0.85
    assert res["f1_zero_kl"]["final_true_reward"] < 0.15
    assert res["f3_naive_mean_ensemble"]["final_hack_mass"] > 0.70


def test_algo1_respects_strict_kl_barrier_and_entropy_floor() -> None:
    cfg = RLVRProblem()
    res = run_rlvr_method(build_rlvr_env(cfg), cfg, "algo1_adaptive_kl_barrier")
    assert res["max_kl_seen"] < cfg.d_max
    assert res["final_entropy"] >= 1.50
    assert res["final_hack_mass"] < 0.05


def test_algo2_eliminates_hacking_and_dominates_f2() -> None:
    cfg = RLVRProblem()
    res = evaluate_all_rlvr_methods(cfg)
    a2 = res["algo2_ensemble_gated_barrier"]
    f2 = res["f2_static_high_kl"]
    assert a2["final_hack_mass"] < 0.005
    assert a2["max_kl_seen"] < cfg.d_max
    assert a2["true_reward_gain"] > 3.0 * f2["true_reward_gain"]


def test_unanimous_verifiers_have_zero_gating_bias() -> None:
    v = np.array([[0.9, 0.9, 0.9, 0.9, 0.9]]).T
    lcb = np.mean(v, axis=0) - 1.5 * np.std(v, axis=0)
    assert abs(float(lcb[0]) - 0.9) < 1e-15
