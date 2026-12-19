"""Pytest unit & numerical parity tests for `grpo-advantage-clip-length-bias/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    analytical_diagnostics,
    policy_entropy,
    run_rl_training,
    softmax,
)


def test_zero_sum_group_advantage_conservation_random_groups() -> None:
    rng = np.random.default_rng(7)
    for g in (4, 8, 16, 32):
        r = rng.integers(0, 2, size=g).astype(np.float64)
        adv = r - np.mean(r)
        assert abs(float(np.sum(adv))) < 1e-14


def test_zero_variance_group_vanishing_advantage() -> None:
    for c in (0.0, 1.0):
        r = np.full(16, c, dtype=np.float64)
        adv = r - np.mean(r)
        np.testing.assert_allclose(adv, 0.0, atol=1e-15)


def test_analytical_length_and_std_bias_ratios() -> None:
    d = analytical_diagnostics(group_size=16)
    assert d["zero_sum_conservation_err"] < 1e-14
    assert d["grpo_wrong_short_vs_long_grad_ratio"] == pytest.approx(10.0)
    assert d["debias_wrong_short_vs_long_grad_ratio"] == pytest.approx(1.0)
    assert d["grpo_std_difficulty_amp_g16"] == pytest.approx(0.5 / np.sqrt((1 / 16) * (15 / 16)), rel=1e-3)
    assert d["debias_std_difficulty_amp_g16"] == pytest.approx(1.0)


def test_debias_grpo_eliminates_wrong_response_length_inflation() -> None:
    deb = run_rl_training(method="debias_grpo_norm", steps=180, seed=2026)
    std = run_rl_training(method="standard_grpo", steps=180, seed=2026)
    seq = run_rl_training(method="naive_seq_mean_grpo", steps=180, seed=2026)

    # Standard GRPO and Naive Seq-Mean inflate wrong responses above 250 tokens (>80% long-wrong on Hard)
    assert std["mean_wrong_len"] > 250.0
    assert seq["mean_wrong_len"] > 250.0
    assert std["hard_long_wrong_share_pct"] > 80.0
    # DebiasGRPO-Norm keeps wrong responses < 90 tokens (<20% long-wrong on Hard)
    assert deb["mean_wrong_len"] < 90.0
    assert deb["hard_long_wrong_share_pct"] < 20.0


def test_debias_grpo_dominates_pass1_accuracy() -> None:
    deb = run_rl_training(method="debias_grpo_norm", steps=180, seed=2026)
    std = run_rl_training(method="standard_grpo", steps=180, seed=2026)
    seq = run_rl_training(method="naive_seq_mean_grpo", steps=180, seed=2026)
    unc = run_rl_training(method="unclipped_reinforce", steps=180, seed=2026)

    assert deb["overall_pass1_pct"] > 87.0
    assert deb["overall_pass1_pct"] > std["overall_pass1_pct"] + 5.0
    assert deb["overall_pass1_pct"] > seq["overall_pass1_pct"] + 5.0
    assert deb["overall_pass1_pct"] > unc["overall_pass1_pct"] + 4.0


def test_asymmetric_clip_higher_preserves_entropy_vs_standard_grpo() -> None:
    deb = run_rl_training(method="debias_grpo_norm", steps=180, seed=2026)
    std = run_rl_training(method="standard_grpo", steps=180, seed=2026)
    assert deb["final_entropy"] > std["final_entropy"]


def test_unclipped_reinforce_offpolicy_ratio_exceeds_clipped_methods() -> None:
    deb = run_rl_training(method="debias_grpo_norm", steps=180, seed=2026)
    unc = run_rl_training(method="unclipped_reinforce", steps=180, seed=2026)
    assert unc["max_rho_seen"] > deb["max_rho_seen"]
    assert unc["overall_pass1_pct"] < deb["overall_pass1_pct"]


def test_softmax_and_entropy_sanity() -> None:
    p_unif = softmax(np.zeros((3, 4)))
    np.testing.assert_allclose(p_unif, 0.25, atol=1e-12)
    assert policy_entropy(p_unif) == pytest.approx(np.log(4.0), rel=1e-6)
