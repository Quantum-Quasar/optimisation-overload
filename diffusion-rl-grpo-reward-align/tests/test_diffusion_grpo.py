"""Unit and gradient-parity tests for diffusion-rl-grpo-reward-align."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from simulator import (
    T_STEPS,
    adjoint_checkpointed_gradient,
    full_bptt_gradient,
    run_benchmark_suite,
)


def test_adjoint_checkpointing_exact_fp64_parity_with_full_bptt() -> None:
    rng = np.random.default_rng(123)
    D = 16
    x0 = rng.standard_normal(D) * 0.2
    theta = rng.standard_normal((T_STEPS, D)) * 0.1
    noises = rng.standard_normal((T_STEPS, D))
    target = np.ones(D)

    r_bptt, g_bptt = full_bptt_gradient(x0, theta, noises, target)
    r_adj, g_adj = adjoint_checkpointed_gradient(x0, theta, noises, target, num_checkpoints=4)
    assert abs(r_bptt - r_adj) < 1e-12
    assert float(np.max(np.abs(g_bptt - g_adj))) < 1e-12


def test_adjoint_parity_holds_across_checkpoint_counts() -> None:
    rng = np.random.default_rng(7)
    x0 = rng.standard_normal(8)
    theta = rng.standard_normal((T_STEPS, 8)) * 0.05
    noises = rng.standard_normal((T_STEPS, 8))
    target = np.zeros(8)
    _, g_ref = full_bptt_gradient(x0, theta, noises, target)
    for k in (2, 4, 5, 8):
        _, g_k = adjoint_checkpointed_gradient(x0, theta, noises, target, num_checkpoints=k)
        assert float(np.max(np.abs(g_ref - g_k))) < 1e-12


def test_both_novel_algorithms_fit_single_h100_and_improve_reward() -> None:
    res = run_benchmark_suite(seed=42)
    for key in ("Adjoint-Checkpointed-Reverse-SDE-GRPO", "Noise-Shared-Importance-Clipped-FlowGRPO"):
        assert res[key].fits_single_h100 is True
        assert res[key].reward_gain > 4.0


def test_full_bptt_ooms_single_h100() -> None:
    res = run_benchmark_suite(seed=42)
    assert res["Full-BPTT-Reverse-SDE-GRPO"].fits_single_h100 is False
    assert res["Full-BPTT-Reverse-SDE-GRPO"].peak_vram_gb > 180.0


def test_truncated_and_unclipped_baselines_falsified() -> None:
    res = run_benchmark_suite(seed=42)
    alg2 = res["Noise-Shared-Importance-Clipped-FlowGRPO"]
    assert res["Naive-Last-Step-Truncated-GRPO"].reward_gain < 0.30 * alg2.reward_gain
    assert res["Unclipped-High-Variance-REINFORCE-Diffusion"].grad_variance > 10.0 * alg2.grad_variance
