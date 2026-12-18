"""Unit, numerical-parity, invariance, and falsification tests for preference-opt-dpo-ipo-grpo-math."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from algorithms import (
    loss_and_grad_dpo,
    loss_and_grad_drgrpo,
    loss_and_grad_ipo,
    loss_and_grad_kto,
    loss_and_grad_lennorm_robust_ipo_anchor,
    train_adam,
)
from env import EOS_IDX, MAX_GEN_LEN, PolicyParams, PreferenceEnv, expected_truncated_length


def _fd_grad_error(fn, p0: PolicyParams, eps: float = 1e-6) -> float:
    _, gW, gb = fn(p0)
    num_gW = np.zeros_like(gW)
    num_gb = np.zeros_like(gb)
    for i in range(p0.W.shape[0]):
        for j in range(p0.W.shape[1]):
            Wp = p0.W.copy()
            Wp[i, j] += eps
            Wm = p0.W.copy()
            Wm[i, j] -= eps
            num_gW[i, j] = (fn(PolicyParams(Wp, p0.b))[0] - fn(PolicyParams(Wm, p0.b))[0]) / (2.0 * eps)
    for i in range(p0.b.shape[0]):
        bp = p0.b.copy()
        bp[i] += eps
        bm = p0.b.copy()
        bm[i] -= eps
        num_gb[i] = (fn(PolicyParams(p0.W, bp))[0] - fn(PolicyParams(p0.W, bm))[0]) / (2.0 * eps)
    return float(max(np.max(np.abs(gW - num_gW)), np.max(np.abs(gb - num_gb))))


def test_truncated_geometric_length_limits():
    """Expected truncated length matches exact limits at p->0 and p=1."""
    assert abs(float(expected_truncated_length(np.array([0.0]), MAX_GEN_LEN)[0]) - MAX_GEN_LEN) < 1e-12
    assert abs(float(expected_truncated_length(np.array([1.0]), MAX_GEN_LEN)[0]) - 1.0) < 1e-12
    # Exact check against finite geometric sum for p=0.05
    p = 0.05
    exact_sum = sum((1.0 - p) ** k for k in range(MAX_GEN_LEN))
    val = float(expected_truncated_length(np.array([p]), MAX_GEN_LEN)[0])
    assert abs(val - exact_sum) < 1e-12


def test_noise_contraction_exact_fp64():
    """2*p_eta - 1 == (1 - 2*eta)*(2*p - 1) to machine precision."""
    for eta in [0.0, 0.1, 0.25, 0.3, 0.49]:
        for p in [0.5, 0.7, 0.85, 1.0]:
            p_eta = (1.0 - eta) * p + eta * (1.0 - p)
            assert abs((2.0 * p_eta - 1.0) - (1.0 - 2.0 * eta) * (2.0 * p - 1.0)) < 1e-14


def test_length_normalization_scaling_invariance():
    """Scaling token counts by k>0 leaves content-length-normalized margin invariant."""
    env = PreferenceEnv(seed=123)
    data = env.generate_preference_dataset(n=20, noise_eta=0.0, length_bias=0.0, seed=124)
    p = PolicyParams(W=env.ref_params.W + 0.1, b=env.ref_params.b - 0.05)

    loss1, gW1, gb1 = loss_and_grad_lennorm_robust_ipo_anchor(
        env, p, data, beta=0.6, noise_eta_est=0.15, anchor_lambda=3.5, kl_coef=0.08
    )
    # Scale both c_w and c_l by k=3
    from env import PreferenceDataset

    data_scaled = PreferenceDataset(
        prompts=data.prompts,
        c_w=3.0 * data.c_w,
        c_l=3.0 * data.c_l,
        len_w=3.0 * data.len_w,
        len_l=3.0 * data.len_l,
        is_flipped=data.is_flipped,
        true_q_w=data.true_q_w,
        true_q_l=data.true_q_l,
    )
    loss3, gW3, gb3 = loss_and_grad_lennorm_robust_ipo_anchor(
        env, p, data_scaled, beta=0.6, noise_eta_est=0.15, anchor_lambda=3.5, kl_coef=0.08
    )
    assert abs(loss1 - loss3) < 1e-14
    assert float(np.max(np.abs(gW1 - gW3))) < 1e-14
    assert float(np.max(np.abs(gb1 - gb3))) < 1e-14


@pytest.mark.parametrize(
    "algo_name",
    ["DPO", "cDPO", "IPO", "LenNorm-RobustIPO-Anchor", "DrGRPO", "Anchor-DrGRPO"],
)
def test_analytic_gradient_parity(algo_name: str):
    """Analytic FP64 gradients match central finite differences to < 1e-7."""
    env = PreferenceEnv(seed=42)
    pref = env.generate_preference_dataset(n=20, noise_eta=0.15, length_bias=0.15, seed=10)
    grp = env.generate_group_dataset(n=10, group_size=8, noise_eta=0.15, length_bias=0.15, seed=11)
    p0 = PolicyParams(W=env.ref_params.W + 0.07, b=env.ref_params.b - 0.03)

    fns = {
        "DPO": lambda p: loss_and_grad_dpo(env, p, pref, beta=0.1, label_smoothing=0.0),
        "cDPO": lambda p: loss_and_grad_dpo(env, p, pref, beta=0.1, label_smoothing=0.2),
        "IPO": lambda p: loss_and_grad_ipo(env, p, pref, beta=0.1),
        "LenNorm-RobustIPO-Anchor": lambda p: loss_and_grad_lennorm_robust_ipo_anchor(
            env, p, pref, beta=0.6, noise_eta_est=0.15, anchor_lambda=3.5, kl_coef=0.08
        ),
        "DrGRPO": lambda p: loss_and_grad_drgrpo(
            env, p, grp, kl_coef=0.04, clip_eps=0.2, length_norm=False, anchor_lambda=0.0
        ),
        "Anchor-DrGRPO": lambda p: loss_and_grad_drgrpo(
            env, p, grp, kl_coef=0.04, clip_eps=0.2, length_norm=True, anchor_lambda=3.5
        ),
    }
    err = _fd_grad_error(fns[algo_name], p0)
    assert err < 1e-7, f"{algo_name} FD error {err:.3e} >= 1e-7"


def test_kto_finite_loss_and_descent():
    """KTO loss decreases monotonically over optimization steps."""
    env = PreferenceEnv(seed=42)
    pref = env.generate_preference_dataset(n=80, noise_eta=0.0, length_bias=0.0, seed=55)
    _, losses = train_adam(env, lambda p: loss_and_grad_kto(env, p, pref, beta=0.1), steps=60, lr=0.03)
    assert np.all(np.isfinite(losses))
    assert losses[-1] < losses[0]


def test_anchor_prevents_likelihood_displacement():
    """Adding chosen-likelihood anchor sharply reduces chosen-likelihood collapse vs pure DPO."""
    env = PreferenceEnv(seed=42)
    val = env.generate_preference_dataset(n=200, noise_eta=0.0, length_bias=0.0, seed=999)
    tr = env.generate_preference_dataset(n=200, noise_eta=0.25, length_bias=0.0, seed=101)

    p_dpo, _ = train_adam(env, lambda p: loss_and_grad_dpo(env, p, tr, beta=0.1), steps=150, lr=0.03)
    p_ripo, _ = train_adam(
        env,
        lambda p: loss_and_grad_lennorm_robust_ipo_anchor(
            env, p, tr, beta=0.6, noise_eta_est=0.25, anchor_lambda=3.5, kl_coef=0.08
        ),
        steps=150,
        lr=0.03,
    )
    m_dpo = env.evaluate_policy(p_dpo, val)
    m_ripo = env.evaluate_policy(p_ripo, val)

    assert m_dpo["mean_chosen_delta_norm"] < -0.5
    assert m_dpo["chosen_collapse_frac"] > 0.90
    assert abs(m_ripo["mean_chosen_delta_norm"]) < 0.05
    assert m_ripo["kl_per_token"] < 0.2 * m_dpo["kl_per_token"]


def test_length_bias_explosion_vs_lennorm():
    """Sum-log-prob DPO explodes length >2.5x under length-bias while LenNorm stays <1.1x."""
    env = PreferenceEnv(seed=42)
    val = env.generate_preference_dataset(n=200, noise_eta=0.0, length_bias=0.0, seed=999)
    tr = env.generate_preference_dataset(n=240, noise_eta=0.0, length_bias=0.15, seed=102)

    p_dpo, _ = train_adam(env, lambda p: loss_and_grad_dpo(env, p, tr, beta=0.1), steps=200, lr=0.03)
    p_ripo, _ = train_adam(
        env,
        lambda p: loss_and_grad_lennorm_robust_ipo_anchor(
            env, p, tr, beta=0.6, noise_eta_est=0.0, anchor_lambda=3.5, kl_coef=0.08
        ),
        steps=200,
        lr=0.03,
    )
    m_dpo = env.evaluate_policy(p_dpo, val)
    m_ripo = env.evaluate_policy(p_ripo, val)

    assert m_dpo["length_ratio"] > 2.5
    assert m_ripo["length_ratio"] < 1.1
    assert m_ripo["quality_gain"] > m_dpo["quality_gain"]
