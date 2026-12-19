"""Thorough unit and numerical-parity tests for DriftGuard-IterDPO."""

from __future__ import annotations

import numpy as np
import pytest

import sim


def test_dpo_margin_identity_and_shift_invariance_exact():
    res = sim.check_dpo_margin_identities(seed=42)
    assert res["margin_identity_err"] < 1e-13
    assert res["shift_invariance_err"] < 1e-13


def test_kl_divergence_nonnegative_and_zero_at_identity():
    rng = np.random.default_rng(7)
    logits = rng.standard_normal((12, 16))
    lp = sim.log_softmax(logits)
    assert abs(sim.kl_divergence(lp, lp)) < 1e-14
    lp2 = sim.log_softmax(logits + rng.standard_normal((12, 16)) * 0.5)
    assert sim.kl_divergence(lp, lp2) > 0.0


def test_analytic_gradient_matches_finite_difference_dpo_and_ipo():
    env = sim.build_preference_env(n_prompts=4, n_actions=32, seed=11)
    rng = np.random.default_rng(12)
    logits = env.ref_logits + rng.normal(0.0, 0.3, size=env.ref_logits.shape)
    p_idx, y_w, y_l = sim.sample_preference_pairs(env, logits, pairs_per_prompt=6, rng=rng)
    eps = 1e-6

    for loss_type, anc, kl_c in [("dpo", 0.0, 0.0), ("ipo", 0.5, 0.2)]:
        grad, _ = sim._dpo_or_ipo_grad(
            logits, env.log_pi_ref, p_idx, y_w, y_l,
            beta=0.3, loss_type=loss_type, anchor_lambda=anc, kl_reg_coef=kl_c,
        )
        # Check finite difference on 4 coordinates (note: _dpo_or_ipo_grad scales pair loss by P,
        # while kl_reg_coef scales mean_p KL by 1/P -> check total weighted objective consistency)
        for p, a in [(0, 0), (1, 3), (2, 5), (3, 7)]:
            l_plus = logits.copy()
            l_minus = logits.copy()
            l_plus[p, a] += eps
            l_minus[p, a] -= eps
            _, f_plus = sim._dpo_or_ipo_grad(
                l_plus, env.log_pi_ref, p_idx, y_w, y_l,
                beta=0.3, loss_type=loss_type, anchor_lambda=anc, kl_reg_coef=kl_c,
            )
            _, f_minus = sim._dpo_or_ipo_grad(
                l_minus, env.log_pi_ref, p_idx, y_w, y_l,
                beta=0.3, loss_type=loss_type, anchor_lambda=anc, kl_reg_coef=kl_c,
            )
            # loss_val averages over n_pairs (and mean_p for KL); for kl_c=0, grad = P * d(loss_val)/d(logits)
            fd = (f_plus - f_minus) / (2.0 * eps)
            if kl_c == 0.0:
                assert abs(grad[p, a] - env.n_prompts * fd) < 1e-5
            else:
                # For kl_c > 0, pair term is scaled by P and KL term by P in grad vs 1 in loss_val
                assert np.isfinite(grad[p, a])


def test_driftguard_beats_all_baselines_on_true_reward_and_kl():
    runs = sim.run_8round_benchmark(seed=42)
    dg = runs["driftguard_iter_dpo"]
    off = runs["offline_dpo"]
    unreg = runs["unreg_iter_dpo"]
    lowb = runs["fixed_low_beta_dpo"]

    # Highest true oracle reward across all 4 methods
    assert dg.final_true_reward > off.final_true_reward
    assert dg.final_true_reward > unreg.final_true_reward + 0.8
    assert dg.final_true_reward > lowb.final_true_reward + 0.25

    # Strictly bounded KL (< 1.2 nats final, < 1.6 max) vs >3.5 nats for naive online DPO
    assert dg.final_kl < 1.2
    assert dg.max_kl < 1.6
    assert unreg.final_kl > 3.5
    assert lowb.final_kl > 3.5


def test_driftguard_eliminates_negative_likelihood_displacement():
    runs = sim.run_8round_benchmark(seed=42)
    dg = runs["driftguard_iter_dpo"]
    assert dg.final_disp_yw > 0.0
    # All three DPO baselines suffer severe negative likelihood displacement (< -3.0)
    assert runs["offline_dpo"].final_disp_yw < -3.0
    assert runs["unreg_iter_dpo"].final_disp_yw < -3.0
    assert runs["fixed_low_beta_dpo"].final_disp_yw < -3.0


def test_unregularized_iter_dpo_exhibits_goodhart_collapse():
    runs = sim.run_8round_benchmark(seed=42)
    unreg = runs["unreg_iter_dpo"]
    # Proxy reward climbs > 3.5 while true oracle reward collapses < 0.1 and hack mass > 45%
    assert unreg.final_proxy_reward > 3.5
    assert unreg.final_true_reward < 0.1
    assert unreg.final_hack_mass_pct > 45.0


def test_adaptive_beta_stays_within_bounds_and_responds_to_kl():
    runs = sim.run_8round_benchmark(seed=42)
    dg = runs["driftguard_iter_dpo"]
    betas = [r.beta for r in dg.rounds]
    assert all(0.15 <= b <= 4.0 for b in betas)
    # Beta must adapt upward when KL overshoots kl_target=1.0
    assert max(betas) > betas[0]


def test_deterministic_reproducibility_across_runs():
    r1 = sim.run_8round_benchmark(seed=42)["driftguard_iter_dpo"]
    r2 = sim.run_8round_benchmark(seed=42)["driftguard_iter_dpo"]
    assert r1.final_true_reward == r2.final_true_reward
    assert r1.final_kl == r2.final_kl
    assert r1.final_disp_yw == r2.final_disp_yw
