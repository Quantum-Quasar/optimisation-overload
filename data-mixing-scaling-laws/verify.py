"""Deterministic verification suite for data-mixing-scaling-laws.

Verifies:
  - Track 1: Muennighoff effective-token decay, discrete vs. continuous monotonicity,
    asymptotic ceiling U_D*(1+R_D*), exact KKT optimality of parameter-epoch trade-off,
    exact marginal/total quality-vs-quantity crossover theorems, and >4 epoch diminishing returns.
  - Track 2: Multi-domain smooth 10x/100x transfer (RegMix & calibrated DoReMi beating
    Uniform and Proportional), miscalibrated/raw-loss DoReMi collapse onto Noisy-Scrape,
    and emergent Math phase-transition breaking small-proxy RegMix (negative grad cosine sim).
  - Track 3: Exact analytical vs. Monte Carlo parity for Replacement linear mean-drift
    and exponential variance collapse, Accumulation Basel-problem pi^2/6 bound, Anchored
    real-mix steady-state variance, truncated-Gaussian variance contraction, and Verifier
    precision threshold + biased-recall tail extinction vs. formal/anchored rescue.
"""

from __future__ import annotations

import numpy as np
import pytest

from data_constrained import (
    ScalingParams,
    average_token_efficiency,
    effective_tokens,
    effective_tokens_discrete,
    epoch_sweep_report,
    marginal_quality_crossover_epoch,
    marginal_token_efficiency,
    optimal_clean_noisy_split,
    solve_parameter_epoch_tradeoff,
    total_quality_crossover_epoch,
)
from domain_mixing import evaluate_proxy_to_target_transfer
from model_collapse import (
    VerifierRegime,
    collapse_generation_threshold,
    critical_verifier_precision_threshold,
    simulate_gaussian_mean_drift,
    simulate_variance_collapse,
    simulate_verifier_filtered_dynamics,
    truncated_normal_variance_factor,
    verifier_tail_decay_closed_form,
)


# ---------------------------------------------------------------------------
# Track 1: Data-Constrained Scaling Laws (Muennighoff et al.)
# ---------------------------------------------------------------------------

def test_effective_tokens_identities_and_asymptotic_ceiling():
    p = ScalingParams()
    U_D = 1e10
    assert effective_tokens(U_D, 1.0, p.R_D_star) == pytest.approx(U_D, rel=1e-12)
    assert effective_tokens(U_D, 0.5, p.R_D_star) == pytest.approx(0.5 * U_D, rel=1e-12)
    # Asymptotic ceiling as epochs -> inf is U_D * (1 + R_D_star)
    d_inf = effective_tokens(U_D, 1e6, p.R_D_star)
    assert d_inf == pytest.approx(U_D * (1.0 + p.R_D_star), rel=1e-10)
    # Continuous integral upper-bounds discrete right-Riemann sum
    for ep in (2, 4, 8, 16):
        assert effective_tokens(U_D, float(ep), p.R_D_star) > effective_tokens_discrete(U_D, ep, p.R_D_star)


def test_diminishing_returns_past_4_epochs():
    # Standard web corpus (R_D* = 15.096): ep=4 retains >93% avg efficiency, ep=16 drops to ~65.7% & 37% marginal
    assert average_token_efficiency(4.0, 15.096) == pytest.approx(0.9302, abs=1e-3)
    assert marginal_token_efficiency(16.0, 15.096) == pytest.approx(0.3702, abs=1e-3)
    rows = epoch_sweep_report(U_D=1e10, N=1e9, epochs_list=(1, 2, 4, 8, 16))
    # Loss gain per 2x tokens drops by 2.40x from ep 1->2 to ep 8->16
    assert rows[1]["loss_gain_per_2x_tokens"] > 2.35 * rows[-1]["loss_gain_per_2x_tokens"]

    # Narrow/deduplicated corpus (R_D* = 4.0): severe diminishing returns past 4 epochs (>6.5x drop)
    narrow = ScalingParams(R_D_star=4.0)
    rows_narrow = epoch_sweep_report(U_D=1e10, N=1e9, epochs_list=(1, 2, 4, 8, 16), params=narrow)
    assert marginal_token_efficiency(4.0, narrow.R_D_star) < 0.50
    assert marginal_token_efficiency(8.0, narrow.R_D_star) < 0.20
    assert marginal_token_efficiency(16.0, narrow.R_D_star) < 0.03
    assert rows_narrow[1]["loss_gain_per_2x_tokens"] > 6.5 * rows_narrow[-1]["loss_gain_per_2x_tokens"]


def test_parameter_epoch_tradeoff_kkt_optimality():
    p = ScalingParams()
    for C in (1e21, 1e22, 1e23):
        sol = solve_parameter_epoch_tradeoff(C=C, U_D=1e10, params=p)
        assert sol.N_opt * sol.D_opt * 6.0 == pytest.approx(C, rel=1e-9)
        assert sol.kkt_residual < 1e-7
        assert sol.loss_opt <= sol.loss_fixed_chinchilla_N + 1e-12
        assert sol.loss_opt >= sol.loss_chinchilla_fresh - 1e-12


def test_quality_vs_quantity_crossover_exactness():
    R_D_star = 15.096
    for q in (0.90, 0.80, 0.70, 0.50):
        e_marg = marginal_quality_crossover_epoch(q, R_D_star)
        # Verify derivative dD'/dD == q at e_marg
        assert marginal_token_efficiency(e_marg, R_D_star) == pytest.approx(q, rel=1e-12)
        e_tot = total_quality_crossover_epoch(q, R_D_star)
        # Verify total effective tokens equal at e_tot
        d_rep = effective_tokens(1.0, e_tot, R_D_star)
        d_noisy = 1.0 + q * (e_tot - 1.0)
        assert d_rep == pytest.approx(d_noisy, rel=1e-10)
        assert e_tot > e_marg

    # Hybrid optimal split strictly dominates pure repeat and pure noisy when e_marg < D_total / U_clean
    split = optimal_clean_noisy_split(U_clean=1e10, D_total=1e11, q_noisy=0.80, R_D_star=R_D_star)
    assert split["epochs_clean"] == pytest.approx(4.369, abs=1e-2)
    assert split["D_eff_optimal"] > split["D_eff_all_repeat"]
    assert split["D_eff_optimal"] > split["D_eff_all_noisy_extra"]


# ---------------------------------------------------------------------------
# Track 2: Automated Domain Mixing (DoReMi vs. RegMix)
# ---------------------------------------------------------------------------

def test_smooth_proxy_to_target_transfer_10x_and_100x():
    res = evaluate_proxy_to_target_transfer(emergent_math=False, seed=42)
    assert res["proxy_r2"] > 0.93

    for label in ("10x (1B / 20B)", "100x (10B / 200B)"):
        s = res["scales"][label]
        m = s["methods"]
        assert s["grad_cosine_sim"] > 0.97
        # RegMix and Calibrated DoReMi both beat Uniform and Proportional
        assert m["RegMix"]["target_loss"] < m["DoReMi-Calibrated"]["target_loss"]
        assert m["DoReMi-Calibrated"]["target_loss"] < m["Uniform"]["target_loss"]
        assert m["Uniform"]["target_loss"] < m["Proportional"]["target_loss"]
        # Near-oracle regret for RegMix (< 0.005 nats) and >1.5x token speedup
        assert m["RegMix"]["regret_vs_oracle"] < 0.005
        assert m["RegMix"]["token_speedup_vs_prop"] > 1.50
        assert m["DoReMi-Calibrated"]["token_speedup_vs_prop"] > 1.45
        # Both suppress Noisy-Scrape below 2%
        assert m["RegMix"]["noisy_weight"] < 0.01
        assert m["DoReMi-Calibrated"]["noisy_weight"] < 0.02


def test_miscalibrated_doremi_collapses_onto_noisy_domain():
    res = evaluate_proxy_to_target_transfer(emergent_math=False, seed=42)
    m10 = res["scales"]["10x (1B / 20B)"]["methods"]
    m100 = res["scales"]["100x (10B / 200B)"]["methods"]

    for m in (m10, m100):
        # Raw-loss and miscalibrated-ref DoReMi allocate >75% to Noisy-Scrape and lose badly to Proportional
        assert m["DoReMi-RawLoss"]["noisy_weight"] > 0.75
        assert m["DoReMi-MiscalRef"]["noisy_weight"] > 0.75
        assert m["DoReMi-RawLoss"]["token_speedup_vs_prop"] < 0.30
        assert m["DoReMi-MiscalRef"]["token_speedup_vs_prop"] < 0.35
        assert m["DoReMi-RawLoss"]["target_loss"] > m["Proportional"]["target_loss"] + 0.15


def test_emergent_phase_transition_breaks_regmix_proxy_extrapolation():
    res = evaluate_proxy_to_target_transfer(emergent_math=True, seed=42)
    s100 = res["scales"]["100x (10B / 200B)"]
    m100 = s100["methods"]

    # High proxy R^2 gives false confidence, yet gradient cosine similarity flips negative at target scale
    assert res["proxy_r2"] > 0.94
    assert s100["grad_cosine_sim"] < 0.0
    # RegMix starves emergent Math (<2%) while Oracle allocates >35%
    assert m100["RegMix"]["math_weight"] < 0.02
    assert m100["Oracle"]["math_weight"] > 0.35
    # RegMix loses to naive Uniform at 100x scale!
    assert m100["RegMix"]["target_loss"] > m100["Uniform"]["target_loss"]
    assert m100["RegMix"]["regret_vs_oracle"] > 0.08


# ---------------------------------------------------------------------------
# Track 3: Synthetic Data Model Collapse vs. Accumulation vs. Verifier
# ---------------------------------------------------------------------------

def test_mean_drift_replacement_vs_accumulation_basel_bound():
    drift = simulate_gaussian_mean_drift(generations=20, n=100, n_trials=2000, seed=123)
    # Empirical Monte Carlo matches exact analytical formulas within 5%
    assert drift["emp_var_replacement"][-1] == pytest.approx(drift["theo_var_replacement"][-1], rel=0.05)
    assert drift["emp_var_accumulation"][-1] == pytest.approx(drift["theo_var_accumulation"][-1], rel=0.05)
    # Accumulation strictly bounded below Basel asymptote pi^2/(6n) and >10x lower than Replacement
    assert drift["theo_var_accumulation"][-1] < drift["basel_asymptote"]
    assert drift["emp_var_replacement"][-1] > 10.0 * drift["emp_var_accumulation"][-1]


def test_variance_collapse_vs_accumulation_and_anchored_steady_state():
    vcol = simulate_variance_collapse(generations=20, n=100, gamma_sampling=0.90, alpha_real_anchor=0.25, n_trials=1000, seed=456)
    # Exact analytical exponential collapse matches Monte Carlo within 5%
    assert vcol["emp_var_replacement"][-1] == pytest.approx(vcol["theo_var_replacement"][-1], rel=0.05)
    assert vcol["emp_var_replacement"][-1] < 0.13
    # 3-sigma tail mass collapses to virtually zero (< 1e-6) under Replacement
    assert vcol["tail_3s_ratio_replacement"][-1] < 1e-6
    # Accumulation and 25% Anchored Real-Mix retain >70% variance and >15% of 3-sigma tail mass
    assert vcol["emp_var_accumulation"][-1] > 0.70
    assert vcol["emp_var_anchored"][-1] == pytest.approx(vcol["theo_anchored_steady_state"], rel=0.04)
    assert vcol["tail_3s_ratio_accumulation"][-1] > 0.15
    assert vcol["tail_3s_ratio_anchored"][-1] > 0.15

    # Exact collapse threshold calculation
    assert collapse_generation_threshold(vcol["rho"], 0.50) == 7
    assert collapse_generation_threshold(vcol["rho"], 0.10) == 20


def test_continuous_truncated_gaussian_verifier_collapse():
    gamma_2s = truncated_normal_variance_factor(2.0)
    assert gamma_2s == pytest.approx(0.77374, abs=1e-4)
    assert gamma_2s ** 20 < 0.01
    assert collapse_generation_threshold(gamma_2s, 0.10) == 9


def test_verifier_precision_threshold_and_asymmetric_tail_extinction():
    min_lr = critical_verifier_precision_threshold(q0=0.60, noise_drift=0.02)
    assert min_lr == pytest.approx(1.05102, abs=1e-4)

    # 1. Noisy verifier below critical LR degrades quality
    noisy = simulate_verifier_filtered_dynamics(
        VerifierRegime("Noisy", r_head=0.65, r_tail=0.65, fpr=0.65, alpha_real=0.0),
        generations=20, q0=0.60, pi0=0.10,
    )
    assert noisy["valid_quality_q"][-1] < 0.45

    # 2. High-precision (p_ver = 1.0) biased verifier kills rare tails exponentially
    biased = simulate_verifier_filtered_dynamics(
        VerifierRegime("Biased-HighPrec", r_head=0.90, r_tail=0.65, fpr=0.0, alpha_real=0.0),
        generations=20, q0=0.60, pi0=0.10,
    )
    assert biased["valid_quality_q"][-1] == pytest.approx(1.0, abs=1e-12)
    cf_pi20 = verifier_tail_decay_closed_form(0.10, 0.65, 0.90, 20)
    assert biased["tail_share_pi"][-1] == pytest.approx(cf_pi20, rel=1e-10)
    assert biased["tail_share_pi"][-1] < 0.0002  # >500x tail extinction!

    # 3. Unbiased formal verifier (r_tail == r_head) preserves 100% of tail mass AND reaches q=1
    formal = simulate_verifier_filtered_dynamics(
        VerifierRegime("Formal-Unbiased", r_head=0.90, r_tail=0.90, fpr=0.0, alpha_real=0.0),
        generations=20, q0=0.60, pi0=0.10,
    )
    assert formal["valid_quality_q"][-1] == pytest.approx(1.0, abs=1e-12)
    assert formal["tail_share_pi"][-1] == pytest.approx(0.10, abs=1e-12)

    # 4. Biased verifier + 20% real-data anchor rescues tail mass (>250x higher than pure replacement)
    anchored = simulate_verifier_filtered_dynamics(
        VerifierRegime("Biased+Anchor", r_head=0.90, r_tail=0.65, fpr=0.05, alpha_real=0.20),
        generations=20, q0=0.60, pi0=0.10,
    )
    assert anchored["valid_quality_q"][-1] > 0.998
    assert anchored["tail_share_pi"][-1] > 0.045
    assert anchored["tail_share_pi"][-1] > 250.0 * biased["tail_share_pi"][-1]
