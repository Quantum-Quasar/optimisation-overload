"""Synthetic Data Model Collapse vs. Accumulation vs. Verifier-Filtered Dynamics.

Simulates and analytically solves iterative self-training across generations g = 1..20:
  (a) Replacement (Pure Synthetic): exponential variance collapse E[sigma_g^2] = rho^g * sigma_0^2
      and super-exponential 3-sigma tail mass extinction.
  (b) Accumulation (Real + Synthetic Mix, Gerstgrasser et al. 2024): exact Basel-problem
      mean-drift bound Var(mu_g) = (sigma_0^2 / n) * sum_{j=1}^g (1/j^2) <= (pi^2 / 6) * (sigma_0^2 / n),
      plus fixed-real-fraction anchor steady-state variance sigma_inf^2 > 0.
  (c) Verifier-Filtered Synthetic (Rejection Sampling with precision p_ver & tail recall r_tail):
      exact Bayes quality amplification threshold (r_ver > fpr <=> p_ver > q_0),
      asymmetric-recall exponential tail extinction even at p_ver = 1.0 (when r_tail < r_head),
      continuous truncated-Gaussian variance contraction gamma(c) = 1 - 2*c*phi(c)/(2*Phi(c)-1),
      and rescue via unbiased formal verification (r_tail == r_head) or real-data accumulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
from scipy.special import erf


def _std_normal_pdf(x: float) -> float:
    return float(np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi))


def _std_normal_cdf(x: float) -> float:
    return float(0.5 * (1.0 + erf(x / np.sqrt(2.0))))


def truncated_normal_variance_factor(c: float) -> float:
    """Exact variance retention factor gamma(c) = Var(Z | |Z| <= c) for Z ~ N(0, 1)."""
    if c <= 0.0:
        raise ValueError("Truncation cutoff c must be > 0.")
    mass = 2.0 * _std_normal_cdf(c) - 1.0
    return float(1.0 - (2.0 * c * _std_normal_pdf(c)) / mass)


def collapse_generation_threshold(rho: float, target_var_fraction: float = 0.10) -> int:
    """Exact first generation g where retained variance rho^g <= target_var_fraction."""
    if not (0.0 < rho < 1.0):
        raise ValueError("Contraction factor rho must be in (0, 1).")
    if not (0.0 < target_var_fraction < 1.0):
        raise ValueError("target_var_fraction must be in (0, 1).")
    return int(np.ceil(np.log(target_var_fraction) / np.log(rho)))


def steady_state_anchored_variance(alpha_real: float, rho: float) -> float:
    """Exact steady-state variance ratio sigma_inf^2 / sigma_0^2 under fixed real mix alpha_real.

    Recurrence: v_{g+1} = alpha_real * 1.0 + (1 - alpha_real) * rho * v_g.
    Fixed point: v_inf = alpha_real / (1 - (1 - alpha_real) * rho).
    """
    return float(alpha_real / (1.0 - (1.0 - alpha_real) * rho))


def basel_mean_variance_bound(g: int, sigma0_sq: float = 1.0, n: int = 100) -> float:
    """Exact analytical Var(mu_g) = (sigma_0^2 / n) * sum_{j=1}^g 1/j^2 under Accumulation."""
    j = np.arange(1, g + 1, dtype=np.float64)
    return float((sigma0_sq / n) * np.sum(1.0 / (j ** 2)))


def replacement_mean_variance(g: int, sigma0_sq: float = 1.0, n: int = 100) -> float:
    """Exact analytical Var(mu_g) = g * (sigma_0^2 / n) under fixed-variance Replacement."""
    return float(g * (sigma0_sq / n))


def simulate_gaussian_mean_drift(
    generations: int = 20,
    n: int = 100,
    n_trials: int = 2000,
    seed: int = 123,
) -> Dict[str, np.ndarray]:
    """Monte Carlo verification of Replacement vs. Accumulation mean-drift (fixed sigma_0 = 1)."""
    rng = np.random.default_rng(seed)
    mu_rep = np.zeros((n_trials, generations), dtype=np.float64)
    mu_acc = np.zeros((n_trials, generations), dtype=np.float64)

    # Generation 1: draw real batch mean mu_0 ~ N(0, 1/n)
    x0_mean = rng.normal(0.0, 1.0 / np.sqrt(n), size=n_trials)
    mu_rep[:, 0] = x0_mean
    mu_acc[:, 0] = x0_mean

    # Running sum of batch means for Accumulation
    acc_sum = x0_mean.copy()
    for g in range(1, generations):
        # Replacement: new batch drawn around previous replacement mean
        xi_rep = rng.normal(0.0, 1.0 / np.sqrt(n), size=n_trials)
        mu_rep[:, g] = mu_rep[:, g - 1] + xi_rep

        # Accumulation: new batch drawn around previous accumulation mean, pooled with all prior
        xi_acc = rng.normal(0.0, 1.0 / np.sqrt(n), size=n_trials)
        batch_mean = mu_acc[:, g - 1] + xi_acc
        acc_sum += batch_mean
        mu_acc[:, g] = acc_sum / (g + 1)

    emp_var_rep = np.var(mu_rep, axis=0, ddof=1)
    emp_var_acc = np.var(mu_acc, axis=0, ddof=1)
    theo_var_rep = np.array([replacement_mean_variance(g, 1.0, n) for g in range(1, generations + 1)])
    theo_var_acc = np.array([basel_mean_variance_bound(g, 1.0, n) for g in range(1, generations + 1)])

    return {
        "generations": np.arange(1, generations + 1),
        "emp_var_replacement": emp_var_rep,
        "theo_var_replacement": theo_var_rep,
        "emp_var_accumulation": emp_var_acc,
        "theo_var_accumulation": theo_var_acc,
        "basel_asymptote": float((np.pi ** 2 / 6.0) / n),
    }


def simulate_variance_collapse(
    generations: int = 20,
    n: int = 100,
    gamma_sampling: float = 0.90,
    alpha_real_anchor: float = 0.25,
    n_trials: int = 1000,
    seed: int = 456,
) -> Dict[str, np.ndarray]:
    """Monte Carlo + analytical variance & 3-sigma tail collapse across g = 1..20.

    Compares:
      1. Replacement (pure synthetic, sampling contraction gamma_sampling, MLE var (n-1)/n)
      2. Accumulation (real D_0 + all prior synthetic D_1..D_{g-1})
      3. Anchored Real-Mix (constant fraction alpha_real_anchor of fresh/real data each gen)
    """
    rng = np.random.default_rng(seed)
    rho = gamma_sampling * (1.0 - 1.0 / n)

    var_rep = np.zeros((n_trials, generations), dtype=np.float64)
    var_acc = np.zeros((n_trials, generations), dtype=np.float64)
    var_anc = np.zeros((n_trials, generations), dtype=np.float64)

    # Initial real dataset D_0: shape (n_trials, n)
    X0 = rng.normal(0.0, 1.0, size=(n_trials, n))
    mu_r = np.mean(X0, axis=1)
    v_r = np.var(X0, axis=1, ddof=0)

    mu_a = mu_r.copy()
    v_a = v_r.copy()
    # Sufficient stats for accumulation: sum_x, sum_x2, count
    acc_sum_x = np.sum(X0, axis=1)
    acc_sum_x2 = np.sum(X0 ** 2, axis=1)
    acc_count = float(n)

    mu_c = mu_r.copy()
    v_c = v_r.copy()
    n_real = max(1, int(round(alpha_real_anchor * n)))
    n_syn = n - n_real

    for g in range(generations):
        var_rep[:, g] = v_r
        var_acc[:, g] = v_a
        var_anc[:, g] = v_c

        if g == generations - 1:
            break

        # 1. Replacement: sample n from N(mu_r, gamma * v_r)
        Xr = rng.normal(mu_r[:, None], np.sqrt(np.maximum(gamma_sampling * v_r[:, None], 1e-12)), size=(n_trials, n))
        mu_r = np.mean(Xr, axis=1)
        v_r = np.var(Xr, axis=1, ddof=0)

        # 2. Accumulation: sample n from N(mu_a, gamma * v_a) and append to pool
        Xa = rng.normal(mu_a[:, None], np.sqrt(np.maximum(gamma_sampling * v_a[:, None], 1e-12)), size=(n_trials, n))
        acc_sum_x += np.sum(Xa, axis=1)
        acc_sum_x2 += np.sum(Xa ** 2, axis=1)
        acc_count += n
        mu_a = acc_sum_x / acc_count
        v_a = np.maximum(0.0, acc_sum_x2 / acc_count - mu_a ** 2)

        # 3. Anchored real-mix: n_real from real D_0 (bootstrapped) + n_syn from N(mu_c, gamma * v_c)
        idx = rng.integers(0, n, size=(n_trials, n_real))
        X_real_part = np.take_along_axis(X0, idx, axis=1)
        X_syn_part = rng.normal(mu_c[:, None], np.sqrt(np.maximum(gamma_sampling * v_c[:, None], 1e-12)), size=(n_trials, n_syn))
        Xc = np.concatenate([X_real_part, X_syn_part], axis=1)
        mu_c = np.mean(Xc, axis=1)
        v_c = np.var(Xc, axis=1, ddof=0)

    gens = np.arange(1, generations + 1)
    # Theoretical Replacement variance at generation g (after g-1 synthetic steps + initial MLE step):
    # E[v_r[0]] = (1 - 1/n), and each step multiplies by gamma * (1 - 1/n)
    theo_var_rep = (1.0 - 1.0 / n) * (rho ** (gens - 1))

    # 3-sigma tail mass relative to N(0, 1)
    base_tail_3s = 2.0 * (1.0 - _std_normal_cdf(3.0))
    tail_rep = np.array([2.0 * (1.0 - _std_normal_cdf(3.0 / np.sqrt(max(v, 1e-12)))) / base_tail_3s for v in np.mean(var_rep, axis=0)])
    tail_acc = np.array([2.0 * (1.0 - _std_normal_cdf(3.0 / np.sqrt(max(v, 1e-12)))) / base_tail_3s for v in np.mean(var_acc, axis=0)])
    tail_anc = np.array([2.0 * (1.0 - _std_normal_cdf(3.0 / np.sqrt(max(v, 1e-12)))) / base_tail_3s for v in np.mean(var_anc, axis=0)])

    return {
        "generations": gens,
        "rho": float(rho),
        "emp_var_replacement": np.mean(var_rep, axis=0),
        "theo_var_replacement": theo_var_rep,
        "emp_var_accumulation": np.mean(var_acc, axis=0),
        "emp_var_anchored": np.mean(var_anc, axis=0),
        "theo_anchored_steady_state": steady_state_anchored_variance(alpha_real_anchor, rho),
        "tail_3s_ratio_replacement": tail_rep,
        "tail_3s_ratio_accumulation": tail_acc,
        "tail_3s_ratio_anchored": tail_anc,
    }


@dataclass(frozen=True)
class VerifierRegime:
    name: str
    r_head: float      # Verifier TPR on common valid head skills
    r_tail: float      # Verifier TPR on rare valid tail skills
    fpr: float         # Verifier false-positive rate on invalid/hallucinated outputs
    alpha_real: float  # Real-data anchor fraction mixed in each generation (0.0 = pure replacement)


def simulate_verifier_filtered_dynamics(
    regime: VerifierRegime,
    generations: int = 20,
    q0: float = 0.60,
    pi0: float = 0.10,
    noise_drift_per_gen: float = 0.02,
) -> Dict[str, np.ndarray]:
    """Exact deterministic Bayes-recursion dynamics for verifier-filtered self-training.

    Tracks three population shares at each generation g = 0..generations:
      - Valid Head: h_g = q_g * (1 - pi_g)
      - Valid Tail: t_g = q_g * pi_g
      - Invalid / Hallucinated: b_g = 1 - q_g

    Before verification, generator drift shifts `noise_drift_per_gen` fraction of valid
    samples into invalid (unless anchored by real data). Then rejection sampling filters
    with (r_head, r_tail, fpr), and mixes with `alpha_real` real data (q_real=1.0, pi_real=pi0).
    """
    q = np.zeros(generations + 1, dtype=np.float64)
    pi = np.zeros(generations + 1, dtype=np.float64)
    p_ver = np.zeros(generations + 1, dtype=np.float64)
    accept_rate = np.zeros(generations + 1, dtype=np.float64)

    q[0] = q0
    pi[0] = pi0
    # Initial verifier precision on raw generator output
    valid_acc0 = q0 * ((1.0 - pi0) * regime.r_head + pi0 * regime.r_tail)
    bad_acc0 = (1.0 - q0) * regime.fpr
    p_ver[0] = valid_acc0 / max(valid_acc0 + bad_acc0, 1e-12)
    accept_rate[0] = valid_acc0 + bad_acc0

    for g in range(generations):
        # Raw synthetic generation (with slight generation error drift)
        q_raw = q[g] * (1.0 - noise_drift_per_gen)
        h_raw = q_raw * (1.0 - pi[g])
        t_raw = q_raw * pi[g]
        b_raw = 1.0 - q_raw

        # Rejection sampling via verifier
        h_acc = h_raw * regime.r_head
        t_acc = t_raw * regime.r_tail
        b_acc = b_raw * regime.fpr
        total_acc = max(h_acc + t_acc + b_acc, 1e-12)

        h_syn = h_acc / total_acc
        t_syn = t_acc / total_acc
        q_syn = h_syn + t_syn

        # Mix with real-data anchor (real data has validity=1.0, tail share=pi0)
        a = regime.alpha_real
        h_next = a * (1.0 - pi0) + (1.0 - a) * h_syn
        t_next = a * pi0 + (1.0 - a) * t_syn
        q_next = h_next + t_next
        pi_next = t_next / max(q_next, 1e-12)

        q[g + 1] = q_next
        pi[g + 1] = pi_next
        p_ver[g + 1] = q_syn
        accept_rate[g + 1] = total_acc

    return {
        "name": regime.name,
        "generations": np.arange(0, generations + 1),
        "valid_quality_q": q,
        "tail_share_pi": pi,
        "verifier_precision": p_ver,
        "accept_rate": accept_rate,
    }


def verifier_tail_decay_closed_form(pi0: float, r_tail: float, r_head: float, g: int) -> float:
    """Exact closed-form tail share pi_g under pure-replacement rejection sampling (alpha_real=0)."""
    ratio = (r_tail / r_head) ** g
    return float((pi0 * ratio) / (pi0 * ratio + (1.0 - pi0)))


def critical_verifier_precision_threshold(q0: float, noise_drift: float = 0.02) -> float:
    """Minimum post-filter precision p_ver required so q_{g+1} > q_g (self-improvement).

    Under pure replacement (alpha_real=0), q_{g+1} = p_ver(q_raw), so self-improvement
    requires p_ver > q_g. Expressed in terms of likelihood ratio LR = r_ver / fpr:
    q_{g+1} > q_g  <=>  r_ver / fpr > (1 - q_raw) / (1 - q_g) * (q_g / q_raw).
    """
    q_raw = q0 * (1.0 - noise_drift)
    min_lr = ((1.0 - q_raw) / (1.0 - q0)) * (q0 / q_raw)
    return float(min_lr)
