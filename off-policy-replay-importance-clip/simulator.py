"""Simulator for Prioritized Off-Policy Experience Replay with Exact Clipped IS Bias-Variance Bounds.

Compares:
- Novel Algorithm 1 (`ExactClip-BV-Optimizer`): Exact closed-form log-normal clipped IS
  bias-variance optimizer selecting c*(sigma, N) = argmin_c [Bias(c)^2 + Var(min(rho, c))/N].
- Novel Algorithm 2 (`Staleness-Aware-PER-Clip`): Inverse-variance staleness-tiered
  prioritized experience replay with within-tier PER debiasing and per-tier optimal
  clipping c*(sigma_i), maximizing Kish ESS and minimizing gradient MSE.
- Falsified Baseline F1: Unclipped off-policy IS (c = inf) at high staleness.
- Falsified Baseline F2: Fixed tight PPO clip (c = 1.2) across high staleness.
- Falsified Baseline F3: Uncorrected advantage-only PER (no IS correction, no staleness decay).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


def norm_cdf(x: float) -> float:
    """Standard normal CDF via math.erf (exact FP64)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def clipped_is_exact_moments(c: float, sigma: float) -> Dict[str, float]:
    """Exact closed-form moments of min(rho, c) for log-normal rho = exp(-sigma^2/2 + sigma*Z).

    Satisfies E[rho] = 1, Var(rho) = exp(sigma^2) - 1, KL(pi || pi_old) = sigma^2 / 2.
    """
    if c <= 0.0:
        raise ValueError("Clip threshold c must be positive")
    if sigma <= 0.0:
        mean_c = min(1.0, c)
        return {
            "mean": mean_c,
            "bias": 1.0 - mean_c,
            "second_moment": mean_c * mean_c,
            "variance": 0.0,
        }
    zc = (math.log(c) + 0.5 * sigma * sigma) / sigma
    mean_c = norm_cdf(zc - sigma) + c * (1.0 - norm_cdf(zc))
    bias_c = 1.0 - mean_c
    m2_c = math.exp(sigma * sigma) * norm_cdf(zc - 2.0 * sigma) + (c * c) * (1.0 - norm_cdf(zc))
    var_c = max(0.0, m2_c - mean_c * mean_c)
    return {
        "mean": mean_c,
        "bias": bias_c,
        "second_moment": m2_c,
        "variance": var_c,
    }


def clipped_is_quadrature_moments(c: float, sigma: float, n_nodes: int = 80) -> Dict[str, float]:
    """Split Gauss-Legendre quadrature reference (split at kink z_c) for exact FP64 parity."""
    zc = (math.log(c) + 0.5 * sigma * sigma) / sigma
    a_lo, b_hi = -14.0, 14.0
    x, w = np.polynomial.legendre.leggauss(n_nodes)

    def _integrate_segment(lo: float, hi: float) -> Tuple[float, float]:
        if hi <= lo:
            return 0.0, 0.0
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        z = mid + half * x
        wz = half * w
        pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        rho = np.exp(-0.5 * sigma * sigma + sigma * z)
        cl = np.minimum(rho, c)
        return float(np.sum(wz * pdf * cl)), float(np.sum(wz * pdf * cl * cl))

    m1_l, m2_l = _integrate_segment(a_lo, min(zc, b_hi))
    m1_r, m2_r = _integrate_segment(max(zc, a_lo), b_hi)
    mean_c = m1_l + m1_r
    m2_c = m2_l + m2_r
    return {
        "mean": mean_c,
        "bias": 1.0 - mean_c,
        "second_moment": m2_c,
        "variance": max(0.0, m2_c - mean_c * mean_c),
    }


def clipped_is_mse(c: float, sigma: float, n_samples: int) -> float:
    """Exact MSE(c; sigma, N) = Bias(c)^2 + Var(min(rho, c)) / N."""
    m = clipped_is_exact_moments(c, sigma)
    return m["bias"] ** 2 + m["variance"] / float(n_samples)


def optimize_clip_threshold(
    sigma: float,
    n_samples: int,
    c_min: float = 0.5,
    c_max: float = 500.0,
) -> Tuple[float, float]:
    """Novel Algorithm 1 (`ExactClip-BV-Optimizer`): Golden-section search in log-c space."""
    lo = math.log(c_min)
    hi = math.log(c_max)
    phi = (math.sqrt(5.0) - 1.0) / 2.0

    a, b = lo, hi
    x1 = b - phi * (b - a)
    x2 = a + phi * (b - a)
    f1 = clipped_is_mse(math.exp(x1), sigma, n_samples)
    f2 = clipped_is_mse(math.exp(x2), sigma, n_samples)

    for _ in range(80):
        if f1 < f2:
            b = x2
            x2, f2 = x1, f1
            x1 = b - phi * (b - a)
            f1 = clipped_is_mse(math.exp(x1), sigma, n_samples)
        else:
            a = x1
            x1, f1 = x2, f2
            x2 = a + phi * (b - a)
            f2 = clipped_is_mse(math.exp(x2), sigma, n_samples)

    c_opt = math.exp(0.5 * (a + b))
    return c_opt, clipped_is_mse(c_opt, sigma, n_samples)


def kish_ess(weights: np.ndarray) -> float:
    """Kish Effective Sample Size: (sum w_i)^2 / sum(w_i^2)."""
    s1 = float(np.sum(weights))
    s2 = float(np.sum(weights * weights))
    if s2 <= 0.0:
        return 0.0
    return (s1 * s1) / s2


def simulate_async_replay_buffer(
    buffer_size: int = 8192,
    batch_size: int = 512,
    n_trials: int = 120,
    seed: int = 42,
) -> Dict[str, float]:
    """Compare Novel Algorithm 2 (`Staleness-Aware-PER-Clip`) vs uniform replay and F3.

    Every staleness tier tau_t has unbiased on-policy target E_pi[Y] = E_old[rho * Y] = 1.0.
    Novel Algorithm 2 allocates sampling budget across staleness tiers proportionally to
    inverse clipped-IS variance (Gauss-Markov optimal convex combination of tiers), while
    applying exact within-tier PER debiasing and per-tier optimal clipping c*(sigma_t).
    """
    rng = np.random.default_rng(seed)

    tiers = np.array([0.4, 0.8, 1.4, 2.2])
    tier_idx = rng.integers(0, len(tiers), size=buffer_size)
    sigmas = tiers[tier_idx]

    z_rho = rng.normal(size=buffer_size)
    rhos = np.exp(-0.5 * sigmas * sigmas + sigmas * z_rho)
    # Exact on-policy ground truth: E_pi[Y] = E_old[rho * Y] = 1.0 across all tiers
    y_vals = 1.0 + 0.8 * (z_rho - sigmas)
    mu_true = 1.0

    # Per-tier optimal clip & inverse-variance precision weights
    c_opt_map = {}
    tier_precision = np.zeros(len(tiers))
    for t_i, s in enumerate(tiers):
        c_t, _ = optimize_clip_threshold(float(s), batch_size)
        c_opt_map[t_i] = c_t
        v_t = clipped_is_exact_moments(c_t, float(s))["variance"] + 0.1
        tier_precision[t_i] = 1.0 / v_t
    tier_probs = tier_precision / np.sum(tier_precision)
    c_opts = np.array([c_opt_map[int(ti)] for ti in tier_idx])

    # Within-tier priority proportional to |Y_i|^0.35 (mild PER) + exact within-tier debiasing
    p_within = np.zeros(buffer_size)
    n_per_tier = np.zeros(len(tiers))
    for t_i in range(len(tiers)):
        mask = tier_idx == t_i
        n_per_tier[t_i] = float(np.sum(mask))
        raw_w = np.power(np.abs(y_vals[mask]) + 0.2, 0.35)
        p_within[mask] = raw_w / np.sum(raw_w)

    # Joint sampling probability: P(i) = tier_probs[t(i)] * p_within[i]
    # Because every tier estimates the SAME target mu_true, we debias ONLY within-tier PER
    # (1 / (N_t * p_within[i])), keeping inverse-variance tier weights intact!
    prob_algo2 = tier_probs[tier_idx] * p_within
    prob_algo2 = prob_algo2 / np.sum(prob_algo2)

    raw_p_f3 = np.power(np.abs(y_vals) + 0.1, 1.0)
    prob_f3 = raw_p_f3 / np.sum(raw_p_f3)

    sq_err_algo2 = []
    ess_algo2 = []
    sq_err_unif_unclip = []
    ess_unif_unclip = []
    sq_err_f3 = []

    for _ in range(n_trials):
        idx2 = rng.choice(buffer_size, size=batch_size, replace=True, p=prob_algo2)
        w_within_per = 1.0 / (n_per_tier[tier_idx[idx2]] * p_within[idx2])
        w_is = np.minimum(rhos[idx2], c_opts[idx2])
        w_eff = w_within_per * w_is
        est_algo2 = float(np.sum(w_eff * y_vals[idx2]) / np.sum(w_eff))
        sq_err_algo2.append((est_algo2 - mu_true) ** 2)
        ess_algo2.append(kish_ess(w_eff) / float(batch_size))

        idx_u = rng.integers(0, buffer_size, size=batch_size)
        w_u = rhos[idx_u]
        est_u = float(np.mean(w_u * y_vals[idx_u]))
        sq_err_unif_unclip.append((est_u - mu_true) ** 2)
        ess_unif_unclip.append(kish_ess(w_u) / float(batch_size))

        idx3 = rng.choice(buffer_size, size=batch_size, replace=True, p=prob_f3)
        est_f3 = float(np.mean(y_vals[idx3]))
        sq_err_f3.append((est_f3 - mu_true) ** 2)

    mse_algo2 = float(np.mean(sq_err_algo2))
    mse_unif = float(np.mean(sq_err_unif_unclip))
    mse_f3 = float(np.mean(sq_err_f3))

    return {
        "algo2_mse": mse_algo2,
        "algo2_ess_frac": float(np.mean(ess_algo2)),
        "unif_unclipped_mse": mse_unif,
        "unif_unclipped_ess_frac": float(np.mean(ess_unif_unclip)),
        "f3_uncorrected_per_mse": mse_f3,
        "algo2_vs_unif_mse_reduction_x": mse_unif / max(mse_algo2, 1e-12),
        "algo2_vs_f3_mse_reduction_x": mse_f3 / max(mse_algo2, 1e-12),
    }


def run_full_benchmark() -> Dict[str, object]:
    """Run deterministic end-to-end benchmark for Lab 2."""
    sigma_high = 2.0
    n_samples = 1024

    m_exact = clipped_is_exact_moments(c=4.0, sigma=1.2)
    m_quad = clipped_is_quadrature_moments(c=4.0, sigma=1.2, n_nodes=80)
    quad_parity_err = max(
        abs(m_exact["mean"] - m_quad["mean"]),
        abs(m_exact["variance"] - m_quad["variance"]),
    )

    c_opt, mse_opt = optimize_clip_threshold(sigma_high, n_samples)
    f1_unclipped_var = math.exp(sigma_high ** 2) - 1.0
    f1_unclipped_mse = f1_unclipped_var / float(n_samples)
    f2_ppo_mse = clipped_is_mse(1.2, sigma_high, n_samples)
    f2_ppo_bias = clipped_is_exact_moments(1.2, sigma_high)["bias"]

    replay = simulate_async_replay_buffer(buffer_size=8192, batch_size=512, n_trials=120, seed=42)

    return {
        "sigma_high": sigma_high,
        "n_samples": n_samples,
        "quad_parity_max_abs_err": quad_parity_err,
        "algo1_c_opt": c_opt,
        "algo1_mse": mse_opt,
        "f1_unclipped_var": f1_unclipped_var,
        "f1_unclipped_mse": f1_unclipped_mse,
        "f2_ppo_c12_mse": f2_ppo_mse,
        "f2_ppo_c12_bias": f2_ppo_bias,
        "algo1_vs_f1_mse_reduction_x": f1_unclipped_mse / mse_opt,
        "algo1_vs_f2_mse_reduction_x": f2_ppo_mse / mse_opt,
        "replay": replay,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_full_benchmark(), indent=2))
