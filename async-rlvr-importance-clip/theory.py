"""Analytical theory for importance-weight variance reduction in async RLVR.

Covers:
  - Dual-clipped importance sampling (IS) ratios (DAPO Clip-Higher + Ye et al. negative-adv cap)
  - Exact log-normal IS variance vs Popoviciu bounded clipped-IS variance
  - Kish's Effective Sample Size (ESS) and normalized ESS
  - ESS-adaptive staleness gating rule
  - Adaptive KL-penalty trust region controller
  - Speculative draft-model weight-sync cadence & acceptance-rate decay
  - Async throughput vs staleness speedup trade-off model
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class ClipISConfig:
    """Hyperparameters for dual-clipped IS + KL trust region + ESS gate."""

    eps_lo: float = 0.20
    eps_hi: float = 0.28  # DAPO Clip-Higher asymmetry
    dual_clip_c: float = 3.0  # Negative-advantage upper cap (Ye et al. 2020)
    kl_target: float = 0.04  # Per-step effective KL target
    kl_beta_init: float = 0.04  # Initial KL penalty coefficient
    kl_beta_min: float = 0.005
    kl_beta_max: float = 0.50
    kl_adapt_factor: float = 1.35
    ess_low: float = 0.35  # Throttle tau down when ESS_norm < ess_low
    ess_high: float = 0.60  # Allow tau up when ESS_norm > ess_high & KL < kl_target
    draft_sync_interval: int = 2  # Sync speculative draft head every k optimizer steps
    tau_min: int = 1
    tau_max: int = 8


def unclipped_is_variance(tau: float, kl_per_step: float) -> float:
    """Exact variance of log-normal IS ratio rho = exp(X), X ~ N(-tau*d, 2*tau*d).

    E[rho] = 1 and Var(rho) = exp(2 * tau * d) - 1.
    Matches the e2e-rlvr-posttrain-sim formula calibrated on tau=6 collapse.
    """
    exponent = 2.0 * max(0.0, tau) * max(0.0, kl_per_step)
    if exponent > 700.0:
        return float("inf")
    return math.expm1(exponent)


def unclipped_ess_norm_theory(tau: float, kl_per_step: float) -> float:
    """Theoretical normalized ESS = 1 / (1 + Var(rho)) = exp(-2 * tau * kl_per_step)."""
    exponent = 2.0 * max(0.0, tau) * max(0.0, kl_per_step)
    if exponent > 700.0:
        return 0.0
    return math.exp(-exponent)


def clipped_is_popoviciu_bound(lo: float, hi: float) -> float:
    """Popoviciu upper bound on variance of any random variable supported on [lo, hi]."""
    if hi < lo:
        raise ValueError(f"Expected hi >= lo, got lo={lo}, hi={hi}")
    return 0.25 * (hi - lo) ** 2


def clip_is_ratio(
    rho: np.ndarray,
    eps_lo: float = 0.20,
    eps_hi: float = 0.28,
) -> np.ndarray:
    """Asymmetric token-level IS ratio clipping (DAPO Clip-Higher)."""
    lo = 1.0 - eps_lo
    hi = 1.0 + eps_hi
    return np.clip(rho, lo, hi)


def dual_clip_surrogate(
    rho: np.ndarray,
    advantage: np.ndarray,
    eps_lo: float = 0.20,
    eps_hi: float = 0.28,
    dual_clip_c: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dual-clipped PPO/GRPO surrogate objective and effective weight.

    For A >= 0: min(rho * A, clip(rho, 1-eps_lo, 1+eps_hi) * A)
    For A <  0: max(min(rho * A, clip(rho, 1-eps_lo, 1+eps_hi) * A), c * A)

    Also returns the effective bounded IS weight rho_eff in [0, max(1+eps_hi, c)].
    """
    if dual_clip_c <= 1.0:
        raise ValueError(f"dual_clip_c must be > 1.0, got {dual_clip_c}")
    lo = 1.0 - eps_lo
    hi = 1.0 + eps_hi
    rho_clipped = np.clip(rho, lo, hi)

    obj_unclipped = rho * advantage
    obj_clipped = rho_clipped * advantage
    ppo_obj = np.minimum(obj_unclipped, obj_clipped)

    neg_mask = advantage < 0.0
    dual_obj = np.where(neg_mask, np.maximum(ppo_obj, dual_clip_c * advantage), ppo_obj)

    # Effective importance weight applied to A (bounded even on negative-advantage tails)
    rho_eff = np.where(neg_mask, np.minimum(rho, dual_clip_c), np.minimum(rho, hi))
    rho_eff = np.maximum(rho_eff, 0.0)
    return dual_obj, rho_eff


def compute_ess(weights: np.ndarray, eps: float = 1e-12) -> Tuple[float, float]:
    """Compute Kish's Effective Sample Size (ESS) and normalized ESS = ESS / N."""
    w = np.asarray(weights, dtype=np.float64)
    n = w.size
    if n == 0:
        return 0.0, 0.0
    w_nonneg = np.maximum(w, 0.0)
    s1 = float(np.sum(w_nonneg))
    s2 = float(np.sum(w_nonneg * w_nonneg))
    if s2 <= eps or s1 <= eps:
        return 0.0, 0.0
    ess = (s1 * s1) / s2
    ess = min(float(n), max(1.0, ess))
    return ess, ess / float(n)


def ess_adaptive_staleness_gate(
    current_tau: int,
    ess_norm: float,
    kl_div: float,
    cfg: ClipISConfig,
) -> int:
    """Adaptively throttle or open the async staleness window tau_eff.

    - If ESS drops below ess_low OR KL exceeds 1.5 * kl_target: throttle down by 1
      (or drop faster if ESS is severely collapsed < 0.5 * ess_low).
    - If ESS is healthy (> ess_high) AND KL < kl_target: expand window by 1 up to tau_max.
    - Otherwise hold current_tau to avoid oscillation (hysteresis band).
    """
    if ess_norm < 0.5 * cfg.ess_low or kl_div > 2.0 * cfg.kl_target:
        return max(cfg.tau_min, current_tau - 2)
    if ess_norm < cfg.ess_low or kl_div > 1.5 * cfg.kl_target:
        return max(cfg.tau_min, current_tau - 1)
    if ess_norm > cfg.ess_high and kl_div < cfg.kl_target:
        return min(cfg.tau_max, current_tau + 1)
    return current_tau


def update_kl_beta(
    beta: float,
    kl_div: float,
    cfg: ClipISConfig,
) -> float:
    """Multiplicative dual-ascent update for the adaptive KL-penalty trust region."""
    if kl_div > 1.25 * cfg.kl_target:
        new_beta = beta * cfg.kl_adapt_factor
    elif kl_div < 0.75 * cfg.kl_target:
        new_beta = beta / cfg.kl_adapt_factor
    else:
        new_beta = beta
    return float(min(cfg.kl_beta_max, max(cfg.kl_beta_min, new_beta)))


def draft_acceptance_rate(
    sync_interval: int,
    kl_per_step: float,
    base_accept: float = 0.78,
    drift_sensitivity: float = 1.65,
) -> float:
    """Speculative draft-model token acceptance probability under periodic sync every k steps.

    Average staleness between draft refreshes is (k - 1) / 2 steps, so expected
    draft-target KL drift grows linearly with sync_interval k.
    """
    if sync_interval < 1:
        raise ValueError(f"sync_interval must be >= 1, got {sync_interval}")
    avg_draft_lag = 0.5 * (sync_interval - 1)
    avg_draft_kl = avg_draft_lag * max(0.0, kl_per_step)
    return float(base_accept * math.exp(-drift_sensitivity * avg_draft_kl))


def speculative_speedup_factor(
    sync_interval: int,
    kl_per_step: float,
    draft_len_gamma: int = 4,
    draft_cost_ratio: float = 0.08,
    sync_overhead_s: float = 2.4,
    base_rollout_step_s: float = 28.0,
) -> Tuple[float, float, float]:
    """Return (net_rollout_speedup, mean_accept_rate, sync_overhead_fraction).

    Uses the standard exact speculative decoding expected-tokens-per-verify-step
    formula E[tokens] = (1 - alpha^(gamma+1)) / (1 - alpha), penalized by draft
    forward overhead (gamma * draft_cost_ratio) and amortized weight sync cost.
    """
    alpha = draft_acceptance_rate(sync_interval, kl_per_step)
    if abs(1.0 - alpha) < 1e-9:
        expected_toks = float(draft_len_gamma + 1)
    else:
        expected_toks = (1.0 - alpha ** (draft_len_gamma + 1)) / (1.0 - alpha)
    verify_cost = 1.0 + draft_len_gamma * draft_cost_ratio
    raw_speedup = max(1.0, expected_toks / verify_cost)
    spec_rollout_s = base_rollout_step_s / raw_speedup
    amortized_sync_s = sync_overhead_s / float(sync_interval)
    net_rollout_s = spec_rollout_s + amortized_sync_s
    net_speedup = base_rollout_step_s / net_rollout_s
    sync_frac = amortized_sync_s / net_rollout_s
    return float(net_speedup), float(alpha), float(sync_frac)


def async_step_time_seconds(
    tau_eff: float,
    cot_pareto_alpha: float,
    sync_interval: int = 2,
    kl_per_step: float = 0.08,
    base_train_s: float = 18.0,
    base_rollout_s: float = 28.0,
    use_spec_decode: bool = True,
    is_sync_barrier: bool = False,
) -> Tuple[float, float]:
    """Estimate steady-state step time (s) and draft sync overhead fraction.

    Under Sync GRPO (is_sync_barrier=True), the cluster stalls on the heavy-tailed
    Pareto straggler makespan factor M(alpha), which blows up sharply as alpha -> 1.
    Under async RLVR, increasing tau_eff amortizes residual pipeline bubbles up to
    the trainer compute floor (saturating past tau ~ 4-6).
    """
    # Heavy-tailed straggler amplification factor (calibrated to alpha=1.65 -> ~2.6x)
    alpha_clamped = max(1.15, cot_pareto_alpha)
    straggler_mult = 1.0 + 1.04 / (alpha_clamped - 1.0)

    if use_spec_decode:
        spec_speedup, _, sync_frac = speculative_speedup_factor(
            sync_interval=sync_interval,
            kl_per_step=kl_per_step,
            base_rollout_step_s=base_rollout_s,
        )
        eff_rollout_s = base_rollout_s / spec_speedup
    else:
        eff_rollout_s = base_rollout_s
        sync_frac = 0.0

    if is_sync_barrier:
        # Colocated sync GRPO pays full straggler barrier + training sequentially
        return float(eff_rollout_s * straggler_mult + base_train_s), float(sync_frac)

    # Disaggregated async pipeline: overlap rollout & train, with residual bubble
    # shrinking as 1 / (1 + tau_eff)
    pipeline_bubble = (straggler_mult - 1.0) * 0.42 * base_rollout_s / (1.0 + 0.9 * max(0.0, tau_eff))
    # Small weight-version bookkeeping / scheduling overhead
    sched_overhead = 0.35 + 0.08 * max(0.0, tau_eff)
    step_s = max(base_train_s, eff_rollout_s) + pipeline_bubble + sched_overhead
    return float(step_s), float(sync_frac)
