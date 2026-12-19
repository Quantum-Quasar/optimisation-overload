"""Deterministic async RLVR training & variance-reduction simulator.

Compares 5 methods head-to-head across staleness tau in {1, 2, 4, 6, 8},
CoT length Pareto variance, reward-model flip noise, and draft-sync cadence:
  1. sync_grpo           : On-policy colocated GRPO (tau=0, batch straggler barrier)
  2. unbounded_async     : Naive off-policy async RLVR (no clipping, no KL trust region)
  3. staleguard_streamrl : Loop 9 baseline (caps tau<=2, DAPO Clip-Higher)
  4. unclipped_is_async  : Full off-policy IS ratio without clipping (variance explosion)
  5. clipis_async_rlvr   : Novel dual-clipped IS + adaptive KL trust region +
                           ESS-adaptive staleness gate + periodic draft sync
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from theory import (
    ClipISConfig,
    async_step_time_seconds,
    clip_is_ratio,
    compute_ess,
    dual_clip_surrogate,
    ess_adaptive_staleness_gate,
    update_kl_beta,
)


METHODS = (
    "sync_grpo",
    "unbounded_async",
    "staleguard_streamrl",
    "unclipped_is_async",
    "clipis_async_rlvr",
)


@dataclass(frozen=True)
class SimScenario:
    """Configuration for a deterministic RLVR simulation run."""

    name: str = "default"
    tau: int = 4
    cot_pareto_alpha: float = 1.65  # Lower = heavier tail / higher CoT variance
    reward_noise_eta: float = 0.0  # Binary verifier flip probability
    draft_sync_interval: int = 2  # Sync speculative draft head every k steps
    num_steps: int = 80
    batch_prompts: int = 64
    group_size: int = 8
    kl_per_step_base: float = 0.24  # Matches e2e-rlvr-posttrain-sim tau=6 Var~16.9-17.9
    target_pass_at_1: float = 0.80
    seed: int = 20261218
    # Optional ClipIS ablation overrides
    eps_lo: float = 0.20
    eps_hi: float = 0.28
    dual_clip_c: float = 3.0
    use_spec_decode: bool = True


@dataclass
class SimResult:
    """Outcome metrics from one deterministic simulation run."""

    method: str
    scenario: str
    tau_config: int
    mean_tau_eff: float
    final_pass_at_1: float
    peak_pass_at_1: float
    collapsed: bool
    mean_is_variance: float
    max_is_variance: float
    mean_ess_norm: float
    min_ess_norm: float
    mean_clip_frac: float
    mean_kl_div: float
    mean_step_time_s: float
    total_wall_clock_s: float
    draft_sync_overhead_frac: float
    steps_to_target: Optional[int]
    ttt_s: Optional[float]  # Time-to-Target Pass@1 (seconds); None if never reached
    pass_curve: List[float] = field(default_factory=list)


def _sample_cot_lengths(
    rng: np.random.Generator,
    count: int,
    pareto_alpha: float,
    l_min: float = 256.0,
    l_max: float = 32768.0,
) -> np.ndarray:
    """Sample heavy-tailed CoT token lengths from truncated Pareto(alpha)."""
    raw = (rng.pareto(pareto_alpha, size=count) + 1.0) * l_min
    return np.clip(raw, l_min, l_max)


def run_simulation(method: str, scenario: SimScenario) -> SimResult:
    """Run one deterministic multi-step RLVR policy optimization trajectory."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {METHODS}")

    rng = np.random.default_rng(scenario.seed)
    cfg = ClipISConfig(
        eps_lo=scenario.eps_lo,
        eps_hi=scenario.eps_hi,
        dual_clip_c=scenario.dual_clip_c,
        draft_sync_interval=scenario.draft_sync_interval,
        tau_max=max(1, scenario.tau),
    )

    # Effective policy skill logit mapped to Pass@1 via sigmoid
    # Start near Pass@1 ~ 0.35 (logit ~ -0.62)
    skill = -0.62
    target_logit = math.log(scenario.target_pass_at_1 / (1.0 - scenario.target_pass_at_1))

    # Method-specific initial state
    if method == "sync_grpo":
        tau_eff = 0
        beta_kl = 0.02
    elif method == "staleguard_streamrl":
        tau_eff = min(2, scenario.tau)
        beta_kl = 0.03
    else:
        tau_eff = scenario.tau
        beta_kl = cfg.kl_beta_init

    # Heavy-tail CoT variance amplifies effective log-ratio variance per step
    # (longer CoTs accumulate more token-level policy divergence)
    alpha_clamped = max(1.15, scenario.cot_pareto_alpha)
    cot_var_mult = 1.0 + 0.16 * max(0.0, 2.2 - alpha_clamped)

    pass_curve: List[float] = []
    is_vars: List[float] = []
    ess_list: List[float] = []
    clip_fracs: List[float] = []
    kl_divs: List[float] = []
    tau_hist: List[float] = []
    step_times: List[float] = []
    sync_fracs: List[float] = []

    steps_to_target: Optional[int] = None
    ttt_s: Optional[float] = None
    cum_wall_s = 0.0
    collapsed = False

    n_samples = scenario.batch_prompts * scenario.group_size

    for step in range(1, scenario.num_steps + 1):
        # Sample CoT lengths for this batch (drives subtle per-prompt drift variance)
        lengths = _sample_cot_lengths(rng, n_samples, scenario.cot_pareto_alpha)
        len_scale = np.sqrt(lengths / 2048.0)

        # Current Pass@1 probability
        p_true = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, skill))))

        # Binary verifiable rewards with symmetric flip noise eta
        raw_r = (rng.random((scenario.batch_prompts, scenario.group_size)) < p_true).astype(np.float64)
        if scenario.reward_noise_eta > 0.0:
            flips = rng.random(raw_r.shape) < scenario.reward_noise_eta
            rewards = np.where(flips, 1.0 - raw_r, raw_r)
        else:
            rewards = raw_r

        # Dr. GRPO length-debiased group-centered advantage (no std division bias)
        group_mean = np.mean(rewards, axis=1, keepdims=True)
        adv = (rewards - group_mean).reshape(-1)
        zero_adv_frac = float(np.mean(np.all(rewards == rewards[:, :1], axis=1)))
        # Signal quality factor (discounted cleanly when prompts saturate or flip noisily)
        noise_atten = max(0.0, 1.0 - 2.0 * scenario.reward_noise_eta)
        informative_frac = max(0.05, 1.0 - zero_adv_frac)

        # Step-level KL drift depending on method trust region
        if method == "sync_grpo":
            eff_d = 0.0
        elif method == "clipis_async_rlvr":
            # Adaptive KL-penalty trust region damps effective per-step policy divergence
            eff_d = scenario.kl_per_step_base * cot_var_mult / (1.0 + 18.0 * beta_kl + 0.55 * tau_eff)
        elif method == "staleguard_streamrl":
            # Loop 9 baseline uses mild static KL regularization and caps tau<=2
            eff_d = scenario.kl_per_step_base * cot_var_mult * 0.80
        else:
            # Unbounded async & unclipped IS have no trust-region damping
            eff_d = scenario.kl_per_step_base * cot_var_mult

        # Sample token/sequence-effective log importance ratios log(rho) ~ N(-tau*d, 2*tau*d)
        # so exact E[rho] = 1 and Var(rho) = exp(2*tau*d) - 1.
        if tau_eff == 0:
            log_rho = np.zeros(n_samples, dtype=np.float64)
            rho = np.ones(n_samples, dtype=np.float64)
        else:
            drift = tau_eff * eff_d * (0.75 + 0.25 * np.minimum(len_scale, 2.5))
            log_rho = rng.normal(loc=-drift, scale=np.sqrt(2.0 * np.maximum(drift, 1e-12)))
            log_rho = np.clip(log_rho, -30.0, 30.0)
            rho = np.exp(log_rho)

        # Apply method-specific importance-weight treatment
        if method == "sync_grpo":
            w_eff = np.ones(n_samples, dtype=np.float64)
            clip_frac = 0.0
            kl_est = 0.008 * cot_var_mult
        elif method == "unbounded_async":
            # Naive async policy gradient ignores off-policy correction
            w_eff = np.ones(n_samples, dtype=np.float64)
            clip_frac = 0.0
            kl_est = float(np.mean(tau_eff * eff_d))
        elif method == "unclipped_is_async":
            # Raw unclipped IS ratio: unbiased in expectation, catastrophic variance
            w_eff = rho
            clip_frac = 0.0
            kl_est = float(np.mean(np.maximum(0.0, rho - 1.0 - log_rho)))
        elif method == "staleguard_streamrl":
            w_eff = clip_is_ratio(rho, eps_lo=0.20, eps_hi=0.28)
            clip_frac = float(np.mean((rho < 0.80) | (rho > 1.28)))
            kl_est = float(np.mean(np.maximum(0.0, w_eff - 1.0 - np.log(np.maximum(w_eff, 1e-12)))))
        else:  # clipis_async_rlvr
            _, w_eff = dual_clip_surrogate(
                rho,
                adv,
                eps_lo=cfg.eps_lo,
                eps_hi=cfg.eps_hi,
                dual_clip_c=cfg.dual_clip_c,
            )
            lo = 1.0 - cfg.eps_lo
            hi = 1.0 + cfg.eps_hi
            clip_frac = float(np.mean((rho < lo) | (rho > hi)))
            kl_est = float(np.mean(np.maximum(0.0, np.clip(rho, lo, hi) - 1.0 - np.log(np.clip(rho, lo, hi)))))

        is_var = float(np.var(w_eff))
        _, ess_norm = compute_ess(w_eff)

        # Compute effective policy update (signal vs off-policy bias & variance penalty)
        # Positive progress from informative Dr. GRPO signal
        base_lr = 0.088
        # Over-clipping penalty: when eps_hi is too tiny, valid positive updates get starved
        if method == "clipis_async_rlvr" and cfg.eps_hi < 0.12:
            clip_starvation = 0.25 + 0.75 * (cfg.eps_hi / 0.12)
        else:
            clip_starvation = 1.0

        # Sample-efficiency attenuation from clipping & ESS loss
        eff_signal = (
            base_lr
            * informative_frac
            * noise_atten
            * clip_starvation
            * (0.55 + 0.45 * ess_norm)
            * (1.0 - 0.35 * clip_frac)
        )

        # Uncorrected off-policy bias / variance destabilization
        if method == "unbounded_async":
            # Policy gradient bias grows superlinearly once tau >= 4
            bias_drag = 0.055 * max(0.0, tau_eff - 2.0) * (1.0 + 0.35 * eff_d * tau_eff)
            # Variance noise scales with reward noise and staleness
            grad_noise_std = 0.025 * (1.0 + 0.6 * tau_eff) * (1.0 + scenario.reward_noise_eta)
            if tau_eff >= 4:
                # Collapse regime matching rlvr-rollout-scheduling & e2e-rlvr-posttrain-sim
                skill_delta = eff_signal - bias_drag - rng.normal(0.03, grad_noise_std)
            else:
                skill_delta = eff_signal - 0.015 * tau_eff + rng.normal(0.0, 0.012)
        elif method == "unclipped_is_async":
            # Variance explosion dominates update step when Var(w_eff) > 1.5
            var_penalty = 0.048 * math.log1p(is_var) * max(0.0, is_var - 1.2)
            grad_noise_std = 0.02 * math.sqrt(1.0 + min(is_var, 50.0))
            skill_delta = eff_signal - var_penalty + rng.normal(0.0, grad_noise_std)
        elif method == "staleguard_streamrl":
            # Stable at tau <= 2; slight off-policy tax relative to on-policy per step
            bias_drag = 0.008 * tau_eff
            skill_delta = eff_signal - bias_drag + rng.normal(0.0, 0.008)
        elif method == "clipis_async_rlvr":
            # Dual-clipped IS + adaptive KL trust region keeps variance bounded even at tau=4..8
            residual_drift_tax = 0.0035 * max(0.0, tau_eff - 2.0) * (kl_est / max(cfg.kl_target, 1e-6))
            skill_delta = eff_signal - residual_drift_tax + rng.normal(0.0, 0.007)
        else:  # sync_grpo
            skill_delta = eff_signal + rng.normal(0.0, 0.006)

        skill = max(-3.18, min(3.4, skill + skill_delta))
        # -3.18 corresponds to ~4.0% Pass@1 collapse floor (matching e2e-rlvr-posttrain-sim F2)
        p_after = 1.0 / (1.0 + math.exp(-skill))

        if p_after <= 0.08:
            collapsed = True

        # Wall-clock step timing
        step_s, sync_frac = async_step_time_seconds(
            tau_eff=float(tau_eff),
            cot_pareto_alpha=scenario.cot_pareto_alpha,
            sync_interval=scenario.draft_sync_interval,
            kl_per_step=max(0.03, eff_d if eff_d > 0 else 0.08),
            use_spec_decode=(scenario.use_spec_decode and method != "sync_grpo"),
            is_sync_barrier=(method == "sync_grpo"),
        )
        cum_wall_s += step_s

        if steps_to_target is None and p_after >= scenario.target_pass_at_1:
            steps_to_target = step
            ttt_s = cum_wall_s

        pass_curve.append(p_after)
        is_vars.append(is_var)
        ess_list.append(ess_norm)
        clip_fracs.append(clip_frac)
        kl_divs.append(kl_est)
        tau_hist.append(float(tau_eff))
        step_times.append(step_s)
        sync_fracs.append(sync_frac)

        # Online controllers (only active for ClipIS-AsyncRLVR)
        if method == "clipis_async_rlvr":
            beta_kl = update_kl_beta(beta_kl, kl_est, cfg)
            tau_eff = ess_adaptive_staleness_gate(tau_eff, ess_norm, kl_est, cfg)

    return SimResult(
        method=method,
        scenario=scenario.name,
        tau_config=scenario.tau,
        mean_tau_eff=float(np.mean(tau_hist)),
        final_pass_at_1=pass_curve[-1],
        peak_pass_at_1=float(max(pass_curve)),
        collapsed=collapsed or pass_curve[-1] < 0.25,
        mean_is_variance=float(np.mean(is_vars)),
        max_is_variance=float(max(is_vars)),
        mean_ess_norm=float(np.mean(ess_list)),
        min_ess_norm=float(min(ess_list)),
        mean_clip_frac=float(np.mean(clip_fracs)),
        mean_kl_div=float(np.mean(kl_divs)),
        mean_step_time_s=float(np.mean(step_times)),
        total_wall_clock_s=cum_wall_s,
        draft_sync_overhead_frac=float(np.mean(sync_fracs)),
        steps_to_target=steps_to_target,
        ttt_s=ttt_s,
        pass_curve=pass_curve,
    )
