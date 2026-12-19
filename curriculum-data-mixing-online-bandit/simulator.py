"""
Online Non-Stationary Multi-Domain Pretraining Data-Mixing Bandit Simulator.

Models multi-domain LLM pretraining across K=6 heterogeneous domains
(Web, Code, Math, Books, Science, Multilingual) under non-stationary
power-law marginal scaling gains r_{t,k} with a mid-training curriculum shift
at `shift_step` (Web/Books saturate while Math/Code unlock high marginal gain),
paired with exact power-law domain loss tracking L_k(n_k) = E_k + A_k (n_k + c_k)^(-alpha_k).

Implements:
  - Strong Baselines:
      1. Oracle-Clairvoyant-Marginal (exact upper bound picking argmax_k r_{t,k})
      2. Static-Uniform-Mix (fixed 1/K uniform weights)
      3. Static-Initial-DoReMi (fixed weights calibrated to Phase-1 marginal gains)
  - Novel Algorithm 1:
      `Discounted-EXP3-MirrorDescent`:
      Entropic Online Mirror Descent (EXP3-IX / Hedge) with exponential
      discounting gamma in (0,1) + exploration floor w_min > 0.
  - Novel Algorithm 2:
      `SlidingWindow-UCB-ScalingMix`:
      Sliding-window (window W) local marginal-gain estimator with variance-aware
      UCB bonus and entropic simplex projection with floor w_min > 0.
  - Falsified Dead Ends:
      D1. `Stationary-Undiscounted-EXP3`: standard stationary undiscounted
          EXP3/Hedge with 1/sqrt(t) decaying learning rate; lags severely after
          the mid-training shift due to stale Phase-1 cumulative mass.
      D2. `Greedy-Argmax-ZeroExplore`: pure greedy argmax with w_min = 0 under
          bandit feedback; locks onto Phase-1 leader (Web), never observes
          Phase-2 Math/Code surge, and permanently starves non-leader domains.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np


@dataclass
class DomainSpec:
    name: str
    irreducible_loss: float  # E_k
    scale_a: float           # A_k
    offset_c: float          # c_k (billions of tokens)
    alpha: float             # power-law exponent alpha_k
    p1_gain: float           # Phase-1 marginal curriculum gain
    p2_gain: float           # Phase-2 marginal curriculum gain
    noise_std: float         # Bandit observation noise std


DEFAULT_DOMAINS: List[DomainSpec] = [
    DomainSpec("Web",          1.40, 2.20, 0.50, 0.45, 0.88, 0.14, 0.03),
    DomainSpec("Code",         0.95, 2.80, 1.20, 0.34, 0.30, 0.84, 0.04),
    DomainSpec("Math",         1.05, 3.10, 1.50, 0.32, 0.22, 0.94, 0.04),
    DomainSpec("Books",        1.55, 1.90, 0.80, 0.42, 0.62, 0.20, 0.03),
    DomainSpec("Science",      1.20, 2.40, 1.00, 0.36, 0.40, 0.58, 0.03),
    DomainSpec("Multilingual", 1.35, 2.10, 0.90, 0.38, 0.35, 0.42, 0.03),
]


def domain_loss(spec: DomainSpec, n_tokens: float) -> float:
    return spec.irreducible_loss + spec.scale_a * ((n_tokens + spec.offset_c) ** (-spec.alpha))


def marginal_gain(spec: DomainSpec, n_tokens: float, phase2: bool) -> float:
    """Power-law marginal loss reduction -dL_k/dn_k (strictly decreasing in n_tokens)."""
    base = spec.alpha * spec.scale_a * ((n_tokens + spec.offset_c) ** (-(spec.alpha + 1.0)))
    return base * (spec.p2_gain if phase2 else spec.p1_gain)


def project_simplex_with_floor(logits: np.ndarray, w_min: float) -> np.ndarray:
    """Entropic mirror projection onto {w in Delta_K : w_k >= w_min}."""
    K = len(logits)
    shifted = logits - np.max(logits)
    probs = np.exp(shifted)
    probs = probs / np.sum(probs)
    rem = 1.0 - K * w_min
    return w_min + rem * probs


def _build_reward_schedule(
    domains: List[DomainSpec], steps: int, shift_step: int
) -> np.ndarray:
    """Non-stationary exogenous marginal curriculum reward schedule r_{t,k}."""
    K = len(domains)
    R = np.zeros((steps, K), dtype=np.float64)
    for t in range(steps):
        for k, d in enumerate(domains):
            if t < shift_step:
                # Smooth power-law decay during Phase 1
                decay = (1.0 + 0.008 * t) ** (-d.alpha)
                R[t, k] = d.p1_gain * decay
            else:
                # Phase-2 curriculum shift + gradual saturation
                dt = t - shift_step
                decay = (1.0 + 0.004 * dt) ** (-d.alpha)
                R[t, k] = d.p2_gain * decay
    return R


def run_curriculum_benchmark(
    domains: List[DomainSpec] = DEFAULT_DOMAINS,
    steps: int = 300,
    shift_step: int = 100,
    tokens_per_step: float = 0.25,
    w_min: float = 0.03,
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """
    Deterministic multi-domain online data-mixing benchmark under bandit feedback.
    """
    K = len(domains)
    R = _build_reward_schedule(domains, steps, shift_step)
    rng = np.random.default_rng(seed)
    noise_matrix = np.zeros((steps, K), dtype=np.float64)
    for k, d in enumerate(domains):
        noise_matrix[:, k] = rng.normal(0.0, d.noise_std, size=steps)

    # Static-Initial-DoReMi calibrated strictly to Phase-1 t=0 gains
    static_doremi_w = R[0] / np.sum(R[0])

    def _eval_policy(name: str) -> Dict[str, float]:
        n = np.zeros(K, dtype=np.float64)
        total_utility = 0.0
        phase2_utility = 0.0

        disc_score = np.zeros(K, dtype=np.float64)
        stat_score = np.zeros(K, dtype=np.float64)
        win_W = 24
        window_obs: List[np.ndarray] = []
        greedy_est = np.zeros(K, dtype=np.float64)
        greedy_counts = np.zeros(K, dtype=np.float64)

        for t in range(steps):
            r_t = R[t]
            phase2 = t >= shift_step

            if name == "Oracle-Clairvoyant-Marginal":
                best = int(np.argmax(r_t))
                w = np.full(K, w_min, dtype=np.float64)
                w[best] += 1.0 - K * w_min

            elif name == "Static-Uniform-Mix":
                w = np.ones(K, dtype=np.float64) / K

            elif name == "Static-Initial-DoReMi":
                w = static_doremi_w.copy()

            elif name == "Discounted-EXP3-MirrorDescent":
                eta = 1.6
                w = project_simplex_with_floor(eta * disc_score, w_min)

            elif name == "SlidingWindow-UCB-ScalingMix":
                if len(window_obs) == 0:
                    w = np.ones(K, dtype=np.float64) / K
                else:
                    arr = np.vstack(window_obs[-win_W:])
                    mean_g = np.mean(arr, axis=0)
                    std_g = np.std(arr, axis=0)
                    ucb = mean_g + 0.4 * std_g / np.sqrt(len(arr))
                    w = project_simplex_with_floor(14.0 * ucb, w_min)

            elif name == "Stationary-Undiscounted-EXP3":
                # Dead End D1: undiscounted cumulative history + decaying lr 1/sqrt(t+1)
                eta_t = 0.6 / np.sqrt(t + 1.0)
                w = project_simplex_with_floor(eta_t * stat_score, w_min)

            elif name == "Greedy-Argmax-ZeroExplore":
                # Dead End D2: pure greedy argmax, zero exploration floor
                if t == 0:
                    w = np.ones(K, dtype=np.float64) / K
                else:
                    best = int(np.argmax(greedy_est))
                    w = np.zeros(K, dtype=np.float64)
                    w[best] = 1.0

            dn = w * tokens_per_step
            step_util = float(np.dot(w, r_t))
            total_utility += step_util
            if phase2:
                phase2_utility += step_util
            n += dn

            # Bandit feedback: domains with w_k > 0 yield noisy observation; zero-weight arms yield NO feedback
            obs = np.where(
                w > 1e-9,
                np.clip(r_t + noise_matrix[t] / np.sqrt(np.maximum(w, 1e-3)), 0.0, 2.0),
                0.0,
            )

            if name == "Discounted-EXP3-MirrorDescent":
                disc_score = 0.88 * disc_score + obs
            elif name == "SlidingWindow-UCB-ScalingMix":
                window_obs.append(obs)
            elif name == "Stationary-Undiscounted-EXP3":
                stat_score = stat_score + obs
            elif name == "Greedy-Argmax-ZeroExplore":
                for k in range(K):
                    if w[k] > 1e-9:
                        greedy_counts[k] += 1.0
                        greedy_est[k] += (obs[k] - greedy_est[k]) / greedy_counts[k]

        final_losses = np.array([domain_loss(domains[k], n[k]) for k in range(K)])
        token_shares = n / np.sum(n)
        return {
            "total_utility": float(total_utility),
            "phase2_utility": float(phase2_utility),
            "mean_final_loss": float(np.mean(final_losses)),
            "worst_domain_loss": float(np.max(final_losses)),
            "min_token_share": float(np.min(token_shares)),
            "max_token_share": float(np.max(token_shares)),
        }

    policies = [
        "Oracle-Clairvoyant-Marginal",
        "Static-Uniform-Mix",
        "Static-Initial-DoReMi",
        "Discounted-EXP3-MirrorDescent",
        "SlidingWindow-UCB-ScalingMix",
        "Stationary-Undiscounted-EXP3",
        "Greedy-Argmax-ZeroExplore",
    ]
    out = {p: _eval_policy(p) for p in policies}

    oracle_tot = out["Oracle-Clairvoyant-Marginal"]["total_utility"]
    oracle_p2 = out["Oracle-Clairvoyant-Marginal"]["phase2_utility"]
    for p, m in out.items():
        m["dynamic_regret"] = float(oracle_tot - m["total_utility"])
        m["phase2_regret"] = float(oracle_p2 - m["phase2_utility"])
    return out
