"""Online curriculum bandit algorithms and static data-mixing baselines.

Implements:
- Novel Algorithm 1: `LearnProgressEXP3Floor`
  Discounted non-stationary EXP3 optimizing scale-normalized, additive-noise-
  invariant reducible learning progress with an exact simplex-conserving
  anti-forgetting floor p_min.
- Novel Algorithm 2: `ProgressDUCBAdaptiveFloor`
  Discounted UCB on scale-normalized reducible learning progress paired with a
  cumulative-progress-gated adaptive anti-forgetting floor (applies p_min only
  to domains that have demonstrated real learning progress, cutting distractor
  waste from p_min down to a tiny exploration probe p_probe).
- Strong Baselines:
  - `StaticUniform`: uniform 1/K weights.
  - `StaticRegMixOracle`: hindsight-optimal fixed static simplex mixture over T.
- Falsified Dead Ends:
  - `RawLossGreedyBandit` (Dead End 1): raw-loss-maximizing bandit -> noise trap.
  - `UnflooredLearnProgressEXP3` (Dead End 2): p_min = 0 -> catastrophic forgetting.
  - `StaticRegMixEarly` (Dead End 3): early-phase proxy RegMix -> late starvation.
  - `StationaryEXP3Floor` (Dead End 4): gamma = 1.0 -> phase-transition inertia.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import math
import numpy as np

from curriculum_env import (
    NonStationaryCurriculumEnv,
    StepFeedback,
    TrajectoryResult,
    fast_static_eval,
)


def apply_uniform_floor(q: np.ndarray, p_min: float) -> np.ndarray:
    """Exact simplex-conserving affine floor: p_k = p_min + (1 - K * p_min) * q_k."""
    K = q.shape[0]
    if p_min < 0.0 or K * p_min > 1.0 + 1e-12:
        raise ValueError(f"Invalid floor p_min={p_min} for K={K}")
    q_sum = float(np.sum(q))
    q_norm = (q / q_sum) if q_sum > 0.0 else np.full(K, 1.0 / K, dtype=np.float64)
    p = p_min + (1.0 - K * p_min) * q_norm
    return p / float(np.sum(p))


def apply_adaptive_floor(q: np.ndarray, floors: np.ndarray) -> np.ndarray:
    """Exact simplex-conserving per-arm floor: p_k = f_k + (1 - sum f) * q_k."""
    K = q.shape[0]
    floor_sum = float(np.sum(floors))
    if np.any(floors < 0.0) or floor_sum > 1.0 + 1e-12:
        raise ValueError(f"Invalid per-arm floors summing to {floor_sum}")
    q_sum = float(np.sum(q))
    q_norm = (q / q_sum) if q_sum > 0.0 else np.full(K, 1.0 / K, dtype=np.float64)
    p = floors + (1.0 - floor_sum) * q_norm
    return p / float(np.sum(p))


def softmax(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    ex = np.exp(np.clip(x - m, -60.0, 60.0))
    return ex / float(np.sum(ex))


def normalized_reducible_progress(
    observed_progress: np.ndarray,
    weights: np.ndarray,
    eps_weight: float = 1e-4,
    eps_scale: float = 1e-4,
) -> np.ndarray:
    """Scale-invariant reducible learning progress in [0, 1].

    1. Per-unit-compute progress rate: r_k = max(0, (L_k(t-1) - L_k(t)) / max(p_k, eps)).
       Additive irreducible entropy E_k cancels identically in L_k(t-1) - L_k(t).
    2. Normalize by max_j r_j + eps_scale so reward stays in [0, 1] across early
       high-slope and late low-slope training phases.
    """
    denom = np.maximum(weights, eps_weight)
    rate = np.maximum(observed_progress / denom, 0.0)
    scale = max(float(np.max(rate)), eps_scale)
    return np.clip(rate / scale, 0.0, 1.0)


class CurriculumPolicy(ABC):
    name: str

    @abstractmethod
    def reset(self, K: int, init_losses: np.ndarray) -> None:
        ...

    @abstractmethod
    def select_weights(self, step: int) -> np.ndarray:
        ...

    @abstractmethod
    def update(self, fb: StepFeedback) -> None:
        ...


class StaticMixturePolicy(CurriculumPolicy):
    """Fixed static domain mixture (Uniform, Early RegMix, or Oracle RegMix)."""

    def __init__(self, name: str, weights: np.ndarray) -> None:
        self.name = name
        w = np.asarray(weights, dtype=np.float64)
        self._weights = w / float(np.sum(w))

    def reset(self, K: int, init_losses: np.ndarray) -> None:
        if self._weights.shape != (K,):
            raise ValueError(f"Weight shape {self._weights.shape} != ({K},)")

    def select_weights(self, step: int) -> np.ndarray:
        return self._weights.copy()

    def update(self, fb: StepFeedback) -> None:
        pass


class LearnProgressEXP3Floor(CurriculumPolicy):
    """Novel Algorithm 1: Discounted EXP3 on Reducible Learning Progress + Floor.

    Tracks scale-normalized per-unit-compute reducible learning progress:
        r_tilde_k(t) = clip(max(0, (L_k(t-1) - L_k(t)) / p_{t,k}) / scale_t, 0, 1)
    Updates discounted log-scores:
        S_k(t) = gamma * S_k(t-1) + eta * r_tilde_k(t)
    Projects softmax(S(t)) onto the floored simplex p_k >= p_min.
    """

    def __init__(
        self,
        name: str = "LearnProgress-EXP3-Floor",
        gamma: float = 0.90,
        eta: float = 0.75,
        p_min: float = 0.045,
        ema_alpha: float = 0.35,
    ) -> None:
        self.name = name
        self.gamma = gamma
        self.eta = eta
        self.p_min = p_min
        self.ema_alpha = ema_alpha
        self.K = 0
        self.scores = np.zeros(0, dtype=np.float64)
        self.ema_rate = np.zeros(0, dtype=np.float64)

    def reset(self, K: int, init_losses: np.ndarray) -> None:
        self.K = K
        self.scores = np.zeros(K, dtype=np.float64)
        self.ema_rate = np.zeros(K, dtype=np.float64)

    def select_weights(self, step: int) -> np.ndarray:
        q = softmax(self.scores)
        if self.p_min > 0.0:
            return apply_uniform_floor(q, self.p_min)
        return q

    def update(self, fb: StepFeedback) -> None:
        denom = np.maximum(fb.weights, 1e-4)
        raw_rate = fb.observed_progress / denom
        # EMA smoothing suppresses observation noise without losing additive-E invariance
        self.ema_rate = (1.0 - self.ema_alpha) * self.ema_rate + self.ema_alpha * raw_rate
        pos_rate = np.maximum(self.ema_rate, 0.0)
        scale = max(float(np.max(pos_rate)), 1e-4)
        r_norm = np.clip(pos_rate / scale, 0.0, 1.0)
        self.scores = self.gamma * self.scores + self.eta * r_norm


class ProgressDUCBAdaptiveFloor(CurriculumPolicy):
    """Novel Algorithm 2: Discounted-UCB on Reducible Progress + Adaptive Floor.

    Maintains discounted empirical normalized progress and pseudo-counts:
        X_k(t) = gamma * X_k(t-1) + p_{t,k} * r_tilde_k(t)
        N_k(t) = gamma * N_k(t-1) + p_{t,k}
        UCB_k(t) = X_k(t) / (N_k(t) + eps) + c_ucb * sqrt(ln(N_tot + e) / (N_k(t) + eps))
    Applies anti-forgetting floor p_min ONLY to domains whose cumulative realized
    reducible progress C_k(t) >= tau_learned; unlearned / noise domains receive
    only a tiny exploration probe p_probe << p_min.
    """

    def __init__(
        self,
        name: str = "Progress-D-UCB-AdaptiveFloor",
        gamma: float = 0.88,
        c_ucb: float = 0.08,
        beta_temp: float = 8.0,
        p_min: float = 0.045,
        p_probe: float = 0.004,
        tau_learned: float = 0.12,
        ema_alpha: float = 0.35,
    ) -> None:
        self.name = name
        self.gamma = gamma
        self.c_ucb = c_ucb
        self.beta_temp = beta_temp
        self.p_min = p_min
        self.p_probe = p_probe
        self.tau_learned = tau_learned
        self.ema_alpha = ema_alpha
        self.K = 0
        self.disc_reward = np.zeros(0, dtype=np.float64)
        self.disc_count = np.zeros(0, dtype=np.float64)
        self.cum_progress = np.zeros(0, dtype=np.float64)
        self.ema_rate = np.zeros(0, dtype=np.float64)

    def reset(self, K: int, init_losses: np.ndarray) -> None:
        self.K = K
        self.disc_reward = np.zeros(K, dtype=np.float64)
        self.disc_count = np.full(K, 1e-3, dtype=np.float64)
        self.cum_progress = np.zeros(K, dtype=np.float64)
        self.ema_rate = np.zeros(K, dtype=np.float64)

    def current_floors(self) -> np.ndarray:
        floors = np.where(
            self.cum_progress >= self.tau_learned,
            self.p_min,
            self.p_probe,
        )
        return floors.astype(np.float64)

    def select_weights(self, step: int) -> np.ndarray:
        if step < 3:
            return np.full(self.K, 1.0 / self.K, dtype=np.float64)
        n_tot = float(np.sum(self.disc_count))
        mean_prog = self.disc_reward / np.maximum(self.disc_count, 1e-6)
        bonus = self.c_ucb * np.sqrt(
            math.log(max(n_tot + math.e, math.e)) / np.maximum(self.disc_count, 1e-2)
        )
        ucb = mean_prog + bonus
        q = softmax(self.beta_temp * ucb)
        floors = self.current_floors()
        return apply_adaptive_floor(q, floors)

    def update(self, fb: StepFeedback) -> None:
        denom = np.maximum(fb.weights, 1e-4)
        raw_rate = fb.observed_progress / denom
        self.ema_rate = (1.0 - self.ema_alpha) * self.ema_rate + self.ema_alpha * raw_rate
        pos_rate = np.maximum(self.ema_rate, 0.0)
        scale = max(float(np.max(pos_rate)), 1e-4)
        r_norm = np.clip(pos_rate / scale, 0.0, 1.0)

        self.disc_reward = self.gamma * self.disc_reward + fb.weights * r_norm
        self.disc_count = self.gamma * self.disc_count + fb.weights
        # Cumulative realized progress (using EMA-smoothed delta to reject zero-mean noise)
        self.cum_progress += np.maximum(self.ema_rate * fb.weights, 0.0)


class RawLossGreedyBandit(CurriculumPolicy):
    """Dead End 1: Raw-loss-maximizing online bandit (no reference / progress).

    Scores each arm by raw loss L_k(t) = E_k + R_k(t), getting permanently
    trapped on high-entropy unlearnable noise domains.
    """

    def __init__(
        self,
        name: str = "RawLoss-EXP3-Trap",
        gamma: float = 0.90,
        eta: float = 0.75,
        p_min: float = 0.01,
    ) -> None:
        self.name = name
        self.gamma = gamma
        self.eta = eta
        self.p_min = p_min
        self.K = 0
        self.scores = np.zeros(0, dtype=np.float64)

    def reset(self, K: int, init_losses: np.ndarray) -> None:
        self.K = K
        self.scores = np.zeros(K, dtype=np.float64)

    def select_weights(self, step: int) -> np.ndarray:
        q = softmax(self.scores)
        return apply_uniform_floor(q, self.p_min)

    def update(self, fb: StepFeedback) -> None:
        self.scores = self.gamma * self.scores + self.eta * fb.observed_losses


def run_trajectory(
    env: NonStationaryCurriculumEnv,
    policy: CurriculumPolicy,
    steps: int = 500,
    seed: int = 42,
) -> TrajectoryResult:
    """Run a full deterministic training trajectory and collect all metrics."""
    init_obs = env.reset(seed=seed)
    policy.reset(env.K, init_obs)

    K = env.K
    eval_curve = np.zeros(steps + 1, dtype=np.float64)
    red_hist = np.zeros((steps + 1, K), dtype=np.float64)
    w_hist = np.zeros((steps, K), dtype=np.float64)

    eval_curve[0] = env.eval_reducible_loss()
    red_hist[0] = env.R.copy()

    min_R_seen = env.R.copy()
    max_forget_per_dom = np.zeros(K, dtype=np.float64)

    for t in range(steps):
        w = policy.select_weights(t)
        fb = env.step(w)
        policy.update(fb)

        w_hist[t] = fb.weights
        red_hist[t + 1] = fb.reducible_losses
        eval_curve[t + 1] = fb.eval_reducible_loss

        min_R_seen = np.minimum(min_R_seen, fb.reducible_losses)
        rebound = fb.reducible_losses - min_R_seen
        max_forget_per_dom = np.maximum(max_forget_per_dom, rebound)

    third = steps // 3
    phase_weights = {
        "early": np.mean(w_hist[:third], axis=0),
        "mid": np.mean(w_hist[third : 2 * third], axis=0),
        "late": np.mean(w_hist[2 * third :], axis=0),
    }

    noise_frac = float(np.mean(np.sum(w_hist[:, env.noise_indices], axis=1)))
    per_dom_forget = {
        env.domains[k].name: float(max_forget_per_dom[k])
        for k in range(K)
        if env.domains[k].is_learnable
    }
    final_red_by_dom = {
        env.domains[k].name: float(env.R[k])
        for k in range(K)
    }
    reasoning_loss = float(np.mean(env.R[env.reasoning_indices]))

    return TrajectoryResult(
        policy_name=policy.name,
        steps=steps,
        final_eval_reducible_loss=env.eval_reducible_loss(),
        final_eval_total_loss=env.eval_total_loss(),
        final_reasoning_reducible_loss=reasoning_loss,
        max_forgetting_nats=max(per_dom_forget.values()),
        per_domain_forgetting=per_dom_forget,
        noise_compute_fraction=noise_frac,
        phase_weights=phase_weights,
        eval_loss_curve=eval_curve,
        reducible_history=red_hist,
        weight_history=w_hist,
        final_reducible_by_domain=final_red_by_dom,
    )


def fit_static_regmix_weights(
    env_factory,
    horizon: int,
    seed: int = 42,
    n_iters: int = 120,
) -> np.ndarray:
    """Find best fixed static simplex mixture over `horizon` steps via fast search."""
    env0 = env_factory()
    domains = env0.domains
    K = env0.K
    p_crit = env0.p_crit
    rng = np.random.default_rng(seed)

    best_w = np.array([1.0 if d.is_learnable else 0.002 for d in domains], dtype=np.float64)
    best_w /= float(np.sum(best_w))
    best_val = fast_static_eval(domains, best_w, steps=horizon, p_crit=p_crit)

    for it in range(n_iters):
        scale = 0.25 * (0.965 ** it)
        cand = best_w + rng.normal(0.0, scale, size=K)
        cand = np.maximum(cand, 0.001)
        cand /= float(np.sum(cand))
        val = fast_static_eval(domains, cand, steps=horizon, p_crit=p_crit)
        if val < best_val:
            best_val = val
            best_w = cand

    return best_w


def compute_equivalent_steps_speedup(
    baseline_env_factory,
    baseline_policy: CurriculumPolicy,
    target_loss: float,
    candidate_steps: int,
    max_baseline_steps: int = 2400,
    seed: int = 42,
) -> float:
    """Compute how many steps `baseline_policy` needs to reach `target_loss`,
    divided by `candidate_steps` (effective compute / FLOP speedup).
    """
    env = baseline_env_factory()
    init_obs = env.reset(seed=seed)
    baseline_policy.reset(env.K, init_obs)
    prev_loss = env.eval_reducible_loss()
    if prev_loss <= target_loss:
        return 0.0

    for t in range(1, max_baseline_steps + 1):
        w = baseline_policy.select_weights(t - 1)
        fb = env.step(w)
        baseline_policy.update(fb)
        cur_loss = fb.eval_reducible_loss
        if cur_loss <= target_loss:
            frac = (prev_loss - target_loss) / max(prev_loss - cur_loss, 1e-12)
            exact_t = (t - 1) + frac
            return float(exact_t / candidate_steps)
        prev_loss = cur_loss

    return float(max_baseline_steps / candidate_steps)
