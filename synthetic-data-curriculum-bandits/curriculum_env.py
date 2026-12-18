"""Non-stationary multi-domain LLM training dynamics simulator.

Models K=6 domain curriculum trajectories across early syntax/world-knowledge,
mid-training code/algorithms, late-stage math/long-context reasoning, and an
unlearnable high-entropy noisy distractor domain.

Includes two environments:
1. `NonStationaryCurriculumEnv`: Smooth prerequisite-gated 3-phase curriculum
   (early foundation -> mid code -> late math/long-context) + noise trap +
   catastrophic forgetting below p_crit.
2. `PhaseShiftCurriculumEnv`: Abrupt mid-training synthetic curriculum unlock
   at `shift_step` (tests non-stationary adaptation lag vs stationary inertia).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class DomainSpec:
    name: str
    irreducible_entropy: float   # E_k (nats)
    initial_reducible: float     # R_{k,0} (nats)
    learn_rate: float            # Base learning rate eta_k
    power_alpha: float           # Saturation exponent (>1 => faster slowdown near 0)
    prereq_indices: Tuple[int, ...]
    prereq_thresholds: Tuple[float, ...]  # Required mastery (1 - R_j / R_{j,0})
    prereq_steepness: float      # Sigmoid steepness for phase unlock
    prereq_floor: float          # Residual learning rate before unlock
    forget_rate: float           # Catastrophic forgetting rate when p_k < p_crit
    is_learnable: bool           # False for unlearnable noisy distractor


def default_domains() -> List[DomainSpec]:
    """Six-domain curriculum landscape with 3 training phases + 1 noise trap."""
    return [
        DomainSpec(
            name="web_syntax",
            irreducible_entropy=1.10,
            initial_reducible=2.60,
            learn_rate=0.068,
            power_alpha=1.35,
            prereq_indices=(),
            prereq_thresholds=(),
            prereq_steepness=0.0,
            prereq_floor=1.0,
            forget_rate=0.018,
            is_learnable=True,
        ),
        DomainSpec(
            name="world_knowledge",
            irreducible_entropy=1.35,
            initial_reducible=2.40,
            learn_rate=0.056,
            power_alpha=1.30,
            prereq_indices=(0,),
            prereq_thresholds=(0.45,),
            prereq_steepness=12.0,
            prereq_floor=0.20,
            forget_rate=0.016,
            is_learnable=True,
        ),
        DomainSpec(
            name="code_algo",
            irreducible_entropy=0.95,
            initial_reducible=2.40,
            learn_rate=0.050,
            power_alpha=1.20,
            prereq_indices=(0, 1),
            prereq_thresholds=(0.60, 0.45),
            prereq_steepness=14.0,
            prereq_floor=0.04,
            forget_rate=0.014,
            is_learnable=True,
        ),
        DomainSpec(
            name="math_reasoning",
            irreducible_entropy=0.85,
            initial_reducible=2.50,
            learn_rate=0.048,
            power_alpha=1.15,
            prereq_indices=(0, 2),
            prereq_thresholds=(0.70, 0.50),
            prereq_steepness=16.0,
            prereq_floor=0.01,
            forget_rate=0.012,
            is_learnable=True,
        ),
        DomainSpec(
            name="long_context",
            irreducible_entropy=1.25,
            initial_reducible=2.40,
            learn_rate=0.046,
            power_alpha=1.15,
            prereq_indices=(1, 2),
            prereq_thresholds=(0.65, 0.55),
            prereq_steepness=16.0,
            prereq_floor=0.01,
            forget_rate=0.012,
            is_learnable=True,
        ),
        DomainSpec(
            name="noisy_distractor",
            irreducible_entropy=3.80,
            initial_reducible=0.015,
            learn_rate=0.0015,
            power_alpha=1.50,
            prereq_indices=(),
            prereq_thresholds=(),
            prereq_steepness=0.0,
            prereq_floor=1.0,
            forget_rate=0.0,
            is_learnable=False,
        ),
    ]


@dataclass
class StepFeedback:
    step: int
    weights: np.ndarray              # p_t (K,)
    losses: np.ndarray               # L_k(t) = E_k + R_k(t)
    reducible_losses: np.ndarray     # R_k(t)
    observed_losses: np.ndarray      # L_k(t) + small obs noise (if enabled)
    reducible_progress: np.ndarray   # R_k(t-1) - R_k(t) (exact noiseless delta)
    observed_progress: np.ndarray    # L_obs(t-1) - L_obs(t)
    forgetting_drift: np.ndarray     # Delta R_forget(t) >= 0
    eval_reducible_loss: float       # Mean R_k(t) across learnable domains


@dataclass
class TrajectoryResult:
    policy_name: str
    steps: int
    final_eval_reducible_loss: float
    final_eval_total_loss: float
    final_reasoning_reducible_loss: float  # Mean of math_reasoning + long_context
    max_forgetting_nats: float
    per_domain_forgetting: Dict[str, float]
    noise_compute_fraction: float
    phase_weights: Dict[str, np.ndarray]   # early / mid / late mean weights
    eval_loss_curve: np.ndarray            # (T+1,)
    reducible_history: np.ndarray          # (T+1, K)
    weight_history: np.ndarray             # (T, K)
    final_reducible_by_domain: Dict[str, float]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class NonStationaryCurriculumEnv:
    """Deterministic multi-domain training dynamics environment."""

    def __init__(
        self,
        domains: Optional[List[DomainSpec]] = None,
        p_crit: float = 0.04,
        obs_noise_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.domains = domains if domains is not None else default_domains()
        self.K = len(self.domains)
        self.p_crit = p_crit
        self.obs_noise_std = obs_noise_std
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.E = np.array([d.irreducible_entropy for d in self.domains], dtype=np.float64)
        self.R0 = np.array([d.initial_reducible for d in self.domains], dtype=np.float64)
        self.learnable_mask = np.array([d.is_learnable for d in self.domains], dtype=bool)
        self.reasoning_indices = [
            i for i, d in enumerate(self.domains)
            if d.name in ("math_reasoning", "long_context")
        ]
        self.noise_indices = [i for i, d in enumerate(self.domains) if not d.is_learnable]

        self.R = self.R0.copy()
        self.t = 0
        self._last_obs_losses = self.E + self.R

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = np.random.default_rng(self.seed)
        self.R = self.R0.copy()
        self.t = 0
        self._last_obs_losses = self._observe_losses()
        return self._last_obs_losses.copy()

    def _observe_losses(self) -> np.ndarray:
        true_losses = self.E + self.R
        if self.obs_noise_std <= 0.0:
            return true_losses.copy()
        return true_losses + self.rng.normal(0.0, self.obs_noise_std, size=self.K)

    def readiness_gates(self, R: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute prerequisite readiness gate g_k(R) in [prereq_floor, 1.0]."""
        R_cur = self.R if R is None else R
        gates = np.ones(self.K, dtype=np.float64)
        for k, d in enumerate(self.domains):
            if not d.prereq_indices:
                gates[k] = 1.0
                continue
            prod = 1.0
            for idx, thresh in zip(d.prereq_indices, d.prereq_thresholds):
                mastery = 1.0 - (R_cur[idx] / max(self.R0[idx], 1e-12))
                prod *= _sigmoid(d.prereq_steepness * (mastery - thresh))
            gates[k] = d.prereq_floor + (1.0 - d.prereq_floor) * prod
        return gates

    def marginal_progress_rates(self, R: Optional[np.ndarray] = None) -> np.ndarray:
        """Exact instantaneous reducible progress per unit weight: -dR_k / dp_k."""
        R_cur = self.R if R is None else R
        gates = self.readiness_gates(R_cur)
        rates = np.zeros(self.K, dtype=np.float64)
        for k, d in enumerate(self.domains):
            rates[k] = d.learn_rate * gates[k] * (max(R_cur[k], 0.0) ** d.power_alpha)
        return rates

    def eval_reducible_loss(self) -> float:
        return float(np.mean(self.R[self.learnable_mask]))

    def eval_total_loss(self) -> float:
        return float(np.mean((self.E + self.R)[self.learnable_mask]))

    def step(self, weights: np.ndarray) -> StepFeedback:
        """Advance training by one curriculum round with domain mixture `weights`."""
        p = np.asarray(weights, dtype=np.float64)
        if p.shape != (self.K,):
            raise ValueError(f"Expected weights of shape ({self.K},), got {p.shape}")
        if np.any(p < -1e-12):
            raise ValueError(f"Negative weights detected: {p}")
        p = np.maximum(p, 0.0)
        total = float(np.sum(p))
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1.0, got {total}")
        p = p / total

        R_prev = self.R.copy()
        obs_prev = self._last_obs_losses.copy()
        gates = self.readiness_gates(R_prev)

        R_next = np.zeros(self.K, dtype=np.float64)
        forget_drift = np.zeros(self.K, dtype=np.float64)

        for k, d in enumerate(self.domains):
            learn_delta = d.learn_rate * gates[k] * p[k] * (max(R_prev[k], 0.0) ** d.power_alpha)
            learn_delta = min(learn_delta, R_prev[k])

            if d.forget_rate > 0.0 and p[k] < self.p_crit:
                deficit = 1.0 - (p[k] / self.p_crit)
                learned_amount = max(0.0, d.initial_reducible - R_prev[k])
                drift = d.forget_rate * (deficit * deficit) * learned_amount
            else:
                drift = 0.0

            forget_drift[k] = drift
            R_next[k] = min(d.initial_reducible, max(0.0, R_prev[k] - learn_delta + drift))

        self.R = R_next
        self.t += 1
        obs_cur = self._observe_losses()
        self._last_obs_losses = obs_cur

        return StepFeedback(
            step=self.t,
            weights=p.copy(),
            losses=(self.E + self.R).copy(),
            reducible_losses=self.R.copy(),
            observed_losses=obs_cur.copy(),
            reducible_progress=(R_prev - self.R).copy(),
            observed_progress=(obs_prev - obs_cur).copy(),
            forgetting_drift=forget_drift,
            eval_reducible_loss=self.eval_reducible_loss(),
        )


class PhaseShiftCurriculumEnv(NonStationaryCurriculumEnv):
    """Abrupt mid-training phase-shift / synthetic reasoning unlock environment.

    Phase 1 (t < shift_step): web_syntax, world_knowledge, and code_algo learn
    while math_reasoning and long_context are locked (gate = 0).
    Phase 2 (t >= shift_step): synthetic reasoning curriculum unlocks math_reasoning
    and long_context at full slope (gate = 1).
    """

    def __init__(
        self,
        shift_step: int = 220,
        p_crit: float = 0.04,
        obs_noise_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        domains = [
            DomainSpec("web_syntax",       1.10, 2.60, 0.040, 1.15, (), (), 0.0, 1.0, 0.015, True),
            DomainSpec("world_knowledge",  1.35, 2.40, 0.036, 1.15, (), (), 0.0, 1.0, 0.014, True),
            DomainSpec("code_algo",        0.95, 2.20, 0.032, 1.15, (), (), 0.0, 1.0, 0.012, True),
            DomainSpec("math_reasoning",   0.85, 2.60, 0.055, 1.10, (), (), 0.0, 1.0, 0.010, True),
            DomainSpec("long_context",     1.25, 2.50, 0.052, 1.10, (), (), 0.0, 1.0, 0.010, True),
            DomainSpec("noisy_distractor", 3.80, 0.015,0.0015,1.50, (), (), 0.0, 1.0, 0.0,   False),
        ]
        super().__init__(domains=domains, p_crit=p_crit, obs_noise_std=obs_noise_std, seed=seed)
        self.shift_step = shift_step

    def readiness_gates(self, R: Optional[np.ndarray] = None) -> np.ndarray:
        gates = np.ones(self.K, dtype=np.float64)
        if self.t < self.shift_step:
            gates[3] = 0.0
            gates[4] = 0.0
        return gates


def fast_static_eval(
    domains: List[DomainSpec],
    weights: np.ndarray,
    steps: int,
    p_crit: float = 0.04,
) -> float:
    """Fast noiseless rollout for static mixture optimization (RegMix fitting)."""
    R0 = [d.initial_reducible for d in domains]
    R = list(R0)
    p = [float(x) for x in weights]
    s = sum(p)
    p = [x / s for x in p]

    for _ in range(steps):
        R_prev = list(R)
        for k, d in enumerate(domains):
            if not d.prereq_indices:
                g = 1.0
            else:
                prod = 1.0
                for idx, thresh in zip(d.prereq_indices, d.prereq_thresholds):
                    mastery = 1.0 - (R_prev[idx] / R0[idx])
                    prod *= _sigmoid(d.prereq_steepness * (mastery - thresh))
                g = d.prereq_floor + (1.0 - d.prereq_floor) * prod
            learn_delta = d.learn_rate * g * p[k] * (max(R_prev[k], 0.0) ** d.power_alpha)
            if learn_delta > R_prev[k]:
                learn_delta = R_prev[k]
            if d.forget_rate > 0.0 and p[k] < p_crit:
                deficit = 1.0 - (p[k] / p_crit)
                drift = d.forget_rate * deficit * deficit * max(0.0, R0[k] - R_prev[k])
            else:
                drift = 0.0
            val = R_prev[k] - learn_delta + drift
            R[k] = R0[k] if val > R0[k] else (0.0 if val < 0.0 else val)

    learnable = [R[k] for k, d in enumerate(domains) if d.is_learnable]
    return sum(learnable) / len(learnable)


def simulate_real_anchor_variance(
    generations: int = 20,
    rho: float = 0.891,
    alpha_real: float = 0.25,
    v0: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Exact variance recursion V_{g+1} = alpha_real * v0 + (1 - alpha_real) * rho * V_g.

    Returns (variance_trajectory_len_G+1, steady_state_floor).
    """
    traj = np.zeros(generations + 1, dtype=np.float64)
    traj[0] = v0
    for g in range(generations):
        traj[g + 1] = alpha_real * v0 + (1.0 - alpha_real) * rho * traj[g]
    denom = 1.0 - (1.0 - alpha_real) * rho
    floor = (alpha_real * v0 / denom) if alpha_real > 0.0 else 0.0
    return traj, float(floor)
