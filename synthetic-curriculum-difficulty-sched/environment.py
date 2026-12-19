"""IRT/Rasch multi-tier RLVR environment and exact GRPO variance analytics.

Models verifiable-reward RLVR / GRPO post-training over a pool of prompts
spanning four sequential difficulty tiers (Tiers 0..3). Each prompt `j` has:
  - intrinsic difficulty `d_j`
  - tier / skill domain `tier_j in {0, 1, 2, 3}`
  - effective policy skill `theta_eff(t, tier) = theta_shared(t) + retention[tier]`
  - true pass probability `p_t(j) = sigmoid(beta * (theta_eff(t, tier_j) - d_j))`

Under GRPO with group size `G`, drawing `G` binary rewards `r_i ~ Bernoulli(p)`
yields zero advantage variance whenever all `G` rollouts succeed (`k = G`) or
all fail (`k = 0`). The exact probability of a non-zero gradient group is:
    P_active(p, G) = 1 - p^G - (1 - p)^G
and the exact expected sample variance is:
    E[p_hat * (1 - p_hat)] = ((G - 1) / G) * p * (1 - p)
both uniquely maximized at p* = 0.5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def bernoulli_variance(p: float) -> float:
    """Exact Bernoulli variance p * (1 - p), uniquely maximized at p = 0.5 (0.25)."""
    return p * (1.0 - p)


def active_group_prob(p: float, group_size: int) -> float:
    """Exact probability that G Bernoulli(p) rollouts have non-zero advantage variance."""
    if group_size <= 1:
        return 0.0
    return 1.0 - (p ** group_size) - ((1.0 - p) ** group_size)


def expected_sample_variance(p: float, group_size: int) -> float:
    """Exact E[p_hat * (1 - p_hat)] for G i.i.d. Bernoulli(p) rollouts."""
    if group_size <= 1:
        return 0.0
    return ((group_size - 1.0) / float(group_size)) * p * (1.0 - p)


@dataclass(frozen=True)
class Prompt:
    """Single verifiable-reward RLVR prompt."""

    prompt_id: int
    tier: int
    difficulty: float


@dataclass(frozen=True)
class EnvConfig:
    """Configuration for the multi-tier IRT RLVR training environment."""

    num_prompts: int = 400
    num_tiers: int = 4
    tier_centers: Tuple[float, ...] = (-1.5, 0.5, 2.5, 4.5)
    tier_spread: float = 0.65
    irt_slope: float = 1.65
    init_theta_shared: float = -0.6
    learning_rate: float = 0.028
    forgetting_rate: float = 2.25
    retention_recovery_rate: float = 0.45
    max_forgetting_drop: float = 7.5
    rehearsal_shield_threshold: float = 0.03
    rollout_budget_per_step: int = 256
    num_steps: int = 160


class RLVREnvironment:
    """Closed-loop IRT RLVR / GRPO training environment with shared capability & forgetting."""

    def __init__(self, cfg: EnvConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.prompts: List[Prompt] = self._build_prompt_pool()
        self.difficulties = np.array([p.difficulty for p in self.prompts], dtype=np.float64)
        self.tiers = np.array([p.tier for p in self.prompts], dtype=np.int64)
        self.theta_shared: float = float(cfg.init_theta_shared)
        self.retention = np.zeros(cfg.num_tiers, dtype=np.float64)
        self.step_idx = 0

    def _build_prompt_pool(self) -> List[Prompt]:
        prompts: List[Prompt] = []
        per_tier = self.cfg.num_prompts // self.cfg.num_tiers
        pid = 0
        for tier in range(self.cfg.num_tiers):
            center = self.cfg.tier_centers[tier]
            diffs = self.rng.normal(loc=center, scale=self.cfg.tier_spread, size=per_tier)
            diffs = np.clip(diffs, center - 1.3, center + 1.3)
            for d in diffs:
                prompts.append(Prompt(prompt_id=pid, tier=tier, difficulty=float(d)))
                pid += 1
        return prompts

    def effective_theta(self) -> np.ndarray:
        """Per-tier effective skill `theta_shared + retention[tier]`."""
        return self.theta_shared + self.retention

    def true_pass_probs(self) -> np.ndarray:
        """Vector of true pass probabilities p_t(j) for all prompts."""
        eff = self.effective_theta()
        logits = self.cfg.irt_slope * (eff[self.tiers] - self.difficulties)
        pos = logits >= 0.0
        out = np.empty_like(logits)
        out[pos] = 1.0 / (1.0 + np.exp(-logits[pos]))
        ez = np.exp(logits[~pos])
        out[~pos] = ez / (1.0 + ez)
        return out

    def evaluate_metrics(self) -> Dict[str, float]:
        """Evaluate overall pass rate and per-tier pass rates."""
        probs = self.true_pass_probs()
        eff = self.effective_theta()
        metrics: Dict[str, float] = {
            "overall_pass_rate": float(np.mean(probs)),
            "mean_bernoulli_var": float(np.mean(probs * (1.0 - probs))),
            "theta_shared": float(self.theta_shared),
        }
        for t in range(self.cfg.num_tiers):
            mask = self.tiers == t
            metrics[f"tier_{t}_pass_rate"] = float(np.mean(probs[mask]))
            metrics[f"tier_{t}_theta"] = float(eff[t])
        return metrics

    def step(self, batch: List[Tuple[int, int]]) -> Dict[str, float]:
        """Execute one GRPO step on `batch = [(prompt_id, group_size), ...]`.

        Returns step statistics and per-prompt observed `(k, G)` outcomes.
        """
        total_rollouts = sum(g for _, g in batch)
        if total_rollouts > self.cfg.rollout_budget_per_step:
            raise ValueError(
                f"Batch rollouts {total_rollouts} exceed budget {self.cfg.rollout_budget_per_step}"
            )

        probs = self.true_pass_probs()
        tier_rollouts = np.zeros(self.cfg.num_tiers, dtype=np.float64)

        wasted_rollouts = 0
        active_groups = 0
        total_groups = len(batch)
        total_signal = 0.0
        outcomes: List[Tuple[int, int, int]] = []  # (prompt_id, successes, group_size)

        for pid, g in batch:
            p = float(probs[pid])
            k = int(self.rng.binomial(g, p))
            outcomes.append((pid, k, g))
            t = int(self.tiers[pid])
            tier_rollouts[t] += g

            if k == 0 or k == g:
                wasted_rollouts += g
            else:
                active_groups += 1
                p_hat = k / float(g)
                var_hat = p_hat * (1.0 - p_hat)
                total_signal += var_hat * math.sqrt(float(g))

        norm_factor = max(1.0, float(self.cfg.rollout_budget_per_step) / 16.0)
        delta_theta = self.cfg.learning_rate * (total_signal / norm_factor)
        self.theta_shared += delta_theta

        # Catastrophic forgetting vs. rehearsal retention on mastered earlier tiers:
        if delta_theta > 0.0:
            for t in range(self.cfg.num_tiers):
                rehearsal_frac = tier_rollouts[t] / max(1.0, float(total_rollouts))
                if rehearsal_frac >= self.cfg.rehearsal_shield_threshold:
                    self.retention[t] = min(
                        0.0,
                        self.retention[t] + self.cfg.retention_recovery_rate * delta_theta * 4.0,
                    )
                else:
                    if self.theta_shared > self.cfg.tier_centers[t] + 0.5:
                        shield = rehearsal_frac / self.cfg.rehearsal_shield_threshold
                        decay = self.cfg.forgetting_rate * delta_theta * (1.0 - shield)
                        self.retention[t] = max(
                            -self.cfg.max_forgetting_drop, self.retention[t] - decay
                        )

        self.step_idx += 1
        waste_rate = wasted_rollouts / max(1.0, float(total_rollouts))
        return {
            "total_rollouts": float(total_rollouts),
            "wasted_rollouts": float(wasted_rollouts),
            "active_rollouts": float(total_rollouts - wasted_rollouts),
            "zero_grad_waste_rate": float(waste_rate),
            "active_group_rate": float(active_groups / max(1, total_groups)),
            "outcomes": outcomes,
        }
