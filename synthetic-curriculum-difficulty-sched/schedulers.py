"""Curriculum schedulers for RLVR / GRPO post-training.

Implements:
  1. `UniformRandomScheduler`: Uniform random prompt sampling (fixed G).
  2. `StaticBucketScheduler`: Frozen initial-difficulty bucket targeting p_0 ~ 0.5 (fixed G).
  3. `HardestFirstScheduler`: Always selects hardest prompts (collapses to p=0 cliff).
  4. `VarMaxOnlineCurrScheduler` (Novel): Hierarchical discounted Beta-Bernoulli
     Thompson/UCB difficulty tracker targeting the maximum-variance frontier
     p(x) ~ 0.5, paired with dynamic group-size G(p) allocation and anti-forgetting
     anchor replay.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np

from environment import RLVREnvironment


class BaseScheduler(ABC):
    """Abstract base class for RLVR prompt/group-size schedulers."""

    def __init__(self, env: RLVREnvironment, seed: int = 123) -> None:
        self.env = env
        self.num_prompts = len(env.prompts)
        self.budget = env.cfg.rollout_budget_per_step
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def select_batch(self) -> List[Tuple[int, int]]:
        """Return list of `(prompt_id, group_size)` totaling <= rollout_budget_per_step."""

    def observe(self, outcomes: List[Tuple[int, int, int]]) -> None:
        """Update internal difficulty tracker from `(prompt_id, successes, group_size)`."""
        return None


class UniformRandomScheduler(BaseScheduler):
    """Baseline 1: Uniform random prompt sampling with fixed group size G."""

    def __init__(self, env: RLVREnvironment, group_size: int = 8, seed: int = 123) -> None:
        super().__init__(env, seed=seed)
        self.group_size = group_size

    def select_batch(self) -> List[Tuple[int, int]]:
        n_prompts = self.budget // self.group_size
        chosen = self.rng.choice(self.num_prompts, size=n_prompts, replace=False)
        return [(int(pid), self.group_size) for pid in chosen]


class StaticBucketScheduler(BaseScheduler):
    """Baseline 2: Static difficulty bucket frozen from initial t=0 pass probabilities."""

    def __init__(
        self,
        env: RLVREnvironment,
        group_size: int = 8,
        bucket_fraction: float = 0.25,
        seed: int = 123,
    ) -> None:
        super().__init__(env, seed=seed)
        self.group_size = group_size
        init_probs = env.true_pass_probs()
        init_vars = init_probs * (1.0 - init_probs)
        k = max(self.budget // self.group_size, int(round(self.num_prompts * bucket_fraction)))
        self.bucket = np.argsort(-init_vars)[:k]

    def select_batch(self) -> List[Tuple[int, int]]:
        n_prompts = self.budget // self.group_size
        chosen = self.rng.choice(self.bucket, size=n_prompts, replace=False)
        return [(int(pid), self.group_size) for pid in chosen]


class HardestFirstScheduler(BaseScheduler):
    """Baseline 3: Pure hardest-first sampling (always picks highest-difficulty prompts)."""

    def __init__(
        self,
        env: RLVREnvironment,
        group_size: int = 8,
        top_pool_fraction: float = 0.20,
        seed: int = 123,
    ) -> None:
        super().__init__(env, seed=seed)
        self.group_size = group_size
        k = max(self.budget // self.group_size, int(round(self.num_prompts * top_pool_fraction)))
        self.hard_pool = np.argsort(-env.difficulties)[:k]

    def select_batch(self) -> List[Tuple[int, int]]:
        n_prompts = self.budget // self.group_size
        chosen = self.rng.choice(self.hard_pool, size=n_prompts, replace=False)
        return [(int(pid), self.group_size) for pid in chosen]


def dynamic_group_size(p_hat: float) -> int:
    """Allocate group size G(p) to maximize active gradient signal per rollout.

    - Core max-variance frontier (0.30 <= p <= 0.70): G = 4 (P_active >= 75.0%,
      highest active gradient information per rollout: 2x as many frontier prompts
      per rollout budget as G = 8).
    - Mid-slope (0.16 <= p < 0.30 or 0.70 < p <= 0.84): G = 8 (P_active >= 75.2%).
    - Outer exploration edge (p < 0.16 or p > 0.84): G = 12 (boosts P_active to avoid
      all-0/all-1 collapse when probing newly reachable prompts).
    """
    if 0.30 <= p_hat <= 0.70:
        return 4
    if 0.16 <= p_hat <= 0.84:
        return 8
    return 12


class VarMaxOnlineCurrScheduler(BaseScheduler):
    """Novel `VarMax-OnlineCurr`: Hierarchical discounted Beta-Bernoulli Thompson/UCB
    tracker targeting p(x) ~ 0.5 + dynamic group-size G(p) + anti-forgetting anchor mix.

    Partitions prompts into `num_bins` online difficulty-strata bins (using coarse
    pre-training difficulty proxy) and tracks a discounted Beta-Bernoulli posterior
    per bin plus per-prompt refinement. Unlike naive per-prompt decay (which forgets
    observed dead zones back to p=0.5), bin-level posteriors are discounted only
    when updated, while a lightweight UCB exploration term probes adjacent harder bins
    as the model improves.
    """

    def __init__(
        self,
        env: RLVREnvironment,
        anchor_frac: float = 0.12,
        dynamic_group: bool = True,
        fixed_group_size: int = 8,
        num_bins: int = 16,
        bin_decay: float = 0.82,
        ucb_coef: float = 0.045,
        seed: int = 123,
    ) -> None:
        super().__init__(env, seed=seed)
        self.anchor_frac = anchor_frac
        self.dynamic_group = dynamic_group
        self.fixed_group_size = fixed_group_size
        self.num_bins = num_bins
        self.bin_decay = bin_decay
        self.ucb_coef = ucb_coef

        # Assign each prompt to a difficulty quantile bin (0 = easiest, num_bins-1 = hardest)
        order = np.argsort(env.difficulties)
        self.prompt_bin = np.zeros(self.num_prompts, dtype=np.int64)
        for rank, pid in enumerate(order):
            self.prompt_bin[pid] = min(num_bins - 1, (rank * num_bins) // self.num_prompts)
        self.bin_prompts: List[np.ndarray] = [
            np.where(self.prompt_bin == b)[0] for b in range(num_bins)
        ]

        # Discounted Beta-Bernoulli posteriors per difficulty bin
        # Weak monotone prior: easier bins start slightly higher, harder bins slightly lower
        self.bin_alpha = np.linspace(1.8, 0.4, num_bins, dtype=np.float64)
        self.bin_beta = np.linspace(0.4, 1.8, num_bins, dtype=np.float64)
        self.bin_pulls = np.zeros(num_bins, dtype=np.float64)

        # Tier-level posteriors to detect mastered tiers for anti-forgetting anchor replay
        self.tier_alpha = np.full(env.cfg.num_tiers, 1.0, dtype=np.float64)
        self.tier_beta = np.full(env.cfg.num_tiers, 1.0, dtype=np.float64)
        self.total_steps = 0

    def bin_posterior_means(self) -> np.ndarray:
        return self.bin_alpha / (self.bin_alpha + self.bin_beta)

    def select_batch(self) -> List[Tuple[int, int]]:
        self.total_steps += 1
        batch: List[Tuple[int, int]] = []
        used_pids = set()
        remaining = self.budget

        p_bin_mean = self.bin_posterior_means()
        tier_means = self.tier_alpha / (self.tier_alpha + self.tier_beta)

        # 1. Anti-forgetting anchor allocation on mastered earlier tiers
        anchor_budget = int(round(self.budget * self.anchor_frac))
        if anchor_budget >= 4:
            mastered_tiers = [
                t for t in range(self.env.cfg.num_tiers - 1) if tier_means[t] >= 0.65
            ]
            if mastered_tiers:
                anchor_g = 4 if self.dynamic_group else self.fixed_group_size
                per_tier_budget = max(anchor_g, anchor_budget // len(mastered_tiers))
                for t in mastered_tiers:
                    if remaining < anchor_g:
                        break
                    tier_pids = np.where(self.env.tiers == t)[0]
                    # Pick harder prompts inside the mastered tier for informative rehearsal
                    harder_order = tier_pids[np.argsort(-self.env.difficulties[tier_pids])]
                    top_half = harder_order[: max(4, len(harder_order) // 2)]
                    chosen = self.rng.choice(
                        top_half,
                        size=min(len(top_half), max(1, per_tier_budget // anchor_g)),
                        replace=False,
                    )
                    for pid in chosen:
                        if remaining < anchor_g:
                            break
                        pid_int = int(pid)
                        if pid_int not in used_pids:
                            batch.append((pid_int, anchor_g))
                            used_pids.add(pid_int)
                            remaining -= anchor_g

        # 2. Frontier allocation via Beta-Bernoulli Thompson + UCB variance targeting
        # Draw Thompson sample per bin and score by p*(1-p) + exploration bonus
        p_thompson = self.rng.beta(
            np.maximum(0.5, self.bin_alpha), np.maximum(0.5, self.bin_beta)
        )
        ucb_bonus = self.ucb_coef * np.sqrt(
            math.log(self.total_steps + 2.0) / (self.bin_pulls + 1.0)
        )
        bin_scores = p_thompson * (1.0 - p_thompson) + ucb_bonus

        # Allocate remaining rollouts proportionally to top-scoring frontier bins
        ranked_bins = np.argsort(-bin_scores)
        for b in ranked_bins:
            if remaining < 4:
                break
            b_int = int(b)
            g = (
                dynamic_group_size(float(p_bin_mean[b_int]))
                if self.dynamic_group
                else self.fixed_group_size
            )
            candidates = [int(p) for p in self.bin_prompts[b_int] if int(p) not in used_pids]
            if not candidates:
                continue
            self.rng.shuffle(candidates)
            # Cap prompts drawn from a single bin so we cover the frontier band smoothly
            max_from_bin = max(2, min(len(candidates), (self.budget // (2 * g)) + 1))
            for pid_int in candidates[:max_from_bin]:
                if remaining < g:
                    if self.dynamic_group and remaining >= 4:
                        g = remaining
                    else:
                        break
                batch.append((pid_int, g))
                used_pids.add(pid_int)
                remaining -= g

        return batch

    def observe(self, outcomes: List[Tuple[int, int, int]]) -> None:
        # Track which bins & tiers were observed this step; discount only observed bins
        bin_k = np.zeros(self.num_bins, dtype=np.float64)
        bin_g = np.zeros(self.num_bins, dtype=np.float64)
        tier_k = np.zeros(self.env.cfg.num_tiers, dtype=np.float64)
        tier_g = np.zeros(self.env.cfg.num_tiers, dtype=np.float64)

        for pid, k, g in outcomes:
            b = int(self.prompt_bin[pid])
            bin_k[b] += float(k)
            bin_g[b] += float(g)
            t = int(self.env.tiers[pid])
            tier_k[t] += float(k)
            tier_g[t] += float(g)

        for b in range(self.num_bins):
            if bin_g[b] > 0.0:
                self.bin_alpha[b] = 0.5 + self.bin_decay * (self.bin_alpha[b] - 0.5) + bin_k[b]
                self.bin_beta[b] = 0.5 + self.bin_decay * (self.bin_beta[b] - 0.5) + (bin_g[b] - bin_k[b])
                self.bin_pulls[b] += 1.0

        for t in range(self.env.cfg.num_tiers):
            if tier_g[t] > 0.0:
                self.tier_alpha[t] = 0.5 + 0.85 * (self.tier_alpha[t] - 0.5) + tier_k[t]
                self.tier_beta[t] = 0.5 + 0.85 * (self.tier_beta[t] - 0.5) + (tier_g[t] - tier_k[t])
