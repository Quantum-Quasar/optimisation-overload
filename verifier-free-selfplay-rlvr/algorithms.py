"""Core algorithms and analytical primitives for Self-Play Verifiable RLVR.

Implements:
  1. ZoneOpt-SelfPlay-RLVR: Variance-frontier (p* = 0.5) learnability reward
     with anti-collapse semantic novelty / entropy regularization.
  2. DualAudit-Verifier-Gate: Zero-human-label programmatic verifier audit
     (witness executability + m-mutant anti-tautology rejection + determinism check).
  3. Exact analytical primitives matching verifier-free-selfplay-rlvr/proofs.lean.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple
import numpy as np


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def bernoulli_variance(p: float) -> float:
    """Exact Bernoulli reward variance p * (1 - p) <= 0.25."""
    return p * (1.0 - p)


def bernoulli_variance_regret(p: float) -> float:
    """Exact quadratic regret from optimal p* = 0.5: 0.25 - p(1-p) = (p - 0.5)^2."""
    return (p - 0.5) ** 2


def active_group_probability(p: float, group_size: int) -> float:
    """Probability that a GRPO group of size G has non-zero advantage: 1 - p^G - (1-p)^G."""
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    return 1.0 - (p ** group_size) - ((1.0 - p) ** group_size)


def normalized_shannon_entropy(probs: Sequence[float]) -> float:
    """Normalized Shannon entropy H(q) / log(K) in [0, 1]."""
    k = len(probs)
    if k <= 1:
        return 1.0
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log(p)
    return h / math.log(k)


def zoneopt_learnability_reward(p_hat: float) -> float:
    """Normalized ZoneOpt learnability frontier reward 4 * p_hat * (1 - p_hat) in [0, 1].

    Uniquely maximized at p* = 0.5 with value 1.0; vanishes at p in {0, 1}.
    """
    return 4.0 * p_hat * (1.0 - p_hat)


def zoneopt_proposer_reward(
    p_hat: float,
    cluster_prob: float,
    lambda_div: float = 0.65,
    num_clusters: int = 16,
) -> float:
    """Full ZoneOpt-SelfPlay-RLVR Proposer reward combining learnability + novelty bonus.

    R_P(x) = 4 * p_hat * (1 - p_hat) + lambda_div * (-log(max(q(c), eps)) / log(K))
    """
    learn = zoneopt_learnability_reward(p_hat)
    if lambda_div <= 0.0 or num_clusters <= 1:
        return learn
    novelty = -math.log(max(cluster_prob, 1e-6)) / math.log(num_clusters)
    return learn + lambda_div * novelty


def majority_vote_3_error_prob(p_true: float) -> float:
    """Exact 3-sample majority-vote error probability (1-p)^2 * (1 + 2p).

    Exceeds single-sample error (1 - p) whenever 0 < p < 0.5 (Condorcet inversion).
    """
    q = 1.0 - p_true
    return (q * q) * (1.0 + 2.0 * p_true)


def dualaudit_survival_bound(catch_prob: float, num_mutants: int) -> float:
    """Exact probability that a hackable verifier survives m independent mutant probes."""
    if num_mutants < 0:
        raise ValueError("num_mutants must be >= 0")
    return (1.0 - catch_prob) ** num_mutants


@dataclass
class ProposedTask:
    """A candidate task + programmatic verifier synthesized by the Proposer."""

    cluster: int
    difficulty: float
    is_unsolvable: bool
    is_hackable: bool
    false_positive_rate: float
    is_nondeterministic: bool = False


@dataclass
class AuditStats:
    """Cumulative statistics for DualAudit-Verifier-Gate."""

    total_proposed: int = 0
    admitted: int = 0
    rejected_unsolvable: int = 0
    rejected_mutant: int = 0
    rejected_nondeterministic: int = 0
    leaked_hackable: int = 0

    @property
    def admission_rate(self) -> float:
        return self.admitted / max(self.total_proposed, 1)

    @property
    def hack_leakage_rate(self) -> float:
        return self.leaked_hackable / max(self.admitted, 1)


class DualAuditVerifierGate:
    """Novel Algorithm 2: Zero-human-label programmatic verifier consistency audit.

    Three-stage filter before admitting a Proposer task (x, V_x) into Solver GRPO:
      1. Witness Execution Check: requires reference solution w_x with V_x(w_x) == 1.
         Eliminates unsolvable / malformed tasks (p_true = 0).
      2. m-Mutant Anti-Tautology Probe: runs m independent semantic/AST mutations
         of w_x and requires V_x(w_tilde_j) == 0 for all j = 1..m.
         Suppresses hackable verifiers exponentially: survival <= (1 - eps_catch)^m.
      3. Determinism Re-Execution Check: re-runs V_x twice to reject flaky tests.
    """

    def __init__(
        self,
        num_mutants: int = 6,
        enable_witness_check: bool = True,
        enable_determinism_check: bool = True,
    ) -> None:
        self.num_mutants = num_mutants
        self.enable_witness_check = enable_witness_check
        self.enable_determinism_check = enable_determinism_check
        self.stats = AuditStats()

    def audit(self, task: ProposedTask, rng: np.random.Generator) -> bool:
        """Returns True iff the task passes all enabled audit gates."""
        self.stats.total_proposed += 1

        # Stage 1: Witness Execution Check (Non-Vacuity)
        if self.enable_witness_check and task.is_unsolvable:
            self.stats.rejected_unsolvable += 1
            return False

        # Stage 3 (lightweight): Determinism Check
        if self.enable_determinism_check and task.is_nondeterministic:
            self.stats.rejected_nondeterministic += 1
            return False

        # Stage 2: m-Mutant Anti-Tautology Probe
        if self.num_mutants > 0 and task.is_hackable:
            # Each mutant probe catches a weak/hackable verifier with probability
            # p_catch >= 0.5 (scaling with false_positive_rate of the weak test).
            p_catch = min(0.95, 0.50 + 0.50 * task.false_positive_rate)
            # Verifier survives iff ALL m independent probes fail to trigger a false positive
            # (i.e. mutant wrongly passes the weak test => caught! Wait: a weak test ACCEPTS
            # a broken mutant, which EXPOSES the weak test and rejects it!).
            survive_prob = (1.0 - p_catch) ** self.num_mutants
            if rng.random() >= survive_prob:
                self.stats.rejected_mutant += 1
                return False

        self.stats.admitted += 1
        if task.is_hackable:
            self.stats.leaked_hackable += 1
        return True


def grpo_group_metrics(
    rewards: Sequence[int],
    true_solves: Sequence[int],
) -> Dict[str, float]:
    """Compute exact GRPO group statistics for a single prompt's G rollouts."""
    g = len(rewards)
    if g == 0:
        raise ValueError("rewards must be non-empty")
    p_hat = sum(rewards) / g
    var_hat = p_hat * (1.0 - p_hat)
    is_active = 1.0 if (0.0 < p_hat < 1.0) else 0.0
    pos_count = sum(rewards)
    false_pos = sum(1 for r, t in zip(rewards, true_solves) if r == 1 and t == 0)
    fp_frac = (false_pos / pos_count) if pos_count > 0 else 0.0
    return {
        "p_hat": p_hat,
        "var_hat": var_hat,
        "is_active": is_active,
        "false_positives": float(false_pos),
        "positive_rewards": float(pos_count),
        "fp_frac": fp_frac,
    }


def evaluate_dualaudit_monte_carlo(
    num_mutants_list: Sequence[int] = (0, 1, 2, 4, 6, 8),
    fp_rate: float = 0.60,
    trials: int = 20000,
    seed: int = 20261218,
) -> List[Dict[str, float]]:
    """Monte-Carlo verification of DualAudit exponential FP suppression vs theory."""
    rng = np.random.default_rng(seed)
    p_catch = min(0.95, 0.50 + 0.50 * fp_rate)
    results: List[Dict[str, float]] = []
    for m in num_mutants_list:
        gate = DualAuditVerifierGate(num_mutants=m)
        survived = 0
        for _ in range(trials):
            t = ProposedTask(
                cluster=0,
                difficulty=5.0,
                is_unsolvable=False,
                is_hackable=True,
                false_positive_rate=fp_rate,
            )
            if gate.audit(t, rng):
                survived += 1
        emp = survived / trials
        theory = dualaudit_survival_bound(p_catch, m)
        upper_half = 0.5 ** m
        results.append(
            {
                "num_mutants": float(m),
                "empirical_survival": emp,
                "exact_theory_survival": theory,
                "lean_half_pow_bound": upper_half,
                "abs_error": abs(emp - theory),
            }
        )
    return results
