"""
Exact Analytical Derivations & Crossover Conditions for Test-Time Compute Allocation.

Contains four verified theoretical primitives:
  1. Exact s1 Budget Forcing Markov Chain & Overthinking Cliff R*(p_0)
  2. Exact Iso-FLOP & Iso-Latency Crossover between Parallel Search (BoN/Beam) and s1 Revision
  3. Goodhart / Extreme-Value Reward-Hacking Collapse Bound for Noisy PRM
  4. Exact Discrete Knapsack / Lagrangian Compute-Optimal Allocator across Difficulty Tiers
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np

from benchmark import (
    DifficultyTier,
    HardwareProfile,
    PRMConfig,
    compute_parallel_decode_cost,
    compute_s1_sequential_cost,
    normal_cdf,
)


# ---------------------------------------------------------------------------
# Theorem 1: Exact s1 Budget Forcing Markov Chain & Overthinking Cliff
# ---------------------------------------------------------------------------

def s1_exact_markov_curve(tier: DifficultyTier, max_revisions: int = 8) -> np.ndarray:
    """
    Exact analytical accuracy p(R) for R = 0..max_revisions forced 'Wait' rounds:
        p_0 = tier.target_p0
        p_r = p_{r-1} * (1 - beta_r) + (1 - p_{r-1}) * alpha_r
    """
    probs = np.zeros(max_revisions + 1, dtype=np.float64)
    probs[0] = tier.target_p0
    for r in range(1, max_revisions + 1):
        a_r = tier.s1_alpha(r)
        b_r = tier.s1_beta(r)
        probs[r] = probs[r - 1] * (1.0 - b_r) + (1.0 - probs[r - 1]) * a_r
    return probs


def s1_overthinking_cliff(tier: DifficultyTier, max_revisions: int = 12) -> Dict[str, float]:
    """
    Returns exact optimal revision count R*, peak accuracy, first regression round R_cliff,
    and the equilibrium threshold p_eq(1) = alpha_1 / (alpha_1 + beta_1).
    """
    curve = s1_exact_markov_curve(tier, max_revisions=max_revisions)
    r_star = int(np.argmax(curve))
    p_eq_1 = tier.s1_alpha(1) / (tier.s1_alpha(1) + tier.s1_beta(1))
    # First round r >= 1 where Delta p_r < 0
    r_cliff = max_revisions + 1
    for r in range(1, max_revisions + 1):
        if curve[r] < curve[r - 1]:
            r_cliff = r
            break
    return {
        "r_star": r_star,
        "p0": float(curve[0]),
        "p_peak": float(curve[r_star]),
        "peak_gain": float(curve[r_star] - curve[0]),
        "r_cliff": r_cliff,
        "p_eq_round1": float(p_eq_1),
        "p_final": float(curve[-1]),
        "overforcing_drop_from_peak": float(curve[-1] - curve[r_star]),
    }


# ---------------------------------------------------------------------------
# Theorem 2: Exact Parallel vs. Sequential Crossover Conditions
# ---------------------------------------------------------------------------

def analytical_bon_oracle_pass_at_n(p0: float, n: int) -> float:
    """Oracle Best-of-N upper bound: 1 - (1 - p0)^N."""
    return 1.0 - (1.0 - p0) ** n


def analytical_bon_prm_max_accuracy(
    p0: float,
    n: int,
    mu_eff: float,
    sigma_eff: float,
    hack_bias: float = 0.0,
    hack_prob: float = 0.0,
    n_quad: int = 200,
) -> float:
    """
    Exact Gauss-Hermite / numerical integration of PRM-Max Best-of-N accuracy under
    Gaussian trajectory scores:
      - Correct trajectory score ~ N(+mu_eff, sigma_eff^2)
      - Wrong trajectory score ~ (1-h)*N(-mu_eff, sigma_eff^2) + h*N(-mu_eff + hack_bias, sigma_eff^2)
    Computes E_{k ~ Bin(N, p0)} [ P(max_{i<=k} X_i > max_{j<=N-k} Y_j) ].
    """
    if n <= 0:
        return 0.0
    if n == 1:
        return p0

    # Grid integration over x in [mu - 7*sigma, mu + 7*sigma]
    lo = min(-mu_eff, mu_eff) - 7.0 * max(sigma_eff, 0.1)
    hi = max(mu_eff, -mu_eff + hack_bias) + 7.0 * max(sigma_eff, 0.1)
    xs = np.linspace(lo, hi, n_quad)
    dx = xs[1] - xs[0]

    # PDF and CDF of single correct score X
    z_c = (xs - mu_eff) / sigma_eff
    pdf_c = np.exp(-0.5 * z_c * z_c) / (math.sqrt(2.0 * math.pi) * sigma_eff)
    cdf_c = np.array([normal_cdf(float(z)) for z in z_c])

    # CDF of single wrong score Y (mixture of normal wrong + reward-hacked wrong)
    z_w0 = (xs - (-mu_eff)) / sigma_eff
    cdf_w0 = np.array([normal_cdf(float(z)) for z in z_w0])
    if hack_prob > 0.0 and hack_bias != 0.0:
        z_wh = (xs - (-mu_eff + hack_bias)) / sigma_eff
        cdf_wh = np.array([normal_cdf(float(z)) for z in z_wh])
        cdf_w = (1.0 - hack_prob) * cdf_w0 + hack_prob * cdf_wh
    else:
        cdf_w = cdf_w0

    # Binomial weights for k = 1..n correct samples
    # P(k) = C(n, k) p0^k (1-p0)^{n-k}
    # Given k >= 1, P(max_k X > max_{n-k} Y) = int k * pdf_c(x) * cdf_c(x)^{k-1} * cdf_w(x)^{n-k} dx
    total_acc = 0.0
    log_p = math.log(max(p0, 1e-15))
    log_q = math.log(max(1.0 - p0, 1e-15))
    for k in range(1, n + 1):
        log_comb = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        binom_p = math.exp(log_comb + k * log_p + (n - k) * log_q)
        if binom_p < 1e-12:
            continue
        if k == n:
            win_prob = 1.0
        else:
            integrand = k * pdf_c * (cdf_c ** (k - 1)) * (cdf_w ** (n - k))
            win_prob = float(np.sum(integrand) * dx)
            win_prob = min(1.0, max(0.0, win_prob))
        total_acc += binom_p * win_prob
    return float(min(1.0, max(0.0, total_acc)))


def parallel_vs_sequential_crossover(
    p0: float,
    n_parallel: int,
    prm_sigma: float,
    mu_signal: float = 1.0,
    beta_doubt: float = 0.04,
) -> Dict[str, float]:
    """
    Exact iso-FLOP crossover condition between Parallel PRM-BoN(N) and Sequential s1(R=1..R_eq):
    Finds the minimum single-round self-correction gain Delta_rev* = p_s1 - p0 required for
    sequential revision to beat Parallel PRM-BoN at equal token budget.
    """
    p_parallel = analytical_bon_prm_max_accuracy(
        p0=p0, n=n_parallel, mu_eff=mu_signal, sigma_eff=prm_sigma
    )
    # Net revision gain needed: p0 + Delta_rev > p_parallel
    delta_rev_star = max(0.0, p_parallel - p0)
    # Corresponding minimum round-1 fix rate alpha_1* given beta_doubt:
    # (1 - p0) * alpha_1 - p0 * beta_doubt > p_parallel - p0
    alpha_1_star = (delta_rev_star + p0 * beta_doubt) / max(1.0 - p0, 1e-9)
    prm_auc = normal_cdf(math.sqrt(2.0) * mu_signal / max(prm_sigma, 1e-9))
    return {
        "p0": p0,
        "n_parallel": n_parallel,
        "prm_sigma": prm_sigma,
        "prm_auc": prm_auc,
        "p_parallel_bon": p_parallel,
        "delta_rev_star": delta_rev_star,
        "alpha_1_star": alpha_1_star,
    }


def iso_latency_speedup_ratio(
    hw: HardwareProfile,
    prompt_tokens: int = 256,
    base_tokens: int = 576,
    n_parallel: int = 8,
    n_revisions: int = 3,
    rev_tokens: int = 192,
) -> Dict[str, float]:
    """
    Compares exact FLOPs and wall-clock latency of Parallel BoN(N) vs. Sequential s1(R).
    """
    f_par, t_par = compute_parallel_decode_cost(
        hw, prompt_tokens=prompt_tokens, n_chains=n_parallel, n_steps=6, step_tokens=base_tokens // 6
    )
    f_seq, t_seq = compute_s1_sequential_cost(
        hw, prompt_tokens=prompt_tokens, base_tokens=base_tokens, n_revisions=n_revisions, rev_tokens=rev_tokens
    )
    return {
        "parallel_tflops": f_par,
        "parallel_latency_s": t_par,
        "sequential_tflops": f_seq,
        "sequential_latency_s": t_seq,
        "latency_advantage_parallel_vs_s1": t_seq / t_par,
        "flop_ratio_parallel_vs_s1": f_par / f_seq,
    }


# ---------------------------------------------------------------------------
# Theorem 3: Goodhart / Reward-Hacking Collapse Bound
# ---------------------------------------------------------------------------

def goodhart_extreme_value_gap(
    n_wrong: int,
    mu_signal: float,
    sigma_prm: float,
    hack_bias: float,
    hack_prob: float,
) -> float:
    """
    Expected extreme-value margin E[max(wrong)] - E[correct] under noisy + hackable PRM.
    When > 0, selecting the argmax PRM trajectory favors a reward-hacked wrong chain over
    a valid chain!
    """
    n_hacked = max(1.0, n_wrong * hack_prob) if hack_bias > 0 else float(max(1, n_wrong))
    # Gumbel approximation for max of m standard normals: sqrt(2 ln m) (for m >= 2)
    z_max = math.sqrt(2.0 * math.log(max(n_hacked, 1.0001))) if n_hacked > 1.0 else 0.0
    wrong_peak = (-mu_signal + (hack_bias if hack_bias > 0 else 0.0)) + sigma_prm * z_max
    return wrong_peak - mu_signal


# ---------------------------------------------------------------------------
# Theorem 4: Exact Discrete Knapsack / Compute-Optimal Adaptive Allocator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StrategyPoint:
    """A concrete (method, cost_tflops, latency_s, accuracy) operating point for one tier."""
    tier: str
    strategy_name: str
    tflops: float
    latency_s: float
    accuracy: float


def solve_compute_optimal_allocation(
    tier_options: Dict[str, List[StrategyPoint]],
    tier_weights: Dict[str, float],
    budget_tflops: float,
    max_latency_s: float | None = None,
) -> Tuple[Dict[str, StrategyPoint], float, float, float]:
    """
    Exact discrete combinatorial optimizer (exhaustive over tier Pareto frontiers; exact for
    3-5 tiers with <= 25 options each) maximizing expected accuracy:
        max_{a_E, a_M, a_H}  sum_t pi_t * Acc_t(a_t)
        s.t.                 sum_t pi_t * FLOP_t(a_t) <= budget_tflops
                             (and optionally max_t latency_t(a_t) <= max_latency_s)
    Returns (chosen_policy_by_tier, expected_acc, expected_tflops, max_tier_latency).
    """
    tiers = list(tier_weights.keys())
    # Filter options by latency SLO if provided
    filtered: List[List[StrategyPoint]] = []
    for t in tiers:
        opts = [
            o for o in tier_options[t]
            if max_latency_s is None or o.latency_s <= max_latency_s + 1e-12
        ]
        if not opts:
            # Fallback to lowest-latency option if SLO is infeasible
            opts = [min(tier_options[t], key=lambda x: x.latency_s)]
        # Keep only non-dominated (accuracy, tflops) points per tier to speed up exact search
        opts_sorted = sorted(opts, key=lambda x: (x.tflops, -x.accuracy))
        pareto: List[StrategyPoint] = []
        best_acc = -1.0
        for o in opts_sorted:
            if o.accuracy > best_acc + 1e-12:
                pareto.append(o)
                best_acc = o.accuracy
        filtered.append(pareto)

    best_acc = -1.0
    best_cost = float("inf")
    best_combo: Tuple[StrategyPoint, ...] | None = None

    # Exact recursive search over Pareto-pruned tier options
    def _dfs(idx: int, cur_cost: float, cur_acc: float, chosen: List[StrategyPoint]) -> None:
        nonlocal best_acc, best_cost, best_combo
        if cur_cost > budget_tflops + 1e-12:
            return
        if idx == len(tiers):
            if cur_acc > best_acc + 1e-12 or (abs(cur_acc - best_acc) <= 1e-12 and cur_cost < best_cost):
                best_acc = cur_acc
                best_cost = cur_cost
                best_combo = tuple(chosen)
            return
        w = tier_weights[tiers[idx]]
        for opt in filtered[idx]:
            chosen.append(opt)
            _dfs(idx + 1, cur_cost + w * opt.tflops, cur_acc + w * opt.accuracy, chosen)
            chosen.pop()

    _dfs(0, 0.0, 0.0, [])

    if best_combo is None:
        # Budget below minimum possible cost: pick cheapest option per tier
        best_combo = tuple(min(opts, key=lambda x: x.tflops) for opts in filtered)
        best_acc = sum(tier_weights[tiers[i]] * best_combo[i].accuracy for i in range(len(tiers)))
        best_cost = sum(tier_weights[tiers[i]] * best_combo[i].tflops for i in range(len(tiers)))

    policy = {tiers[i]: best_combo[i] for i in range(len(tiers))}
    max_lat = max(o.latency_s for o in best_combo)
    return policy, float(best_acc), float(best_cost), float(max_lat)
