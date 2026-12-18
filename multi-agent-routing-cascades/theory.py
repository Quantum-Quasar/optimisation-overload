"""Exact mathematical theory for multi-model routing, cascades, conformal deferral,
and Mixture-of-Agents (MoA) ensembles.

Provides closed-form derivations and exact analytical solvers verified against
empirical simulations in verify.py:
  1. Neyman-Pearson / Lagrange Multiplier Optimal Pre-Generation Router.
  2. Chow's Reject Option & Exact Closed-Form Cascade vs. Pre-Router Crossover.
  3. Split Conformal Risk Control (CRC) & Clopper-Pearson PAC Learn-Then-Test (LTT).
  4. Correlated-Proposer Mixture-of-Agents (MoA) & Aggregator Sycophancy Model.
  5. Calibration Error (ECE), ROC-AUC, and Pareto Frontier Utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import List, Sequence, Tuple

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import brentq
from scipy.stats import beta as beta_dist
from scipy.stats import norm

# Precomputed 48-node Gauss-Hermite quadrature nodes/weights for E_{Z~N(0,1)}[f(Z)]
_GH_X, _GH_W = hermgauss(48)
_GH_Z = np.sqrt(2.0) * _GH_X
_GH_WEIGHTS = _GH_W / np.sqrt(np.pi)


# ---------------------------------------------------------------------------
# 1. Neyman-Pearson / Lagrange Multiplier Optimal Pre-Generation Routing
# ---------------------------------------------------------------------------

def optimal_pre_router_threshold(lam: float, cost_weak: float, cost_strong: float) -> float:
    """Exact Bayes-optimal threshold tau*(lambda) for 2-tier pre-generation routing.

    Maximizes E[Acc(x)] - lambda * E[Cost(x)].
    Route to Strong iff Delta_p(x) = P(y_S=1|x) - P(y_W=1|x) > lambda * (c_S - c_W).
    """
    return float(lam * (cost_strong - cost_weak))


def solve_lagrange_2tier_budget(
    delta_p: np.ndarray,
    cost_weak: np.ndarray,
    cost_strong: np.ndarray,
    target_avg_cost: float,
    router_cost: np.ndarray | float = 0.0,
) -> Tuple[float, np.ndarray]:
    """Exact Lagrange multiplier lambda* meeting a target average cost budget.

    Uses the exact Neyman-Pearson marginal gain-per-dollar ratio:
        ratio_i = delta_p_i / (c_{S,i} - c_{W,i}).
    Routing queries in descending order of ratio_i achieves the exact global
    optimum of the fractional knapsack / Neyman-Pearson problem.
    """
    dc = np.maximum(cost_strong - cost_weak, 1e-12)
    base_cost = float(np.mean(cost_weak + router_cost))
    max_cost = float(np.mean(cost_strong + router_cost))

    if target_avg_cost <= base_cost:
        return float("inf"), np.zeros(len(delta_p), dtype=bool)
    if target_avg_cost >= max_cost:
        return 0.0, np.ones(len(delta_p), dtype=bool)

    ratios = delta_p / dc
    order = np.argsort(-ratios)
    cum_extra = np.cumsum(dc[order]) / len(delta_p)
    extra_budget = target_avg_cost - base_cost

    k = int(np.searchsorted(cum_extra, extra_budget, side="right"))
    k = min(k, len(delta_p))
    route_strong = np.zeros(len(delta_p), dtype=bool)
    if k > 0:
        route_strong[order[:k]] = True
    lam_star = float(ratios[order[k - 1]]) if k > 0 else float("inf")
    return lam_star, route_strong


def lagrange_multitier_selection(
    probs_matrix: np.ndarray,
    costs_matrix: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Exact multi-tier Bayes-optimal model selection for Lagrange multiplier lambda.

    probs_matrix: shape (N, M) predicted P(y_m=1 | x_i)
    costs_matrix: shape (N, M) per-query cost c_{i,m}
    Returns chosen tier index m*(x_i) = argmax_m [p_{i,m} - lam * c_{i,m}].
    """
    utility = probs_matrix - lam * costs_matrix
    return np.argmax(utility, axis=1)


# ---------------------------------------------------------------------------
# 2. Chow's Reject Option & Exact Cascade vs. Pre-Router Dominance Condition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CascadeVsPreRouterResult:
    """Analytical comparison between Pre-Generation Router and Post-Generation Cascade."""

    lam: float
    pre_router_net_utility: float
    cascade_net_utility: float
    voi_post_gain: float          # Value of Post-Generation Information (utility units)
    sunk_waste_penalty: float     # lambda * (c_W * P(escalate) - c_router)
    cascade_advantage: float      # cascade_net_utility - pre_router_net_utility
    cascade_beats_prerouter: bool
    pre_escalation_rate: float
    cascade_escalation_rate: float


def exact_cascade_vs_prerouter_utility(
    delta_p_pre: np.ndarray,
    delta_p_post: np.ndarray,
    cost_weak: np.ndarray | float,
    cost_strong: np.ndarray | float,
    router_cost: np.ndarray | float,
    lam: float,
) -> CascadeVsPreRouterResult:
    """Exact net-utility decomposition proving when Cascade beats Pre-Router.

    Net utility relative to always-weak baseline (without router):
      U_pre(lam) = E[max(0, Delta_p_pre - lam*(c_S - c_W))] - lam * E[c_router]
      U_cas(lam) = E[max(0, Delta_p_post - lam*c_S)]

    Decomposition:
      U_cas(lam) - U_pre(lam)
        = { E[(Delta_p_post - lam*c_S)_+] - E[(Delta_p_pre - lam*c_S)_+] }   [Post-Gen VoI >= 0]
        - { E[(Delta_p_pre - lam*(c_S - c_W))_+] - E[(Delta_p_pre - lam*c_S)_+] - lam*E[c_router] }  [Sunk c_W waste]
    """
    cw = np.broadcast_to(np.asarray(cost_weak, dtype=float), delta_p_pre.shape)
    cs = np.broadcast_to(np.asarray(cost_strong, dtype=float), delta_p_pre.shape)
    cr = np.broadcast_to(np.asarray(router_cost, dtype=float), delta_p_pre.shape)

    pre_gain = np.maximum(0.0, delta_p_pre - lam * (cs - cw))
    cas_gain = np.maximum(0.0, delta_p_post - lam * cs)
    pre_at_cs = np.maximum(0.0, delta_p_pre - lam * cs)

    u_pre = float(np.mean(pre_gain - lam * cr))
    u_cas = float(np.mean(cas_gain))

    voi_post = float(np.mean(cas_gain - pre_at_cs))
    sunk_waste = float(np.mean(pre_gain - pre_at_cs - lam * cr))
    advantage = u_cas - u_pre

    pre_esc = float(np.mean(delta_p_pre > lam * (cs - cw)))
    cas_esc = float(np.mean(delta_p_post > lam * cs))

    return CascadeVsPreRouterResult(
        lam=lam,
        pre_router_net_utility=u_pre,
        cascade_net_utility=u_cas,
        voi_post_gain=voi_post,
        sunk_waste_penalty=sunk_waste,
        cascade_advantage=advantage,
        cascade_beats_prerouter=(advantage > 0.0),
        pre_escalation_rate=pre_esc,
        cascade_escalation_rate=cas_esc,
    )


def analytical_gaussian_cascade_crossover_ratio(
    mu_delta: float,
    sigma_pre: float,
    sigma_post: float,
    lam: float,
    cost_strong: float,
    router_cost: float = 0.0,
) -> float:
    """Closed-form critical cost ratio (c_W / c_S)* where Pre-Router overtakes Cascade.

    Uses exact Gaussian call-option expectation E[(X - K)_+] = (mu - K)*Phi(d) + sigma*phi(d)
    to solve for r* = c_W / c_S where U_pre(r*) == U_cas.
    """
    def call_exp(mu: float, sigma: float, k: float) -> float:
        if sigma <= 1e-12:
            return max(0.0, mu - k)
        d = (mu - k) / sigma
        return float((mu - k) * norm.cdf(d) + sigma * norm.pdf(d))

    u_cas = call_exp(mu_delta, sigma_post, lam * cost_strong)

    def diff(r: float) -> float:
        cw = r * cost_strong
        u_pre = call_exp(mu_delta, sigma_pre, lam * (cost_strong - cw)) - lam * router_cost
        return u_cas - u_pre

    if diff(0.0) <= 0.0:
        return 0.0
    if diff(0.999) >= 0.0:
        return 1.0
    return float(brentq(diff, 0.0, 0.999, xtol=1e-10))


# ---------------------------------------------------------------------------
# 3. Conformal Risk Control (CRC) & Clopper-Pearson PAC-LTT Deferral
# ---------------------------------------------------------------------------

def conformal_risk_control_threshold(
    cal_scores: np.ndarray,
    cal_losses_if_accept: np.ndarray,
    alpha: float,
    loss_bound: float = 1.0,
) -> float:
    """Exact Split Conformal Risk Control (Angelopoulos et al. 2024) threshold.

    Guarantees finite-sample distribution-free expected risk:
        E[R(theta_hat)] <= alpha
    where theta_hat = inf { theta : (n/(n+1)) * R_hat(theta) + B/(n+1) <= alpha }.
    """
    n = len(cal_scores)
    if n == 0:
        return float("inf")

    order = np.argsort(-cal_scores)
    sorted_scores = cal_scores[order]
    sorted_losses = cal_losses_if_accept[order].astype(float)

    cum_losses = np.cumsum(sorted_losses)
    crc_risk = (cum_losses + loss_bound) / (n + 1.0)

    valid_k = np.where(crc_risk <= alpha)[0]
    if len(valid_k) == 0:
        return float(np.max(sorted_scores) + 1e-6)

    k_max = int(valid_k[-1])
    return float(sorted_scores[k_max])


def clopper_pearson_ucb(k_errors: int, n: int, delta: float) -> float:
    """Exact Clopper-Pearson (1 - delta) upper confidence bound for Binomial(n, p)."""
    if k_errors >= n:
        return 1.0
    if k_errors < 0:
        return 0.0
    return float(beta_dist.ppf(1.0 - delta, k_errors + 1, n - k_errors))


def pac_ltt_deferral_threshold(
    cal_scores: np.ndarray,
    cal_binary_losses_if_accept: np.ndarray,
    alpha: float,
    delta: float = 0.05,
    n_grid: int = 200,
) -> float:
    """Exact PAC Learn-Then-Test (LTT) threshold with fixed-sequence Clopper-Pearson UCB.

    Guarantees P(R(theta_hat) <= alpha) >= 1 - delta over finite calibration samples
    via fixed-sequence testing from highest theta (safest) downward.
    """
    n = len(cal_scores)
    if n == 0:
        return float("inf")

    grid = np.quantile(cal_scores, np.linspace(1.0, 0.0, n_grid))
    grid = np.unique(grid)[::-1]

    best_theta = float(np.max(cal_scores) + 1e-6)
    losses = cal_binary_losses_if_accept.astype(int)

    for theta in grid:
        accepted = cal_scores >= theta
        k_err = int(np.sum(losses[accepted]))
        ucb = clopper_pearson_ucb(k_err, n, delta)
        if ucb <= alpha:
            best_theta = float(theta)
        else:
            break
    return best_theta


# ---------------------------------------------------------------------------
# 4. Mixture-of-Agents (MoA) Correlated-Proposer & Aggregator Sycophancy Model
# ---------------------------------------------------------------------------

def moa_exact_analytical_accuracy(
    k_proposers: int,
    proposer_acc: float,
    correlation_rho: float,
    aggregator_discrimination: float = 0.94,
    aggregator_sycophancy: float = 0.05,
    unanimous_wrong_override: float = 0.15,
) -> Tuple[float, float, float]:
    """Exact 48-node Gauss-Hermite Gaussian-copula integral for K correlated proposers + Aggregator.

    Each proposer j=1..K succeeds iff sqrt(rho)*Z + sqrt(1-rho)*eps_j + tau > 0,
    where tau = Phi^{-1}(proposer_acc), Z ~ N(0,1) is shared problem/hallucination factor,
    and eps_j ~ N(0,1) are independent.

    Returns (moa_accuracy, prob_all_wrong, prob_majority_wrong).
    """
    p = float(np.clip(proposer_acc, 1e-6, 1.0 - 1e-6))
    rho = float(np.clip(correlation_rho, 0.0, 0.999))
    tau = float(norm.ppf(p))

    def agg_prob(m: int) -> float:
        if m == k_proposers:
            return 0.995
        if m == 0:
            return unanimous_wrong_override
        if m > k_proposers / 2.0:
            return min(0.995, aggregator_discrimination + 0.5 * (1.0 - aggregator_discrimination))
        return aggregator_discrimination * (1.0 - aggregator_sycophancy)

    agg_table = np.array([agg_prob(m) for m in range(k_proposers + 1)], dtype=float)
    binom_coeffs = np.array([comb(k_proposers, m) for m in range(k_proposers + 1)], dtype=float)
    ms = np.arange(k_proposers + 1)
    maj_wrong_mask = (ms <= k_proposers / 2.0).astype(float)

    if rho < 1e-9:
        pmf = binom_coeffs * (p ** ms) * ((1.0 - p) ** (k_proposers - ms))
        return float(np.dot(pmf, agg_table)), float(pmf[0]), float(np.dot(pmf, maj_wrong_mask))

    qz = norm.cdf((tau + np.sqrt(rho) * _GH_Z) / np.sqrt(1.0 - rho))  # shape (48,)
    # pmf matrix: shape (48, K+1)
    pmf_mat = binom_coeffs[None, :] * (qz[:, None] ** ms[None, :]) * ((1.0 - qz[:, None]) ** (k_proposers - ms[None, :]))
    moa_acc = float(np.dot(_GH_WEIGHTS, pmf_mat @ agg_table))
    p_all_wrong = float(np.dot(_GH_WEIGHTS, pmf_mat[:, 0]))
    p_maj_wrong = float(np.dot(_GH_WEIGHTS, pmf_mat @ maj_wrong_mask))
    return moa_acc, p_all_wrong, p_maj_wrong


def moa_exact_cost_and_latency(
    k_proposers: int,
    proposer_tier_cost_in: float,
    proposer_tier_cost_out: float,
    aggregator_tier_cost_in: float,
    aggregator_tier_cost_out: float,
    input_tokens: float,
    output_tokens: float,
) -> Tuple[float, float]:
    """Exact USD cost of K parallel proposers + 1 aggregator whose input includes all K proposals.

    Returns (total_cost_usd, aggregator_input_tokens).
    """
    proposer_cost = k_proposers * (
        input_tokens * proposer_tier_cost_in + output_tokens * proposer_tier_cost_out
    ) / 1e6
    agg_in_tokens = input_tokens + k_proposers * output_tokens + 40.0
    agg_cost = (
        agg_in_tokens * aggregator_tier_cost_in + output_tokens * aggregator_tier_cost_out
    ) / 1e6
    return float(proposer_cost + agg_cost), float(agg_in_tokens)


# ---------------------------------------------------------------------------
# 5. Calibration Error (ECE), ROC-AUC & Pareto Frontier Utilities
# ---------------------------------------------------------------------------

def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Exact Expected Calibration Error (ECE) with uniform probability bins."""
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(probs[mask])) - float(np.mean(labels[mask])))
    return float(ece)


def compute_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without external sklearn dependency."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sum_ranks = np.bincount(inv, weights=ranks)
        ranks = (sum_ranks / counts)[inv]
    u = np.sum(ranks[labels == 1]) - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def extract_pareto_frontier(
    points: Sequence[Tuple[float, float, str]],
) -> List[Tuple[float, float, str]]:
    """Extract upper-left Pareto frontier (minimize cost, maximize accuracy)."""
    sorted_pts = sorted(points, key=lambda x: (x[0], -x[1]))
    frontier: List[Tuple[float, float, str]] = []
    best_acc = -float("inf")
    for cost, acc, label in sorted_pts:
        if acc > best_acc + 1e-12:
            frontier.append((cost, acc, label))
            best_acc = acc
    return frontier
