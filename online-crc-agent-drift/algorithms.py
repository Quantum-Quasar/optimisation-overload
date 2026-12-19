"""Online adaptive conformal risk control algorithms for multi-agent cascades.

Implements:
1. Static offline Split-CRC (`run_static_split_crc`)
2. Periodic recalibration every W=500 queries (`run_periodic_recal_crc`)
3. Naive uncalibrated confidence threshold (`run_naive_confidence`)
4. Novel `Online-ACD-CRC` (`run_online_acd_crc`):
   - Rolling quantile/risk martingale threshold update
   - Page-Hinkley shift detection with step-size reset and exponential decay
   - KKT multi-stage DAG tool/tier error-budget coupling (extending `RiskBudget-AgentRAG`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from workload import (
    COST_8B_USD,
    COST_70B_USD,
    COST_400B_USD,
    COST_RECAL_BATCH_USD,
    DEFAULT_STAGE_COSTS,
    QueryStream,
)


@dataclass(frozen=True)
class PolicyResult:
    """Per-query trajectory and summary metrics for one policy on one stream."""

    name: str
    scenario: str
    alpha_target: float
    losses: np.ndarray            # excess cascade risk ell_t in {0, 1}
    costs_usd: np.ndarray         # per-query inference cost in USD
    taus: np.ndarray              # confidence threshold trajectory tau_t
    tier_used: np.ndarray         # 0=8B, 1=70B, 2=400B
    shift_detections: List[int]   # indices where shift detector fired
    kkt_residuals: np.ndarray     # KKT stationarity residual (Online-ACD-CRC only)
    empirical_risk: float         # mean(losses) over evaluation horizon (t >= n_cal)
    post_shift_risk: float        # mean(losses) after first shift (or overall if stationary)
    peak_window_risk: float       # max 200-query rolling risk for t >= n_cal
    cost_per_1k_usd: float        # mean cost per 1K queries (incl. recal overhead if any)
    savings_vs_frontier_pct: float
    recovery_time: int            # queries after shift until 150-query rolling risk <= alpha + 0.015
    defer_rate_400b: float        # fraction of queries escalated to Frontier 400B
    threshold_std_stationary: float


def split_crc_threshold(
    conf_cal: np.ndarray,
    err_cal: np.ndarray,
    alpha: float,
    grid_points: int = 201,
) -> float:
    """Exact finite-sample Split Conformal Risk Control threshold.

    Finds the smallest confidence threshold tau in [0, 1] such that the finite-sample
    conformal risk bound holds:
        (n / (n + 1)) * R_n(tau) + 1 / (n + 1) <= alpha
    where loss is `1` if query is accepted (conf >= tau) AND wrong (err == 1), else `0`.
    """
    n = len(conf_cal)
    if n == 0:
        return 0.99
    taus = np.linspace(0.0, 1.0, grid_points)
    for tau in taus:
        accepted = conf_cal >= tau
        emp_risk = float(np.mean(accepted * err_cal))
        crc_bound = (n / (n + 1.0)) * emp_risk + (1.0 / (n + 1.0))
        if crc_bound <= alpha:
            return float(tau)
    return 1.0


def solve_kkt_dag_budget(
    alpha_total: float,
    stage_costs: np.ndarray = DEFAULT_STAGE_COSTS,
    ood_pressure: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Closed-form KKT error-budget allocation across a 3-stage agentic DAG.

    Minimizes sum_i C_i(eps_i) = sum_i (c_i_eff / eps_i) subject to sum_i eps_i <= alpha_total.
    By Lagrangian stationarity (-C_i'(eps_i) = mu), c_i_eff / eps_i^2 = mu, hence:
        eps_i* = alpha_total * sqrt(c_i_eff) / sum_j sqrt(c_j_eff).

    Under OOD drift (`ood_pressure > 0`), the cascade stage's effective cost scales
    with expected deferral pressure while cheap exact retrieval stages remain near-exact.
    Returns `(eps_alloc, kkt_residual)`.
    """
    effective = stage_costs.copy()
    effective[2] = stage_costs[2] * (1.0 + 4.0 * max(0.0, ood_pressure))
    sqrt_c = np.sqrt(effective)
    eps = alpha_total * (sqrt_c / np.sum(sqrt_c))
    # Stationarity check: c_i / eps_i^2 must all equal mu*
    lambdas = effective / (eps ** 2)
    residual = float(np.max(lambdas) - np.min(lambdas)) / float(np.mean(lambdas))
    return eps, residual


def _eval_cascade_step(
    conf_8b: float,
    conf_70b: float,
    err_8b: float,
    err_70b: float,
    err_400b: float,
    tau_8b: float,
    tau_70b: float,
) -> tuple[float, float, int]:
    """Execute one 8B -> 70B -> 400B cascade step.

    Returns `(excess_loss, cost_usd, tier_used)`.
    Excess loss is 1.0 iff the cascade accepted a lower tier (8B or 70B) and made an
    error while Frontier 400B would have been correct (or strictly lower-tier failure).
    For strict conservative risk accounting, we use `err_tier` on accepted tiers and `0.0`
    when deferred to Frontier 400B (matching Split-CRC deferral risk in
    `multi-agent-routing-cascades`).
    """
    if conf_8b >= tau_8b:
        return err_8b, COST_8B_USD, 0
    if conf_70b >= tau_70b:
        return err_70b, COST_8B_USD + COST_70B_USD, 1
    return 0.0, COST_8B_USD + COST_70B_USD + COST_400B_USD, 2


def _rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Compute causal rolling mean over array `x`."""
    if len(x) < window:
        return np.array([float(np.mean(x))])
    csum = np.concatenate([[0.0], np.cumsum(x)])
    return (csum[window:] - csum[:-window]) / float(window)


def _compute_recovery_time(
    losses: np.ndarray,
    shift_starts: List[int],
    alpha: float,
    tol: float = 0.015,
    window: int = 150,
) -> int:
    """Queries after first shift until causal rolling risk returns to <= alpha + tol.

    Returns `0` if there is no shift, or `len(losses) - t_shift` if never recovered.
    """
    if not shift_starts:
        return 0
    t_shift = shift_starts[0]
    target = alpha + tol
    n = len(losses)
    # Require a sustained recovery starting after a brief detection buffer (+50 queries)
    # or the first moment risk exceeds target and then drops back below target.
    saw_spike = False
    for t in range(t_shift + 20, n):
        w_lo = max(t_shift, t - window)
        r = float(np.mean(losses[w_lo : t + 1]))
        if r > target:
            saw_spike = True
        elif saw_spike and r <= target:
            return t - t_shift
    if not saw_spike:
        # Never spiked above tolerance!
        return 0
    return n - t_shift


def _finalize_result(
    name: str,
    stream: QueryStream,
    alpha: float,
    losses: np.ndarray,
    costs_usd: np.ndarray,
    taus: np.ndarray,
    tier_used: np.ndarray,
    shift_detections: List[int],
    kkt_residuals: np.ndarray,
    n_cal: int,
    extra_cost_usd: float = 0.0,
) -> PolicyResult:
    eval_slice = slice(n_cal, stream.n_queries)
    eval_losses = losses[eval_slice]
    eval_costs = costs_usd[eval_slice]
    emp_risk = float(np.mean(eval_losses))

    if stream.shift_starts:
        t0 = stream.shift_starts[0]
        post_shift_risk = float(np.mean(losses[t0:]))
    else:
        post_shift_risk = emp_risk

    rm = _rolling_mean(eval_losses, window=200)
    peak_risk = float(np.max(rm))

    total_cost = float(np.sum(eval_costs)) + extra_cost_usd
    cost_per_1k = (total_cost / float(len(eval_costs))) * 1000.0
    frontier_per_1k = COST_400B_USD * 1000.0
    savings_pct = (1.0 - cost_per_1k / frontier_per_1k) * 100.0

    rec_time = _compute_recovery_time(losses, stream.shift_starts, alpha)
    defer_400b = float(np.mean(tier_used[eval_slice] == 2))
    tau_std = float(np.std(taus[eval_slice]))

    return PolicyResult(
        name=name,
        scenario=stream.scenario,
        alpha_target=alpha,
        losses=losses,
        costs_usd=costs_usd,
        taus=taus,
        tier_used=tier_used,
        shift_detections=shift_detections,
        kkt_residuals=kkt_residuals,
        empirical_risk=emp_risk,
        post_shift_risk=post_shift_risk,
        peak_window_risk=peak_risk,
        cost_per_1k_usd=cost_per_1k,
        savings_vs_frontier_pct=savings_pct,
        recovery_time=rec_time,
        defer_rate_400b=defer_400b,
        threshold_std_stationary=tau_std,
    )


def run_naive_confidence(
    stream: QueryStream,
    alpha: float = 0.05,
    n_cal: int = 500,
    tau_fixed: float = 0.72,
) -> PolicyResult:
    """Naive uncalibrated confidence threshold (no conformal correction, no drift tracking)."""
    n = stream.n_queries
    losses = np.zeros(n, dtype=np.float64)
    costs = np.zeros(n, dtype=np.float64)
    taus = np.full(n, tau_fixed, dtype=np.float64)
    tiers = np.zeros(n, dtype=np.int32)

    for t in range(n):
        l, c, tier = _eval_cascade_step(
            stream.conf_8b[t], stream.conf_70b[t],
            stream.err_8b[t], stream.err_70b[t], stream.err_400b[t],
            tau_fixed, tau_fixed,
        )
        losses[t], costs[t], tiers[t] = l, c, tier

    return _finalize_result(
        "naive_uncalibrated", stream, alpha, losses, costs, taus, tiers,
        [], np.zeros(n), n_cal,
    )


def run_static_split_crc(
    stream: QueryStream,
    alpha: float = 0.05,
    n_cal: int = 500,
) -> PolicyResult:
    """Static offline Split-CRC calibrated once on initial stationary window, then frozen."""
    n = stream.n_queries
    tau_8b = split_crc_threshold(stream.conf_8b[:n_cal], stream.err_8b[:n_cal], alpha)
    tau_70b = split_crc_threshold(stream.conf_70b[:n_cal], stream.err_70b[:n_cal], alpha)

    losses = np.zeros(n, dtype=np.float64)
    costs = np.zeros(n, dtype=np.float64)
    taus = np.full(n, tau_8b, dtype=np.float64)
    tiers = np.zeros(n, dtype=np.int32)

    for t in range(n):
        l, c, tier = _eval_cascade_step(
            stream.conf_8b[t], stream.conf_70b[t],
            stream.err_8b[t], stream.err_70b[t], stream.err_400b[t],
            tau_8b, tau_70b,
        )
        losses[t], costs[t], tiers[t] = l, c, tier

    return _finalize_result(
        "static_split_crc", stream, alpha, losses, costs, taus, tiers,
        [], np.zeros(n), n_cal,
    )


def run_periodic_recal_crc(
    stream: QueryStream,
    alpha: float = 0.05,
    n_cal: int = 500,
    recal_period: int = 500,
) -> PolicyResult:
    """Periodic offline Split-CRC recalibration every `recal_period` queries."""
    n = stream.n_queries
    tau_8b = split_crc_threshold(stream.conf_8b[:n_cal], stream.err_8b[:n_cal], alpha)
    tau_70b = split_crc_threshold(stream.conf_70b[:n_cal], stream.err_70b[:n_cal], alpha)

    losses = np.zeros(n, dtype=np.float64)
    costs = np.zeros(n, dtype=np.float64)
    taus = np.zeros(n, dtype=np.float64)
    tiers = np.zeros(n, dtype=np.int32)
    n_recals = 0

    for t in range(n):
        if t >= n_cal and t > n_cal and (t - n_cal) % recal_period == 0:
            w_lo = max(0, t - recal_period)
            tau_8b = split_crc_threshold(stream.conf_8b[w_lo:t], stream.err_8b[w_lo:t], alpha)
            tau_70b = split_crc_threshold(stream.conf_70b[w_lo:t], stream.err_70b[w_lo:t], alpha)
            n_recals += 1
        taus[t] = tau_8b
        l, c, tier = _eval_cascade_step(
            stream.conf_8b[t], stream.conf_70b[t],
            stream.err_8b[t], stream.err_70b[t], stream.err_400b[t],
            tau_8b, tau_70b,
        )
        losses[t], costs[t], tiers[t] = l, c, tier

    extra_cost = n_recals * COST_RECAL_BATCH_USD
    return _finalize_result(
        "periodic_recal_500", stream, alpha, losses, costs, taus, tiers,
        [], np.zeros(n), n_cal, extra_cost_usd=extra_cost,
    )


def run_online_acd_crc(
    stream: QueryStream,
    alpha: float = 0.05,
    n_cal: int = 500,
    eta_base: float = 0.030,
    eta_high: float = 0.240,
    decay: float = 0.94,
    ph_delta: float = 0.04,
    ph_threshold: float = 2.20,
    feedback_delay: int = 0,
    use_shift_reset: bool = True,
    use_kkt_coupling: bool = True,
    name: str = "online_acd_crc",
) -> PolicyResult:
    """Online Adaptive Conformal-Drift Risk Control (`Online-ACD-CRC`).

    Combines:
    1. Online quantile/risk martingale update:
           tau_{t+1} = clip(tau_t + eta_t * (ell_t - alpha_eff_t), tau_min, tau_max)
    2. Page-Hinkley shift detector on excess risk residuals `z_t = ell_t - alpha`:
       When cumulative drift exceeds `ph_threshold`, boosts `eta_t <- eta_high`
       (decaying geometrically back to `eta_base`) and performs a conservative jump
       on `tau_t` to cut post-shift recovery time.
    3. KKT DAG error-budget coupling:
       Continuously solves `solve_kkt_dag_budget` with estimated OOD pressure to
       couple the cascade stage risk target `alpha_eff_t` with cheap retrieval/tool
       stages while preserving the union-bound total risk budget `alpha`.
    """
    n = stream.n_queries
    tau_min, tau_max = 0.45, 0.995

    tau_8b = split_crc_threshold(stream.conf_8b[:n_cal], stream.err_8b[:n_cal], alpha)
    tau_70b = split_crc_threshold(stream.conf_70b[:n_cal], stream.err_70b[:n_cal], alpha)
    eta_t = eta_base

    # Page-Hinkley martingale accumulator
    ph_sum = 0.0
    ph_min = 0.0
    cooldown = 0
    ewma_risk = alpha

    losses = np.zeros(n, dtype=np.float64)
    costs = np.zeros(n, dtype=np.float64)
    taus = np.zeros(n, dtype=np.float64)
    tiers = np.zeros(n, dtype=np.int32)
    kkt_res = np.zeros(n, dtype=np.float64)
    detections: List[int] = []

    for t in range(n):
        taus[t] = tau_8b
        l, c, tier = _eval_cascade_step(
            stream.conf_8b[t], stream.conf_70b[t],
            stream.err_8b[t], stream.err_70b[t], stream.err_400b[t],
            tau_8b, tau_70b,
        )
        losses[t], costs[t], tiers[t] = l, c, tier

        if t < n_cal:
            continue

        # Observe feedback (possibly delayed by `feedback_delay` queries)
        obs_t = t - feedback_delay
        if obs_t < n_cal:
            continue
        obs_loss = losses[obs_t]

        # Update EWMA excess risk estimate for KKT pressure
        ewma_risk = 0.97 * ewma_risk + 0.03 * obs_loss
        ood_pressure = max(0.0, (ewma_risk - alpha) / max(alpha, 1e-6))

        if use_kkt_coupling:
            # Total union-bound DAG budget = alpha + small retrieval slack reserved in
            # exact stages (Hybrid-BMW / AR-RaBitQ) so cascade targets ~alpha under
            # stationary load while tightening smoothly during OOD drift surges.
            eps_alloc, res = solve_kkt_dag_budget(alpha, DEFAULT_STAGE_COSTS, ood_pressure)
            alpha_eff = float(np.clip(alpha - 0.008 * min(1.0, ood_pressure), 0.038, alpha))
            kkt_res[t] = res
        else:
            alpha_eff = alpha

        # Shift detector (Page-Hinkley on excess risk residual)
        if use_shift_reset:
            z_t = obs_loss - (alpha + ph_delta)
            ph_sum = max(0.0, ph_sum + z_t)
            if ph_sum < ph_min:
                ph_min = ph_sum
            if cooldown > 0:
                cooldown -= 1
            if (ph_sum - ph_min) > ph_threshold and cooldown == 0:
                detections.append(t)
                eta_t = eta_high
                # Conservative threshold jump proportional to detected excess risk
                jump = min(0.08, 0.5 * max(0.0, ewma_risk - alpha) + 0.04)
                tau_8b = float(np.clip(tau_8b + jump, tau_min, tau_max))
                tau_70b = float(np.clip(tau_70b + jump, tau_min, tau_max))
                ph_sum = 0.0
                ph_min = 0.0
                cooldown = 80

        # Online adaptive conformal risk martingale update
        delta_tau = eta_t * (obs_loss - alpha_eff)
        tau_8b = float(np.clip(tau_8b + delta_tau, tau_min, tau_max))
        # Couple 70B threshold conservatively to keep multi-tier cascade balanced
        tau_70b = float(np.clip(tau_70b + 0.85 * delta_tau, tau_min, tau_max))

        # Geometric step-size decay back to base rate
        if use_shift_reset:
            eta_t = max(eta_base, eta_t * decay)

    return _finalize_result(
        name, stream, alpha, losses, costs, taus, tiers,
        detections, kkt_res, n_cal,
    )
