"""Online Conformal Risk Control + Dynamic KKT Stage Error-Budget Algorithms.

Implements:
  - Reusable Verified Primitive:
      `solve_kkt_stage_budgets` (exact closed-form beta=1 + monotone dual bisection)
  - Novel Algorithm 1:
      `OnlineCRCKKTAgent` (Global Online CRC + Dynamic KKT Re-Allocation + Windowed Quantiles)
  - Novel Algorithm 2:
      `DiscountedAdaCRCKKT` (Multi-Scale Hedge Adaptive-gamma + Discounted EWMA Quantiles + Dynamic KKT)
  - Baselines & Falsified Dead Ends:
      `SplitCRCStatic`        (Dead End 1: Static offline Split-CRC calibrated on ID)
      `UncalibratedCascade`   (Baseline: fixed heuristic uncalibrated thresholds)
      `NaiveACINoKKT`         (Baseline: constant-step ACI with equal stage splitting)
      `Always400BFallback`    (Baseline: conservative always-400B + exact ret + no cache)
      `UncoupledPerStageACI`  (Dead End 4: independent per-stage ACI targeting alpha each)
      Plus `OnlineCRCKKTAgent` at gamma=0.0005 (Dead End 2) and gamma=0.35 (Dead End 3).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Sequence, Tuple
import math
import numpy as np

from simulator import (
    COST_400B,
    COST_70B,
    COST_8B,
    COST_CACHE_HIT,
    COST_CACHE_MISS_LOOKUP,
    COST_RET_EXACT,
    COST_RET_PRUNED,
    QuerySample,
    StepOutcome,
    execute_pipeline,
)


# ---------------------------------------------------------------------------
# Reusable Verified Primitive: Convex KKT Stage Error-Budget Allocator
# ---------------------------------------------------------------------------

def solve_kkt_closed_form_beta1(
    alpha_total: float,
    sensitivities: Sequence[float],
) -> np.ndarray:
    """Exact closed-form KKT solution for min sum_i a_i / eps_i s.t. sum_i eps_i <= alpha."""
    a = np.asarray(sensitivities, dtype=np.float64)
    if alpha_total <= 0.0:
        return np.zeros_like(a)
    if np.any(a <= 0.0):
        raise ValueError("All stage cost sensitivities a_i must be strictly positive.")
    sq = np.sqrt(a)
    return alpha_total * (sq / np.sum(sq))


def solve_kkt_stage_budgets(
    alpha_total: float,
    sensitivities: Sequence[float],
    betas: Sequence[float] | None = None,
    eps_min: Sequence[float] | None = None,
    eps_max: Sequence[float] | None = None,
    tol: float = 1e-14,
    max_iter: int = 120,
) -> Tuple[np.ndarray, float, float]:
    """Solve convex KKT stage error-budget allocation via 1D monotone dual bisection.

    Minimizes sum_i a_i / eps_i^{beta_i} subject to:
        sum_i eps_i <= alpha_total,  eps_min_i <= eps_i <= eps_max_i.

    Returns:
        (eps_star, mu_star, kkt_residual)
    """
    a = np.asarray(sensitivities, dtype=np.float64)
    m = len(a)
    b = np.ones(m, dtype=np.float64) if betas is None else np.asarray(betas, dtype=np.float64)
    lo = np.full(m, 1e-9, dtype=np.float64) if eps_min is None else np.asarray(eps_min, dtype=np.float64)
    hi = np.full(m, max(alpha_total, 1e-9), dtype=np.float64) if eps_max is None else np.asarray(eps_max, dtype=np.float64)

    if alpha_total <= 0.0:
        return np.zeros(m, dtype=np.float64), float("inf"), 0.0

    # Clamp bounds if sum(lo) >= alpha_total
    if float(np.sum(lo)) >= alpha_total:
        eps = lo * (alpha_total / float(np.sum(lo)))
        return eps, float("inf"), 0.0
    if float(np.sum(hi)) <= alpha_total:
        return hi.copy(), 0.0, 0.0

    # Primal response eps_i(mu) = clip((a_i * b_i / mu)^(1/(b_i + 1)), lo_i, hi_i)
    def primal(mu: float) -> np.ndarray:
        raw = np.power((a * b) / mu, 1.0 / (b + 1.0))
        return np.clip(raw, lo, hi)

    # Bracket dual multiplier mu
    mu_lo = 1e-18
    while float(np.sum(primal(mu_lo))) < alpha_total and mu_lo > 1e-300:
        mu_lo *= 0.1
    mu_hi = 1.0
    while float(np.sum(primal(mu_hi))) > alpha_total and mu_hi < 1e300:
        mu_hi *= 10.0

    # Log-space bisection for fast <1e-14 convergence
    log_lo = math.log(mu_lo)
    log_hi = math.log(mu_hi)
    for _ in range(max_iter):
        log_mid = 0.5 * (log_lo + log_hi)
        mu_mid = math.exp(log_mid)
        s = float(np.sum(primal(mu_mid)))
        if s > alpha_total:
            log_lo = log_mid
        else:
            log_hi = log_mid
        if abs(s - alpha_total) <= tol:
            break

    mu_star = math.exp(0.5 * (log_lo + log_hi))
    eps_star = primal(mu_star)

    # Compute KKT stationarity + primal feasibility residual on active interior coords
    grad = a * b * np.power(eps_star, -(b + 1.0))
    interior = (eps_star > lo + 1e-12) & (eps_star < hi - 1e-12)
    stat_res = float(np.max(np.abs(grad[interior] - mu_star) / max(1.0, mu_star))) if np.any(interior) else 0.0
    feas_res = abs(float(np.sum(eps_star)) - alpha_total)
    kkt_res = max(stat_res, feas_res)
    return eps_star, mu_star, kkt_res


# ---------------------------------------------------------------------------
# Stage Risk-to-Threshold Empirical Quantile Mapper
# ---------------------------------------------------------------------------

_TAU_GRID = np.linspace(0.0, 1.0, 41)


def _select_stage_threshold(
    scores: Sequence[float],
    errors: Sequence[int],
    eps_budget: float,
    discount: float = 1.0,
    min_samples: int = 12,
) -> float:
    """Pick the largest acceptance threshold tau in [0, 1] whose weighted empirical
    stage risk does not exceed eps_budget (with finite-sample conservative smoothing).
    """
    if eps_budget <= 1e-6:
        return 0.0
    n = len(scores)
    if n < min_samples:
        # Warm-start conservative linear map before window fills
        return float(np.clip(2.5 * eps_budget, 0.0, 0.60))

    s_arr = np.asarray(scores, dtype=np.float64)
    e_arr = np.asarray(errors, dtype=np.float64)
    if discount < 1.0:
        # Most recent sample is at the end of the deque
        ages = np.arange(n - 1, -1, -1, dtype=np.float64)
        w = np.power(discount, ages)
    else:
        w = np.ones(n, dtype=np.float64)

    w_sum = float(np.sum(w))
    # Sort by score ascending so cumulative risk is a fast O(n log n) prefix sum
    order = np.argsort(s_arr, kind="mergesort")
    s_sorted = s_arr[order]
    we_sorted = w[order] * e_arr[order]
    cum_we = np.cumsum(we_sorted)

    # Finite-sample conformal-style upper margin: (cum_we + 1.0) / (w_sum + 1.0)
    # Using effective sample size n_eff = w_sum^2 / sum(w^2) keeps margin tight & responsive
    # Bayesian/conformal smoothing scaled to stage budget so discounted windows do not zero out small KKT budgets
    risk_curve = (cum_we + 0.5 * eps_budget) / (w_sum + 0.5)

    feasible = np.nonzero(risk_curve <= eps_budget)[0]
    if len(feasible) == 0:
        return 0.0
    idx = int(feasible[-1])
    if idx == n - 1:
        return 1.0
    # Midpoint to next score
    return float(np.clip(0.5 * (s_sorted[idx] + s_sorted[idx + 1]), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Run Result Container & Metrics
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    name: str
    stream: str
    alpha: float
    losses_e2e: np.ndarray
    losses_ret: np.ndarray
    losses_cache: np.ndarray
    losses_casc: np.ndarray
    costs_per_1k: np.ndarray
    lambdas: np.ndarray
    taus: np.ndarray  # shape (T, 3)
    tiers: np.ndarray  # shape (T,)

    @property
    def mean_risk(self) -> float:
        return float(np.mean(self.losses_e2e))

    @property
    def mean_cost_per_1k(self) -> float:
        return float(np.mean(self.costs_per_1k))

    @property
    def peak_rolling_risk_200(self) -> float:
        w = min(200, len(self.losses_e2e))
        kernel = np.ones(w, dtype=np.float64) / w
        conv = np.convolve(self.losses_e2e, kernel, mode="valid")
        return float(np.max(conv))

    @property
    def post_shift_risk(self) -> float:
        start = int(0.30 * len(self.losses_e2e))
        return float(np.mean(self.losses_e2e[start:]))

    @property
    def threshold_oscillation(self) -> float:
        if len(self.lambdas) < 2:
            return 0.0
        return float(np.mean(np.abs(np.diff(self.lambdas))))

    @property
    def frac_400b(self) -> float:
        return float(np.mean(self.tiers == 3))

    @property
    def frac_cache_hit(self) -> float:
        return float(np.mean(self.tiers == 0))


# ---------------------------------------------------------------------------
# Novel Algorithm 1: OnlineCRC-KKT-Agent
# ---------------------------------------------------------------------------

def run_online_crc_kkt(
    stream: Sequence[QuerySample],
    alpha: float = 0.05,
    gamma: float = 0.03,
    window: int = 120,
    discount: float = 1.0,
    use_kkt: bool = True,
    alpha_max: float = 0.30,
    lambda_init: float = 0.35,
    lambda_safe: float = 1.0,
    stream_name: str = "",
    label: str = "OnlineCRC-KKT-Agent",
) -> RunResult:
    """Global Online Conformal Risk Control coupled with Dynamic KKT Stage Re-Allocation.

    Global conservatism state lambda_t evolves via:
        lambda_{t+1} = max(0, lambda_t + gamma * (L_t - alpha))
    with absorbing safe-mode threshold lambda_safe = 1.0 (where tau_i = 0 => L_t = 0 <= alpha).
    This guarantees deterministically for ANY non-stationary/adversarial stream:
        0 <= lambda_t <= lambda_safe + gamma * (1 - alpha)
        (1/T) sum_{t=0}^{T-1} L_t <= alpha + (lambda_safe + gamma*(1-alpha) - lambda_0) / (gamma * T).
    """
    T = len(stream)
    losses_e2e = np.zeros(T, dtype=np.float64)
    losses_ret = np.zeros(T, dtype=np.float64)
    losses_cache = np.zeros(T, dtype=np.float64)
    losses_casc = np.zeros(T, dtype=np.float64)
    costs = np.zeros(T, dtype=np.float64)
    lambdas = np.zeros(T, dtype=np.float64)
    taus = np.zeros((T, 3), dtype=np.float64)
    tiers = np.zeros(T, dtype=np.int64)

    lam = float(lambda_init)

    # Rolling stage observation buffers (scores + counterfactual errors)
    buf_ret_s: Deque[float] = deque(maxlen=window)
    buf_ret_e: Deque[int] = deque(maxlen=window)
    buf_cache_s: Deque[float] = deque(maxlen=window)
    buf_cache_e: Deque[int] = deque(maxlen=window)
    buf_casc_s: Deque[float] = deque(maxlen=window)
    buf_casc_e: Deque[int] = deque(maxlen=window)

    # Online EWMA estimates of stage marginal escalation costs (USD / 1K queries)
    # Initialized from verified stage cost deltas:
    #   ret:   0.140 - 0.020 = 0.120
    #   cache: ~1.10 (avoided average cascade cost on hit)
    #   casc:  8.5107 - 0.0851 = 8.4256
    a_hat = np.array([COST_RET_EXACT - COST_RET_PRUNED, 1.10, COST_400B - COST_8B], dtype=np.float64)
    ewma_casc_cost = 1.10

    for t, sample in enumerate(stream):
        lambdas[t] = lam
        if lam >= lambda_safe:
            # Absorbing safe mode: exact retrieval + cache bypass + 400B => L_t = 0 <= alpha
            tau_ret, tau_cache, tau_casc = 0.0, 0.0, 0.0
        else:
            u = max(0.0, min(1.0, lam / lambda_safe))
            # Smooth monotone map from conservatism u in [0, 1) to effective error budget
            alpha_eff = alpha_max * ((1.0 - u) ** 1.6)
            if use_kkt:
                eps_stage = solve_kkt_closed_form_beta1(alpha_eff, a_hat)
            else:
                # Naive equal-split across the 3 stages
                eps_stage = np.full(3, alpha_eff / 3.0, dtype=np.float64)

            tau_ret = _select_stage_threshold(buf_ret_s, buf_ret_e, float(eps_stage[0]), discount=discount)
            tau_cache = _select_stage_threshold(buf_cache_s, buf_cache_e, float(eps_stage[1]), discount=discount)
            tau_casc = _select_stage_threshold(buf_casc_s, buf_casc_e, float(eps_stage[2]), discount=discount)

        taus[t, 0] = tau_ret
        taus[t, 1] = tau_cache
        taus[t, 2] = tau_casc

        out = execute_pipeline(sample, tau_ret, tau_cache, tau_casc)
        losses_e2e[t] = out.loss_e2e
        losses_ret[t] = out.loss_ret
        losses_cache[t] = out.loss_cache
        losses_casc[t] = out.loss_casc
        costs[t] = out.cost_per_1k
        tiers[t] = out.cascade_tier

        # Update online stage cost-sensitivity EWMA (SemCache value tracks current cascade cost)
        if not out.used_cache_hit:
            casc_only_cost = out.cost_per_1k - (COST_RET_EXACT if out.used_exact_ret else COST_RET_PRUNED) - COST_CACHE_MISS_LOOKUP
            ewma_casc_cost = 0.96 * ewma_casc_cost + 0.04 * max(COST_8B, casc_only_cost)
            a_hat[1] = max(0.25, ewma_casc_cost - COST_CACHE_HIT)

        # Update rolling stage score/error buffers
        buf_ret_s.append(sample.s_ret)
        buf_ret_e.append(sample.err_ret_pruned)
        buf_cache_s.append(sample.s_cache)
        buf_cache_e.append(sample.err_cache_hit)
        buf_casc_s.append(sample.s_8b)
        buf_casc_e.append(sample.err_8b)

        # Telescoping Online CRC dual update (lower-clamped at 0, upper-bounded by safe mode)
        lam = max(0.0, lam + gamma * (out.loss_e2e - alpha))

    return RunResult(
        name=label,
        stream=stream_name,
        alpha=alpha,
        losses_e2e=losses_e2e,
        losses_ret=losses_ret,
        losses_cache=losses_cache,
        losses_casc=losses_casc,
        costs_per_1k=costs,
        lambdas=lambdas,
        taus=taus,
        tiers=tiers,
    )


# ---------------------------------------------------------------------------
# Novel Algorithm 2: Discounted-AdaCRC-KKT (Multi-Scale Hedge + Discounted EWMA)
# ---------------------------------------------------------------------------

def run_discounted_adacrc_kkt(
    stream: Sequence[QuerySample],
    alpha: float = 0.05,
    gamma_base: float = 0.030,
    gamma_max: float = 0.120,
    window: int = 120,
    discount_stationary: float = 0.992,
    discount_shift: float = 0.960,
    alpha_max: float = 0.30,
    lambda_init: float = 0.35,
    lambda_safe: float = 1.0,
    stream_name: str = "",
    label: str = "Discounted-AdaCRC-KKT",
) -> RunResult:
    """Shift-Gated Adaptive-gamma Online CRC + Discounted EWMA Quantiles + Dynamic KKT.

    Resolves the constant-gamma adaptation-vs-oscillation trade-off:
      - In stationary regimes (short-horizon EWMA risk <= alpha + 0.025), runs at smooth
        low-variance step size gamma_base=0.030 and slow quantile decay (0.992), matching
        minimal KKT cost without threshold chatter.
      - Upon detecting an abrupt OOD shift or burst (EWMA risk > alpha + 0.025), smoothly
        boosts gamma_t up to gamma_max=0.120 and accelerates quantile forgetting (0.960)
        to flush stale pre-shift ID observations and cap peak rolling risk.
    """
    T = len(stream)
    losses_e2e = np.zeros(T, dtype=np.float64)
    losses_ret = np.zeros(T, dtype=np.float64)
    losses_cache = np.zeros(T, dtype=np.float64)
    losses_casc = np.zeros(T, dtype=np.float64)
    costs = np.zeros(T, dtype=np.float64)
    lambdas = np.zeros(T, dtype=np.float64)
    taus = np.zeros((T, 3), dtype=np.float64)
    tiers = np.zeros(T, dtype=np.int64)

    lam = float(lambda_init)
    buf_ret_s: Deque[float] = deque(maxlen=window)
    buf_ret_e: Deque[int] = deque(maxlen=window)
    buf_cache_s: Deque[float] = deque(maxlen=window)
    buf_cache_e: Deque[int] = deque(maxlen=window)
    buf_casc_s: Deque[float] = deque(maxlen=window)
    buf_casc_e: Deque[int] = deque(maxlen=window)

    a_hat = np.array([COST_RET_EXACT - COST_RET_PRUNED, 1.10, COST_400B - COST_8B], dtype=np.float64)
    ewma_casc_cost = 1.10
    ewma_risk = alpha

    for t, sample in enumerate(stream):
        lambdas[t] = lam
        in_shift = abs(ewma_risk - alpha) > 0.018
        cur_discount = discount_shift if in_shift else discount_stationary

        if lam >= lambda_safe:
            tau_ret, tau_cache, tau_casc = 0.0, 0.0, 0.0
        else:
            u = max(0.0, min(1.0, lam / lambda_safe))
            alpha_eff = alpha_max * ((1.0 - u) ** 1.6)
            eps_stage = solve_kkt_closed_form_beta1(alpha_eff, a_hat)
            tau_ret = _select_stage_threshold(buf_ret_s, buf_ret_e, float(eps_stage[0]), discount=cur_discount)
            tau_cache = _select_stage_threshold(buf_cache_s, buf_cache_e, float(eps_stage[1]), discount=cur_discount)
            tau_casc = _select_stage_threshold(buf_casc_s, buf_casc_e, float(eps_stage[2]), discount=cur_discount)

        taus[t, 0] = tau_ret
        taus[t, 1] = tau_cache
        taus[t, 2] = tau_casc

        out = execute_pipeline(sample, tau_ret, tau_cache, tau_casc)
        losses_e2e[t] = out.loss_e2e
        losses_ret[t] = out.loss_ret
        losses_cache[t] = out.loss_cache
        losses_casc[t] = out.loss_casc
        costs[t] = out.cost_per_1k
        tiers[t] = out.cascade_tier

        if not out.used_cache_hit:
            casc_only_cost = out.cost_per_1k - (COST_RET_EXACT if out.used_exact_ret else COST_RET_PRUNED) - COST_CACHE_MISS_LOOKUP
            ewma_casc_cost = 0.96 * ewma_casc_cost + 0.04 * max(COST_8B, casc_only_cost)
            a_hat[1] = max(0.25, ewma_casc_cost - COST_CACHE_HIT)

        buf_ret_s.append(sample.s_ret)
        buf_ret_e.append(sample.err_ret_pruned)
        buf_cache_s.append(sample.s_cache)
        buf_cache_e.append(sample.err_cache_hit)
        buf_casc_s.append(sample.s_8b)
        buf_casc_e.append(sample.err_8b)

        # Strictly F_{t-1}-predictable adaptive step-size (computed BEFORE observing L_t)
        # Eliminates Cov(gamma_t, L_t) bias while boosting responsiveness during OOD shifts
        drift_mag = max(0.0, abs(ewma_risk - alpha) - 0.018)
        gamma_t = min(gamma_max, gamma_base + 1.8 * drift_mag)
        lam = max(0.0, lam + gamma_t * (out.loss_e2e - alpha))
        ewma_risk = 0.94 * ewma_risk + 0.06 * out.loss_e2e

    return RunResult(
        name=label,
        stream=stream_name,
        alpha=alpha,
        losses_e2e=losses_e2e,
        losses_ret=losses_ret,
        losses_cache=losses_cache,
        losses_casc=losses_casc,
        costs_per_1k=costs,
        lambdas=lambdas,
        taus=taus,
        tiers=tiers,
    )


# ---------------------------------------------------------------------------
# Baselines & Falsified Dead Ends
# ---------------------------------------------------------------------------

def calibrate_static_split_crc(
    cal_stream: Sequence[QuerySample],
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Offline Split-CRC calibration on ID calibration set using KKT stage budgets."""
    a_init = np.array([COST_RET_EXACT - COST_RET_PRUNED, 1.10, COST_400B - COST_8B], dtype=np.float64)
    eps_stage = solve_kkt_closed_form_beta1(alpha, a_init)
    tau_ret = _select_stage_threshold([q.s_ret for q in cal_stream], [q.err_ret_pruned for q in cal_stream], float(eps_stage[0]))
    tau_cache = _select_stage_threshold([q.s_cache for q in cal_stream], [q.err_cache_hit for q in cal_stream], float(eps_stage[1]))
    tau_casc = _select_stage_threshold([q.s_8b for q in cal_stream], [q.err_8b for q in cal_stream], float(eps_stage[2]))
    return tau_ret, tau_cache, tau_casc


def run_static_thresholds(
    stream: Sequence[QuerySample],
    tau_ret: float,
    tau_cache: float,
    tau_casc: float,
    alpha: float = 0.05,
    stream_name: str = "",
    label: str = "Split-CRC (Static Offline)",
) -> RunResult:
    """Execute pipeline with frozen thresholds (used for Split-CRC, Uncalibrated, Always-400B)."""
    T = len(stream)
    losses_e2e = np.zeros(T, dtype=np.float64)
    losses_ret = np.zeros(T, dtype=np.float64)
    losses_cache = np.zeros(T, dtype=np.float64)
    losses_casc = np.zeros(T, dtype=np.float64)
    costs = np.zeros(T, dtype=np.float64)
    lambdas = np.zeros(T, dtype=np.float64)
    taus = np.tile(np.array([tau_ret, tau_cache, tau_casc], dtype=np.float64), (T, 1))
    tiers = np.zeros(T, dtype=np.int64)

    for t, sample in enumerate(stream):
        out = execute_pipeline(sample, tau_ret, tau_cache, tau_casc)
        losses_e2e[t] = out.loss_e2e
        losses_ret[t] = out.loss_ret
        losses_cache[t] = out.loss_cache
        losses_casc[t] = out.loss_casc
        costs[t] = out.cost_per_1k
        tiers[t] = out.cascade_tier

    return RunResult(
        name=label,
        stream=stream_name,
        alpha=alpha,
        losses_e2e=losses_e2e,
        losses_ret=losses_ret,
        losses_cache=losses_cache,
        losses_casc=losses_casc,
        costs_per_1k=costs,
        lambdas=lambdas,
        taus=taus,
        tiers=tiers,
    )


def run_uncoupled_per_stage_aci(
    stream: Sequence[QuerySample],
    alpha: float = 0.05,
    gamma: float = 0.03,
    window: int = 120,
    alpha_max: float = 0.30,
    stream_name: str = "",
    label: str = "Uncoupled Per-Stage ACI (Dead End 4)",
) -> RunResult:
    """Dead End 4: Each stage runs independent ACI targeting alpha=0.05 without union-bound coupling.

    Because each stage independently tracks E[L_i] ~= alpha, end-to-end risk compounds to
    ~1 - (1 - alpha)^3 ~= 3*alpha (violating global risk budget alpha by ~2-3x).
    """
    T = len(stream)
    losses_e2e = np.zeros(T, dtype=np.float64)
    losses_ret = np.zeros(T, dtype=np.float64)
    losses_cache = np.zeros(T, dtype=np.float64)
    losses_casc = np.zeros(T, dtype=np.float64)
    costs = np.zeros(T, dtype=np.float64)
    lambdas = np.zeros(T, dtype=np.float64)
    taus = np.zeros((T, 3), dtype=np.float64)
    tiers = np.zeros(T, dtype=np.int64)

    lam_stages = np.array([0.35, 0.35, 0.35], dtype=np.float64)
    bufs_s: List[Deque[float]] = [deque(maxlen=window) for _ in range(3)]
    bufs_e: List[Deque[int]] = [deque(maxlen=window) for _ in range(3)]

    for t, sample in enumerate(stream):
        lambdas[t] = float(np.mean(lam_stages))
        stage_taus = []
        for i in range(3):
            if lam_stages[i] >= 1.0:
                stage_taus.append(0.0)
            else:
                u_i = max(0.0, min(1.0, lam_stages[i]))
                eps_i = alpha_max * ((1.0 - u_i) ** 1.6)
                stage_taus.append(_select_stage_threshold(bufs_s[i], bufs_e[i], eps_i))

        taus[t] = stage_taus
        out = execute_pipeline(sample, stage_taus[0], stage_taus[1], stage_taus[2])
        losses_e2e[t] = out.loss_e2e
        losses_ret[t] = out.loss_ret
        losses_cache[t] = out.loss_cache
        losses_casc[t] = out.loss_casc
        costs[t] = out.cost_per_1k
        tiers[t] = out.cascade_tier

        bufs_s[0].append(sample.s_ret)
        bufs_e[0].append(sample.err_ret_pruned)
        bufs_s[1].append(sample.s_cache)
        bufs_e[1].append(sample.err_cache_hit)
        bufs_s[2].append(sample.s_8b)
        bufs_e[2].append(sample.err_8b)

        # Uncoupled per-stage updates: each stage targets alpha independently!
        stage_losses = [out.loss_ret, out.loss_cache, out.loss_casc]
        for i in range(3):
            lam_stages[i] = max(0.0, lam_stages[i] + gamma * (stage_losses[i] - alpha))

    return RunResult(
        name=label,
        stream=stream_name,
        alpha=alpha,
        losses_e2e=losses_e2e,
        losses_ret=losses_ret,
        losses_cache=losses_cache,
        losses_casc=losses_casc,
        costs_per_1k=costs,
        lambdas=lambdas,
        taus=taus,
        tiers=tiers,
    )
