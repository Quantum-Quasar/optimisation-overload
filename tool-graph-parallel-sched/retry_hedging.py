"""Retry backoff, metastable retry-storm amplification, and tail-at-scale hedged requests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np

from workloads import LatencyModel


@dataclass(frozen=True)
class MetastableEquilibria:
    rho0: float
    max_retries: int
    overload_c: float
    healthy_u: float
    tipping_u: Optional[float]
    storm_u: Optional[float]
    storm_goodput_ratio: float
    has_metastable_collapse: bool


def _offered_load_map(u: float, rho0: float, max_retries: int, overload_c: float) -> float:
    """Fixed-point map F(u) for normalized offered load u = lambda_tot / R.

    When u <= 1: no overload drop (f = 0), so F(u) = rho0.
    When u > 1: overload degradation reduces goodput ratio to
      g(u) = max(0, 1 - overload_c * (u - 1))
    so success probability is s(u) = g(u) / u, failure probability is f(u) = 1 - s(u),
    and each arrival generates (1 - f^{K+1}) / (1 - f) attempts (or K+1 if f=1).
    """
    if u <= 1.0:
        return rho0
    g = max(0.0, 1.0 - overload_c * (u - 1.0))
    s = g / u
    f = 1.0 - s
    if s <= 1e-12:
        return rho0 * (max_retries + 1)
    amp = (1.0 - (f ** (max_retries + 1))) / s
    return rho0 * amp


def metastable_fixed_points(
    rho0: float,
    max_retries: int,
    overload_c: float = 0.40,
) -> MetastableEquilibria:
    """Solve F(u) = u to find healthy equilibrium, unstable tipping point u_crit,
    and metastable retry-storm equilibrium u* > 1.
    """
    if not (0.0 < rho0 < 1.0):
        raise ValueError("rho0 must be in (0, 1) for metastable analysis.")

    max_u = rho0 * (max_retries + 1) + 0.5
    grid = np.linspace(1.0, max_u, 2000)
    diffs = np.array([_offered_load_map(float(u), rho0, max_retries, overload_c) - float(u) for u in grid])

    roots: List[float] = []
    for i in range(len(grid) - 1):
        if diffs[i] == 0.0:
            roots.append(float(grid[i]))
        elif diffs[i] * diffs[i + 1] < 0.0:
            # Bisection refinement
            lo, hi = float(grid[i]), float(grid[i + 1])
            f_lo = diffs[i]
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                f_mid = _offered_load_map(mid, rho0, max_retries, overload_c) - mid
                if f_lo * f_mid <= 0.0:
                    hi = mid
                else:
                    lo = mid
                    f_lo = f_mid
            roots.append(0.5 * (lo + hi))

    # Also check total collapse fixed point u = rho0 * (K + 1)
    u_collapse = rho0 * (max_retries + 1)
    if abs(_offered_load_map(u_collapse, rho0, max_retries, overload_c) - u_collapse) < 1e-6:
        if not roots or abs(roots[-1] - u_collapse) > 1e-3:
            roots.append(u_collapse)

    if len(roots) >= 2:
        tipping_u = roots[0]
        storm_u = roots[-1]
        g_storm = max(0.0, 1.0 - overload_c * (storm_u - 1.0))
        return MetastableEquilibria(
            rho0=rho0,
            max_retries=max_retries,
            overload_c=overload_c,
            healthy_u=rho0,
            tipping_u=tipping_u,
            storm_u=storm_u,
            storm_goodput_ratio=g_storm,
            has_metastable_collapse=True,
        )
    return MetastableEquilibria(
        rho0=rho0,
        max_retries=max_retries,
        overload_c=overload_c,
        healthy_u=rho0,
        tipping_u=None,
        storm_u=None,
        storm_goodput_ratio=rho0,
        has_metastable_collapse=False,
    )


def retry_budget_stability_bound(rho0: float, retry_budget: float) -> Tuple[float, bool]:
    """With a token-bucket retry budget capping retries at fraction `retry_budget` of
    base arrivals, offered load is strictly bounded by u_max = (1 + retry_budget) * rho0.
    If u_max < 1.0, metastable retry storms are mathematically impossible.
    """
    u_max = (1.0 + retry_budget) * rho0
    return u_max, (u_max < 1.0)


def hedged_tail_survival(t_ms: float, t_hedge_ms: float, model: LatencyModel) -> float:
    """Exact tail-at-scale survival probability for a single hedged backup request
    launched at `t_hedge_ms`:
      P(min(T_1, t_hedge + T_2) > t) = S(t)                     for t <= t_hedge
                                     = S(t) * S(t - t_hedge)    for t > t_hedge
    """
    s1 = model.survival(t_ms)
    if t_ms <= t_hedge_ms:
        return s1
    return s1 * model.survival(t_ms - t_hedge_ms)


@dataclass(frozen=True)
class RetryBurstSimResult:
    policy: str
    post_outage_mean_load_ratio: float
    post_outage_goodput_ratio: float
    overall_success_rate: float
    mean_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    extra_load_fraction: float
    recovered_after_outage: bool


def simulate_transient_burst_retries(
    duration_s: float = 60.0,
    dt_s: float = 0.1,
    capacity_rps: float = 100.0,
    base_arrival_rps: float = 75.0,
    outage_start_s: float = 10.0,
    outage_end_s: float = 14.0,
    outage_capacity_frac: float = 0.10,
    overload_c: float = 0.40,
    policy: str = "fixed_unjittered",
    max_retries: int = 5,
    base_backoff_s: float = 0.2,
    max_backoff_s: float = 6.0,
    retry_budget: float = 0.15,
    seed: int = 77,
) -> RetryBurstSimResult:
    """Discrete-time slotted queueing simulator for transient 429/503 outage bursts.

    Compares:
      - 'no_retry': Fails immediately on 429/503.
      - 'fixed_unjittered': Immediate / fixed-interval retries (no jitter, no budget).
      - 'exp_backoff_full_jitter': Exponential backoff with full jitter U(0, min(max, base*2^k)).
      - 'circuit_breaker_budget': Full-jitter exponential backoff + strict retry budget
        (`retry_budget` fraction of base rate) + circuit breaker shed when fail_rate > 0.5.
    """
    rng = np.random.default_rng(seed)
    n_ticks = int(round(duration_s / dt_s))
    cap_per_tick = capacity_rps * dt_s
    arr_per_tick = base_arrival_rps * dt_s

    # Pending retry buckets: tick_idx -> list of (origin_tick, attempt_num)
    retry_buckets: Dict[int, List[Tuple[int, int]]] = {}
    retry_tokens = retry_budget * capacity_rps * 1.0  # 1-second burst token bucket
    max_retry_tokens = retry_tokens

    load_ratios = np.zeros(n_ticks, dtype=float)
    goodput_ratios = np.zeros(n_ticks, dtype=float)

    total_new = 0
    total_succeeded = 0
    total_attempts = 0
    latencies_ms: List[float] = []
    ewma_fail_rate = 0.0

    for tick in range(n_ticks):
        t_s = tick * dt_s
        n_new = int(rng.poisson(arr_per_tick))
        total_new += n_new

        # Refill retry budget tokens
        retry_tokens = min(max_retry_tokens, retry_tokens + retry_budget * arr_per_tick)

        new_reqs = [(tick, 0) for _ in range(n_new)]
        due_retries = retry_buckets.pop(tick, [])

        # Circuit breaker + retry budget admission for retries
        admitted_retries: List[Tuple[int, int]] = []
        if policy == "circuit_breaker_budget":
            for req in due_retries:
                if retry_tokens >= 1.0 and ewma_fail_rate < 0.70:
                    retry_tokens -= 1.0
                    admitted_retries.append(req)
        else:
            admitted_retries = due_retries

        offered = new_reqs + admitted_retries
        n_off = len(offered)
        total_attempts += n_off

        in_outage = outage_start_s <= t_s < outage_end_s
        eff_cap = cap_per_tick * (outage_capacity_frac if in_outage else 1.0)
        u = n_off / max(cap_per_tick, 1e-9)
        load_ratios[tick] = u

        if in_outage:
            goodput = min(float(n_off), eff_cap)
        else:
            if u <= 1.0:
                goodput = float(n_off)
            else:
                goodput = max(0.0, cap_per_tick * (1.0 - overload_c * (u - 1.0)))

        goodput_ratios[tick] = goodput / max(cap_per_tick, 1e-9)
        s_prob = (goodput / n_off) if n_off > 0 else 1.0
        ewma_fail_rate = 0.7 * ewma_fail_rate + 0.3 * (1.0 - s_prob)

        if n_off == 0:
            continue

        # Sample which offered attempts succeed vs get 429/503
        outcomes = rng.random(n_off) < s_prob
        for (origin_tick, attempt), ok in zip(offered, outcomes):
            if ok:
                total_succeeded += 1
                # Base tool latency 80ms + retry wait
                lat_ms = (tick - origin_tick) * dt_s * 1000.0 + 80.0
                latencies_ms.append(lat_ms)
            else:
                if policy == "no_retry" or attempt >= max_retries:
                    continue
                next_attempt = attempt + 1
                if policy == "fixed_unjittered":
                    delay_s = base_backoff_s
                else:
                    # Full jitter exponential backoff
                    cap_b = min(max_backoff_s, base_backoff_s * (2 ** attempt))
                    delay_s = float(rng.uniform(0.0, cap_b))
                delay_ticks = max(1, int(round(delay_s / dt_s)))
                target_tick = tick + delay_ticks
                if target_tick < n_ticks:
                    retry_buckets.setdefault(target_tick, []).append((origin_tick, next_attempt))

    # Measure post-outage steady state (last 30s of the 60s window, well after outage ended at 14s)
    post_start = int(round(30.0 / dt_s))
    post_u = float(np.mean(load_ratios[post_start:]))
    post_g = float(np.mean(goodput_ratios[post_start:]))
    recovered = (post_u < 1.05) and (post_g >= 0.90 * (base_arrival_rps / capacity_rps))

    lat_arr = np.array(latencies_ms) if latencies_ms else np.array([float("inf")])
    extra_load = (total_attempts - total_new) / max(total_new, 1)

    return RetryBurstSimResult(
        policy=policy,
        post_outage_mean_load_ratio=post_u,
        post_outage_goodput_ratio=post_g,
        overall_success_rate=total_succeeded / max(total_new, 1),
        mean_latency_ms=float(np.mean(lat_arr)),
        p95_latency_ms=float(np.percentile(lat_arr, 95)),
        p99_latency_ms=float(np.percentile(lat_arr, 99)),
        extra_load_fraction=extra_load,
        recovered_after_outage=recovered,
    )


@dataclass(frozen=True)
class HedgedTailResult:
    policy: str
    mean_ms: float
    p95_ms: float
    p99_ms: float
    extra_load_fraction: float
    analytical_p99_ms: float


def simulate_hedged_requests(
    model: LatencyModel,
    n_requests: int = 20000,
    hedge_quantile: float = 0.95,
    budget_cap: float = 0.10,
    seed: int = 99,
) -> Tuple[HedgedTailResult, HedgedTailResult]:
    """Compare baseline vs. tail-at-scale hedged requests (trigger at F^{-1}(hedge_quantile))
    on heavy-tail tool latency distributions.
    """
    rng = np.random.default_rng(seed)
    t_hedge = model.quantile(hedge_quantile)

    primary = np.array([model.sample(rng) for _ in range(n_requests)], dtype=float)
    backup = np.array([model.sample(rng) for _ in range(n_requests)], dtype=float)

    # Analytical p99 for baseline and hedged via binary search on exact survival
    def exact_p99(surv_fn) -> float:
        lo, hi = 1.0, model.mean_ms * 500.0
        while surv_fn(hi) > 0.01:
            hi *= 2.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if surv_fn(mid) > 0.01:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    base_ana_p99 = exact_p99(model.survival)
    hedge_ana_p99 = exact_p99(lambda t: hedged_tail_survival(t, t_hedge, model))

    # Budgeted hedging: maintain token bucket refilling at `budget_cap` per request
    tokens = 20.0
    max_tokens = 20.0
    hedged_lat = np.empty(n_requests, dtype=float)
    hedges_sent = 0
    for i in range(n_requests):
        tokens = min(max_tokens, tokens + budget_cap)
        t1 = primary[i]
        if t1 > t_hedge and tokens >= 1.0:
            tokens -= 1.0
            hedges_sent += 1
            hedged_lat[i] = min(t1, t_hedge + backup[i])
        else:
            hedged_lat[i] = t1

    base_res = HedgedTailResult(
        policy="baseline",
        mean_ms=float(np.mean(primary)),
        p95_ms=float(np.percentile(primary, 95)),
        p99_ms=float(np.percentile(primary, 99)),
        extra_load_fraction=0.0,
        analytical_p99_ms=base_ana_p99,
    )
    hedge_res = HedgedTailResult(
        policy=f"hedged_p{int(hedge_quantile * 100)}",
        mean_ms=float(np.mean(hedged_lat)),
        p95_ms=float(np.percentile(hedged_lat, 95)),
        p99_ms=float(np.percentile(hedged_lat, 99)),
        extra_load_fraction=hedges_sent / n_requests,
        analytical_p99_ms=hedge_ana_p99,
    )
    return base_res, hedge_res
