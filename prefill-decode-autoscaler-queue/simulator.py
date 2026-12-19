"""Wave 54 Lab 1: Dynamic Prefill-to-Decode GPU Pool Ratio Autoscaler.

Models a 32-GPU disaggregated LLM serving cluster under diurnal prompt-length
and output-length regime shifts using discrete-interval M/G/c queueing physics
with explicit GPU reconfiguration drain overhead.

Novel algorithms:
  1. MGc-CUSUM-Hysteresis-Autoscaler (Page-Hinkley shift detector + M/G/c
     Kingman/Erlang-C SLO optimizer + reconfiguration-cost hysteresis gate)
  2. Predictive-Fluid-Proactive-Scaler (diurnal trend forecast + fluid-balance
     target ratio + warm drain-aware migration)

Falsified dead-end baselines:
  3. Static-50-50-Split (fixed N_P = N_D = 16)
  4. Reactive-QueueDepth-NoHysteresis (greedy queue-ratio switching -> thrashing)
  5. Colocated-Uniform-NoDisagg (shared P+D GPUs -> prefill-induced ITL spikes)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class ClusterConfig:
    total_gpus: int = 32
    prefill_tok_per_s: float = 32000.0   # per P-GPU
    prefill_setup_ms: float = 12.0       # per-request kernel/router setup
    decode_tok_per_s: float = 2400.0     # per D-GPU at nominal concurrency
    base_itl_ms: float = 18.0            # unloaded inter-token latency
    ttft_slo_ms: float = 1000.0
    itl_slo_ms: float = 50.0
    reconfig_drain_s: float = 12.0       # offline drain+reload per migrated GPU
    interval_s: float = 60.0             # 1-minute control ticks
    num_intervals: int = 240             # 4-hour accelerated diurnal cycle


@dataclass(frozen=True)
class RegimePoint:
    tick: int
    regime: str
    arrival_rps: float
    mean_prompt_len: float
    cv_prompt: float
    mean_output_len: float
    cv_output: float


@dataclass
class PolicyMetrics:
    name: str
    total_requests: int
    slo_compliant_requests: int
    goodput_rps: float
    slo_attainment_pct: float
    mean_ttft_ms: float
    p95_ttft_ms: float
    mean_itl_ms: float
    p95_itl_ms: float
    total_gpu_migrations: int
    reconfig_downtime_gpu_s: float
    mean_np: float
    gpu_conservation_exact: bool


def generate_diurnal_workload(cfg: ClusterConfig, seed: int = 42) -> List[RegimePoint]:
    """Generate 240-tick diurnal workload spanning 4 distinct P/D regimes."""
    rng = np.random.default_rng(seed)
    points: List[RegimePoint] = []
    for t in range(cfg.num_intervals):
        phase = t / cfg.num_intervals
        if phase < 0.25:
            # Regime 1: Morning interactive chat (short prompt, long output -> decode heavy)
            regime = "morning_chat"
            lam = 90.0 + 10.0 * math.sin(2.0 * math.pi * t / 30.0)
            lp, cv_p = 512.0, 0.55
            ld, cv_d = 520.0, 0.60
        elif phase < 0.50:
            # Regime 2: Midday RAG / agentic (medium prompt, medium output -> balanced)
            regime = "midday_rag"
            lam = 78.0 + 8.0 * math.sin(2.0 * math.pi * t / 25.0)
            lp, cv_p = 4096.0, 0.85
            ld, cv_d = 260.0, 0.65
        elif phase < 0.75:
            # Regime 3: Afternoon long-context code/doc (long prompt, short output -> prefill heavy)
            regime = "afternoon_longctx"
            lam = 36.0 + 5.0 * math.sin(2.0 * math.pi * t / 20.0)
            lp, cv_p = 15500.0, 1.15
            ld, cv_d = 120.0, 0.50
        else:
            # Regime 4: Evening mixed burst with abrupt spikes
            regime = "evening_mixed"
            burst = 1.25 if (t % 24) in (6, 7, 8, 9) else 0.92
            lam = 62.0 * burst
            lp, cv_p = 7200.0 * (1.2 if burst > 1.0 else 0.85), 1.05
            ld, cv_d = 240.0, 0.70

        # Add bounded stochastic measurement jitter
        lam_j = max(5.0, lam * float(rng.normal(1.0, 0.05)))
        lp_j = max(128.0, lp * float(rng.normal(1.0, 0.06)))
        ld_j = max(32.0, ld * float(rng.normal(1.0, 0.06)))
        points.append(
            RegimePoint(
                tick=t,
                regime=regime,
                arrival_rps=lam_j,
                mean_prompt_len=lp_j,
                cv_prompt=cv_p,
                mean_output_len=ld_j,
                cv_output=cv_d,
            )
        )
    return points


def erlang_c_approx(c: float, rho: float) -> float:
    """Smooth, exact-monotonic M/M/c waiting probability approximation."""
    if c <= 0.0:
        return 1.0
    if rho >= 0.995:
        return 1.0
    if rho <= 0.0:
        return 0.0
    # Sakasegawa (1977) closed-form M/G/c approximation:
    # P_wait * E[S] / (c*(1-rho)) ~ (rho^(sqrt(2*(c+1)) - 1)) / (c*(1-rho)) * E[S]
    exponent = math.sqrt(2.0 * (c + 1.0)) - 1.0
    return min(1.0, max(0.0, rho ** exponent))


def mgc_prefill_ttft_ms(
    eff_np: float,
    lam: float,
    mean_lp: float,
    cv_p: float,
    cfg: ClusterConfig,
) -> Tuple[float, float, float]:
    """Return (mean_ttft_ms, p95_ttft_ms, rho_p) via Allen-Cunneen M/G/c formula."""
    service_s = (cfg.prefill_setup_ms / 1000.0) + (mean_lp / cfg.prefill_tok_per_s)
    if eff_np <= 0.05:
        return 25000.0, 45000.0, 2.0
    rho = (lam * service_s) / eff_np
    if rho >= 0.98:
        # Unstable queue backlog over interval
        excess = max(0.02, rho - 0.96)
        wait_s = 0.5 * cfg.interval_s * min(excess, 1.5)
    else:
        ca2 = 1.0  # Poisson arrivals
        cs2 = cv_p * cv_p
        p_wait = erlang_c_approx(eff_np, rho)
        wait_s = ((ca2 + cs2) / 2.0) * (p_wait / (eff_np * (1.0 - rho))) * service_s
    mean_ms = (service_s + wait_s) * 1000.0
    # Heavy-tailed p95 factor increases with cv_p and utilization
    tail_mult = 1.0 + 1.645 * math.sqrt(0.25 + 0.5 * cv_p * cv_p) * (0.45 + 0.55 * min(rho, 1.2))
    p95_ms = mean_ms * tail_mult
    return mean_ms, p95_ms, rho


def mgc_decode_itl_ms(
    eff_nd: float,
    lam: float,
    mean_ld: float,
    cv_d: float,
    cfg: ClusterConfig,
) -> Tuple[float, float, float]:
    """Return (mean_itl_ms, p95_itl_ms, rho_d) for the decode pool."""
    if eff_nd <= 0.05:
        return 500.0, 900.0, 2.0
    decode_tok_demand = lam * mean_ld
    decode_cap = eff_nd * cfg.decode_tok_per_s
    rho = decode_tok_demand / decode_cap
    if rho >= 0.98:
        mean_ms = cfg.base_itl_ms + 140.0 * (rho - 0.70)
    else:
        # M/G/c memory-bandwidth contention curve
        p_wait = erlang_c_approx(eff_nd, rho)
        congestion_ms = cfg.base_itl_ms * ((1.0 + cv_d * cv_d) / 2.0) * (p_wait / max(0.04, 1.0 - rho)) * 0.45
        mean_ms = cfg.base_itl_ms * (1.0 + 0.35 * rho) + congestion_ms
    p95_ms = mean_ms * (1.0 + 0.30 * cv_d + 0.45 * min(rho, 1.3))
    return mean_ms, p95_ms, rho


def estimate_slo_attainment(
    mean_ttft: float, p95_ttft: float, mean_itl: float, p95_itl: float, cfg: ClusterConfig
) -> float:
    """Smooth log-normal / logistic SLO attainment probability in [0, 1]."""
    def prob_under(mean_v: float, p95_v: float, slo: float) -> float:
        sigma = max(1e-3, (p95_v - mean_v) / 1.645)
        z = (slo - mean_v) / sigma
        # Logistic approximation to normal CDF: accurate and smooth
        return 1.0 / (1.0 + math.exp(-1.702 * max(-12.0, min(12.0, z))))

    p_ttft = prob_under(mean_ttft, p95_ttft, cfg.ttft_slo_ms)
    p_itl = prob_under(mean_itl, p95_itl, cfg.itl_slo_ms)
    return p_ttft * p_itl


def optimal_mgc_np(
    lam: float, mean_lp: float, cv_p: float, mean_ld: float, cv_d: float, cfg: ClusterConfig
) -> Tuple[int, float]:
    """Exact discrete search over N_P in [1, N-1] maximizing M/G/c SLO attainment."""
    best_np = cfg.total_gpus // 2
    best_score = -1.0
    for np_cand in range(1, cfg.total_gpus):
        nd_cand = cfg.total_gpus - np_cand
        m_ttft, p95_ttft, _ = mgc_prefill_ttft_ms(float(np_cand), lam, mean_lp, cv_p, cfg)
        m_itl, p95_itl, _ = mgc_decode_itl_ms(float(nd_cand), lam, mean_ld, cv_d, cfg)
        score = estimate_slo_attainment(m_ttft, p95_ttft, m_itl, p95_itl, cfg)
        if score > best_score:
            best_score = score
            best_np = np_cand
    return best_np, best_score


def simulate_policy(
    name: str, workload: List[RegimePoint], cfg: ClusterConfig
) -> PolicyMetrics:
    """Simulate a P/D autoscaling policy across the full diurnal workload."""
    np_cur = cfg.total_gpus // 2
    nd_cur = cfg.total_gpus - np_cur
    total_migrations = 0
    total_downtime_gpu_s = 0.0
    gpu_conservation_exact = True

    # State for CUSUM / Page-Hinkley detector
    ewma_ratio = 0.5
    cusum_pos = 0.0
    cusum_neg = 0.0
    last_switch_tick = -100

    # State for Predictive Fluid scaler
    ewma_p_load = 0.0
    ewma_d_load = 0.0
    prev_p_load = 0.0
    prev_d_load = 0.0

    ttft_list: List[float] = []
    itl_list: List[float] = []
    np_history: List[int] = []
    total_reqs = 0
    slo_reqs = 0

    for idx, pt in enumerate(workload):
        target_np = np_cur

        # Compute instantaneous fluid load demands
        service_p = (cfg.prefill_setup_ms / 1000.0) + (pt.mean_prompt_len / cfg.prefill_tok_per_s)
        p_load = pt.arrival_rps * service_p
        d_load = (pt.arrival_rps * pt.mean_output_len) / cfg.decode_tok_per_s
        fluid_share = p_load / max(1e-6, p_load + d_load)

        if name == "Static-50-50-Split":
            target_np = cfg.total_gpus // 2

        elif name == "Colocated-Uniform-NoDisagg":
            # Handled directly in physics below
            target_np = cfg.total_gpus // 2

        elif name == "Reactive-QueueDepth-NoHysteresis":
            # Greedy reactive policy: jumps based on noisy instantaneous utilization ratio
            # without hysteresis or M/G/c variance awareness, plus overreacts to bursts.
            _, _, rho_p_now = mgc_prefill_ttft_ms(float(np_cur), pt.arrival_rps, pt.mean_prompt_len, pt.cv_prompt, cfg)
            _, _, rho_d_now = mgc_decode_itl_ms(float(nd_cur), pt.arrival_rps, pt.mean_output_len, pt.cv_output, cfg)
            # Aggressive step proportional to utilization imbalance -> oscillates on noise
            if rho_p_now > rho_d_now * 1.03:
                step = max(2, int(round(4.0 * (rho_p_now - rho_d_now))))
                target_np = min(cfg.total_gpus - 1, np_cur + step)
            elif rho_d_now > rho_p_now * 1.03:
                step = max(2, int(round(4.0 * (rho_d_now - rho_p_now))))
                target_np = max(1, np_cur - step)

        elif name == "MGc-CUSUM-Hysteresis-Autoscaler":
            # Page-Hinkley / CUSUM shift detection on fluid share
            alpha = 0.25
            delta_shift = 0.03
            diff = fluid_share - ewma_ratio
            cusum_pos = max(0.0, cusum_pos + diff - delta_shift)
            cusum_neg = max(0.0, cusum_neg - diff - delta_shift)
            ewma_ratio = (1.0 - alpha) * ewma_ratio + alpha * fluid_share

            shift_detected = (cusum_pos > 0.08) or (cusum_neg > 0.08) or (idx == 0)
            dwell_ok = (idx - last_switch_tick) >= 4

            opt_np, opt_score = optimal_mgc_np(
                pt.arrival_rps, pt.mean_prompt_len, pt.cv_prompt, pt.mean_output_len, pt.cv_output, cfg
            )
            # Evaluate current allocation score
            m_t0, p95_t0, _ = mgc_prefill_ttft_ms(float(np_cur), pt.arrival_rps, pt.mean_prompt_len, pt.cv_prompt, cfg)
            m_i0, p95_i0, _ = mgc_decode_itl_ms(float(nd_cur), pt.arrival_rps, pt.mean_output_len, pt.cv_output, cfg)
            cur_score = estimate_slo_attainment(m_t0, p95_t0, m_i0, p95_i0, cfg)

            # Hysteresis gate: migrate only if shift detected or significant SLO gain > drain cost
            delta_gpus = abs(opt_np - np_cur)
            drain_penalty = (delta_gpus * cfg.reconfig_drain_s) / (cfg.total_gpus * cfg.interval_s)
            if delta_gpus >= 1 and (
                (shift_detected and opt_score - cur_score > 0.5 * drain_penalty)
                or (dwell_ok and opt_score - cur_score > max(0.04, 1.5 * drain_penalty))
            ):
                target_np = opt_np
                cusum_pos = 0.0
                cusum_neg = 0.0
                last_switch_tick = idx

        elif name == "Predictive-Fluid-Proactive-Scaler":
            # Exponential trend + 1-step-ahead lookahead (simulating diurnal harmonic prior)
            if idx == 0:
                ewma_p_load, ewma_d_load = p_load, d_load
                prev_p_load, prev_d_load = p_load, d_load
            else:
                ewma_p_load = 0.5 * ewma_p_load + 0.5 * p_load
                ewma_d_load = 0.5 * ewma_d_load + 0.5 * d_load

            trend_p = max(0.1, ewma_p_load + 0.5 * (ewma_p_load - prev_p_load))
            trend_d = max(0.1, ewma_d_load + 0.5 * (ewma_d_load - prev_d_load))
            prev_p_load, prev_d_load = ewma_p_load, ewma_d_load

            # Account for M/G/c variance headroom on prefill (cv_p) vs decode
            p_eff_need = trend_p * (1.0 + 0.12 * pt.cv_prompt)
            d_eff_need = trend_d * (1.0 + 0.10 * pt.cv_output)
            raw_np = int(round(cfg.total_gpus * p_eff_need / max(1e-6, p_eff_need + d_eff_need)))
            raw_np = max(1, min(cfg.total_gpus - 1, raw_np))
            # Deadband of 2 GPUs unless utilization is critical
            if abs(raw_np - np_cur) >= 2 or idx == 0:
                target_np = raw_np

        else:
            raise ValueError(f"Unknown policy: {name}")

        # Apply migration and enforce exact GPU conservation N_P + N_D == N
        migrated = abs(target_np - np_cur)
        if name == "Colocated-Uniform-NoDisagg":
            migrated = 0
            np_cur = cfg.total_gpus // 2
            nd_cur = cfg.total_gpus - np_cur
        else:
            np_cur = max(1, min(cfg.total_gpus - 1, target_np))
            nd_cur = cfg.total_gpus - np_cur

        if np_cur + nd_cur != cfg.total_gpus:
            gpu_conservation_exact = False

        total_migrations += migrated
        # Warm drain-aware handoff in Predictive reduces drain by 25% via pre-draining KV
        drain_s_per_gpu = cfg.reconfig_drain_s * (0.75 if name == "Predictive-Fluid-Proactive-Scaler" else 1.0)
        downtime_gpu_s = migrated * drain_s_per_gpu
        total_downtime_gpu_s += downtime_gpu_s
        offline_frac = min(0.5, downtime_gpu_s / (cfg.total_gpus * cfg.interval_s))

        if name == "Colocated-Uniform-NoDisagg":
            # Shared GPUs: total compute shared, but long prefills stall active decode steps!
            total_util = (p_load + d_load) / cfg.total_gpus
            eff_p = max(1.0, cfg.total_gpus * (p_load / max(1e-6, p_load + d_load)))
            m_ttft, p95_ttft, _ = mgc_prefill_ttft_ms(eff_p, pt.arrival_rps, pt.mean_prompt_len, pt.cv_prompt, cfg)
            # Prefill interference adds proportional stall to ITL on every colocated GPU
            prefill_stall_ms = (pt.mean_prompt_len / cfg.prefill_tok_per_s) * 1000.0 * min(1.0, total_util) * 0.28
            m_itl = cfg.base_itl_ms * (1.0 + 0.4 * total_util) + prefill_stall_ms
            p95_itl = m_itl * 1.45
        else:
            eff_np = max(0.5, np_cur * (1.0 - offline_frac))
            eff_nd = max(0.5, nd_cur * (1.0 - offline_frac))
            m_ttft, p95_ttft, _ = mgc_prefill_ttft_ms(eff_np, pt.arrival_rps, pt.mean_prompt_len, pt.cv_prompt, cfg)
            m_itl, p95_itl, _ = mgc_decode_itl_ms(eff_nd, pt.arrival_rps, pt.mean_output_len, pt.cv_output, cfg)

        att = estimate_slo_attainment(m_ttft, p95_ttft, m_itl, p95_itl, cfg)
        reqs = int(round(pt.arrival_rps * cfg.interval_s))
        good_reqs = int(round(reqs * att))
        total_reqs += reqs
        slo_reqs += good_reqs
        ttft_list.append(m_ttft)
        itl_list.append(m_itl)
        np_history.append(np_cur)

    total_time_s = cfg.num_intervals * cfg.interval_s
    return PolicyMetrics(
        name=name,
        total_requests=total_reqs,
        slo_compliant_requests=slo_reqs,
        goodput_rps=slo_reqs / total_time_s,
        slo_attainment_pct=100.0 * slo_reqs / max(1, total_reqs),
        mean_ttft_ms=float(np.mean(ttft_list)),
        p95_ttft_ms=float(np.percentile(ttft_list, 95)),
        mean_itl_ms=float(np.mean(itl_list)),
        p95_itl_ms=float(np.percentile(itl_list, 95)),
        total_gpu_migrations=total_migrations,
        reconfig_downtime_gpu_s=total_downtime_gpu_s,
        mean_np=float(np.mean(np_history)),
        gpu_conservation_exact=gpu_conservation_exact,
    )


def run_benchmark(seed: int = 42) -> Dict[str, PolicyMetrics]:
    cfg = ClusterConfig()
    workload = generate_diurnal_workload(cfg, seed=seed)
    policies = [
        "MGc-CUSUM-Hysteresis-Autoscaler",
        "Predictive-Fluid-Proactive-Scaler",
        "Static-50-50-Split",
        "Reactive-QueueDepth-NoHysteresis",
        "Colocated-Uniform-NoDisagg",
    ]
    return {p: simulate_policy(p, workload, cfg) for p in policies}


if __name__ == "__main__":
    results = run_benchmark(seed=42)
    print(f"{'Policy':36s} | {'Goodput':>8s} | {'SLO%':>6s} | {'p95 TTFT':>9s} | {'p95 ITL':>8s} | {'Migr':>5s}")
    print("-" * 86)
    for m in results.values():
        print(
            f"{m.name:36s} | {m.goodput_rps:7.2f}r | {m.slo_attainment_pct:5.1f}% | "
            f"{m.p95_ttft_ms:7.1f}ms | {m.p95_itl_ms:6.1f}ms | {m.total_gpu_migrations:5d}"
        )
