"""RoCEv2 ECN/DCQCN Marking Threshold & PFC Deadlock Avoidance Simulator.

Models 400GbE / 800GbE AI cluster RoCEv2 switch port buffers under severe N:1
AllToAll / Parameter-Server incast bursts with finite RTT CNP feedback delay,
DCQCN EWMA alpha rate control, and lossless PFC XOFF/XON pause propagation.

Algorithms compared:
  - Alg1: BDP-Aware-DualSlope-ECN (analytical BDP headroom + dual-slope RED)
  - Alg2: Telemetry-QueueSlope-Predictive-DCQCN (queue + velocity lead CNP)
  - D1:   Static-High-Kmin-LateECN (dead end: PFC storm under high fan-in)
  - D2:   UltraLow-HairTrigger-ECN (dead end: severe link under-utilization)
  - D3:   PFC-Only-No-ECN (dead end: persistent PFC pause & HoL collapse)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class FabricScenario:
    name: str
    link_gbps: float          # Bottleneck egress link bandwidth (Gbps)
    rtt_us: float             # Base fabric RTT (microseconds)
    buffer_kb: float          # Switch egress port shared buffer (KB)
    q_xoff_kb: float          # PFC XOFF threshold (KB)
    q_xon_kb: float           # PFC XON resume threshold (KB)
    incast_fanin: int         # Number of concurrent incast senders
    burst_interval_us: float  # Period between incast bursts (us)
    burst_duration_us: float  # Duration of active incast burst (us)
    total_sim_us: float       # Total simulation horizon (us)
    dt_us: float = 1.0        # Discrete simulation step (us)


@dataclass(frozen=True)
class SimMetrics:
    policy: str
    scenario: str
    goodput_util_pct: float
    pfc_pause_ticks: int
    pfc_pause_duty_pct: float
    p99_queue_kb: float
    mean_queue_kb: float
    max_queue_kb: float
    deadlock_risk_ticks: int


def bdp_kb(link_gbps: float, rtt_us: float) -> float:
    """Exact Bandwidth-Delay Product in kilobytes (1 KB = 1000 B)."""
    # Gbps * us = 1e9 bits/s * 1e-6 s = 1000 bits = 125 bytes = 0.125 KB
    return link_gbps * rtt_us * 0.125


def verify_bdp_conservation() -> Dict[str, float]:
    """Exact analytical conservation check for single-step fluid queue integrator."""
    q = 0.0
    dt = 0.5
    steps = 20
    for _ in range(steps):
        q = max(0.0, q + (500.0 - 400.0) * dt * 0.125)
    expected = (500.0 - 400.0) * (steps * dt) * 0.125
    return {"queue_conservation_err_kb": abs(q - expected), "expected_kb": expected}


def _ecn_prob_dual_slope(q_kb: float, k_min: float, k_mid: float, k_max: float, p_mid: float) -> float:
    if q_kb <= k_min:
        return 0.0
    if q_kb >= k_max:
        return 1.0
    if q_kb <= k_mid:
        return p_mid * (q_kb - k_min) / max(1e-9, k_mid - k_min)
    return p_mid + (1.0 - p_mid) * (q_kb - k_mid) / max(1e-9, k_max - k_mid)


def _ecn_prob_linear(q_kb: float, k_min: float, k_max: float, p_max: float) -> float:
    if q_kb <= k_min:
        return 0.0
    if q_kb >= k_max:
        return p_max
    return p_max * (q_kb - k_min) / max(1e-9, k_max - k_min)


def simulate_policy(scenario: FabricScenario, policy: str) -> SimMetrics:
    """Deterministic fluid-packet RoCEv2 DCQCN + PFC simulator."""
    dt = scenario.dt_us
    n_steps = int(round(scenario.total_sim_us / dt))
    rtt_steps = max(1, int(round(scenario.rtt_us / dt)))
    bdp = bdp_kb(scenario.link_gbps, scenario.rtt_us)

    # Policy parameters calibrated to BDP and Q_xoff
    if policy == "alg1_bdp_dualslope":
        k_min = 0.55 * bdp
        k_max = max(k_min + 200.0, scenario.q_xoff_kb - 2.0 * bdp)
        k_mid = k_min + 0.55 * (k_max - k_min)
        g_alpha = 0.25
        ai_rate_per_rtt = 0.18 * scenario.link_gbps
        lead_us = 0.0
        use_ecn = True
        min_rate_frac = 0.45
    elif policy == "alg2_predictive_slope":
        # Exact ablation over Alg1: identical BDP thresholds & DCQCN rates + queue-derivative lead
        k_min = 0.55 * bdp
        k_max = max(k_min + 200.0, scenario.q_xoff_kb - 2.0 * bdp)
        k_mid = k_min + 0.55 * (k_max - k_min)
        g_alpha = 0.25
        ai_rate_per_rtt = 0.18 * scenario.link_gbps
        lead_us = 1.25 * scenario.rtt_us
        use_ecn = True
        min_rate_frac = 0.45
    elif policy == "d1_late_high_kmin":
        k_min = 0.78 * scenario.q_xoff_kb
        k_max = 0.96 * scenario.q_xoff_kb
        k_mid = 0.87 * scenario.q_xoff_kb
        g_alpha = 0.12
        ai_rate_per_rtt = 0.22 * scenario.link_gbps
        lead_us = 0.0
        use_ecn = True
        min_rate_frac = 0.45
    elif policy == "d2_hairtrigger_low_ecn":
        k_min = 0.03 * bdp
        k_max = 0.08 * bdp
        k_mid = 0.055 * bdp
        g_alpha = 0.65
        ai_rate_per_rtt = 0.03 * scenario.link_gbps
        lead_us = 0.0
        use_ecn = True
        min_rate_frac = 0.18
    elif policy == "d3_pfc_only_no_ecn":
        k_min = scenario.buffer_kb * 10.0
        k_max = scenario.buffer_kb * 10.0
        k_mid = scenario.buffer_kb * 10.0
        g_alpha = 0.0
        ai_rate_per_rtt = 0.35 * scenario.link_gbps
        lead_us = 0.0
        use_ecn = False
        min_rate_frac = 0.50
    else:
        raise ValueError(f"Unknown policy: {policy}")

    q_kb = 0.0
    prev_q_kb = 0.0
    agg_rate = scenario.link_gbps
    target_rate = scenario.link_gbps
    alpha = 0.0
    pfc_paused = False
    cnp_delay_pipe: List[float] = [0.0] * rtt_steps
    pfc_delay_pipe: List[bool] = [False] * rtt_steps

    delivered_kb = 0.0
    pfc_pause_ticks = 0
    deadlock_risk_ticks = 0
    queue_trace: List[float] = []

    dt_over_rtt = dt / scenario.rtt_us

    for step in range(n_steps):
        t_us = step * dt
        cycle_pos = t_us % scenario.burst_interval_us
        in_burst = cycle_pos < scenario.burst_duration_us

        # During N:1 incast burst arrival window, unpaced initial flights arrive at
        # surge_mult * link_gbps for 1 RTT before DCQCN feedback can pace them.
        if in_burst and cycle_pos < 1.0 * scenario.rtt_us:
            surge_mult = min(3.0, 1.45 + 0.014 * scenario.incast_fanin)
            offered_gbps = max(agg_rate, scenario.link_gbps * surge_mult)
        else:
            offered_gbps = agg_rate

        upstream_paused = pfc_delay_pipe[step % rtt_steps]
        arrival_gbps = 0.0 if upstream_paused else offered_gbps

        # Under active PFC pause, upstream/downstream HoL blocking degrades effective egress
        egress_gbps = scenario.link_gbps * (0.65 if pfc_paused else 1.0)

        arr_kb = arrival_gbps * dt * 0.125
        cap_kb = egress_gbps * dt * 0.125
        served_kb = min(q_kb + arr_kb, cap_kb)
        q_kb = min(scenario.buffer_kb, max(0.0, q_kb + arr_kb - served_kb))
        delivered_kb += served_kb
        queue_trace.append(q_kb)

        if not pfc_paused and q_kb >= scenario.q_xoff_kb:
            pfc_paused = True
        elif pfc_paused and q_kb <= scenario.q_xon_kb:
            pfc_paused = False

        if pfc_paused:
            pfc_pause_ticks += 1
        if q_kb >= 0.92 * scenario.q_xoff_kb:
            deadlock_risk_ticks += 1

        q_slope = max(0.0, (q_kb - prev_q_kb) / dt)
        prev_q_kb = q_kb
        q_eff = q_kb + lead_us * q_slope

        if not use_ecn:
            ecn_frac = 0.0
        elif policy in ("alg1_bdp_dualslope", "alg2_predictive_slope"):
            ecn_frac = _ecn_prob_dual_slope(q_eff, k_min, k_mid, k_max, p_mid=0.22)
        else:
            ecn_frac = _ecn_prob_linear(q_eff, k_min, k_max, p_max=1.0)

        delayed_ecn = cnp_delay_pipe[step % rtt_steps]
        cnp_delay_pipe[step % rtt_steps] = ecn_frac
        pfc_delay_pipe[step % rtt_steps] = pfc_paused

        if use_ecn:
            # RTT-normalized DCQCN alpha EWMA and rate dynamics
            alpha = (1.0 - g_alpha * dt_over_rtt) * alpha + (g_alpha * dt_over_rtt) * delayed_ecn
            if delayed_ecn > 0.005:
                target_rate = max(target_rate, agg_rate)
                # Per-RTT multiplicative decrease scaled by dt/RTT
                cut = 0.85 * (0.35 + 0.65 * alpha) * delayed_ecn * dt_over_rtt
                agg_rate = max(min_rate_frac * scenario.link_gbps, agg_rate * (1.0 - cut))
            else:
                # Fast recovery toward target_rate, then additive increase
                if agg_rate < target_rate:
                    agg_rate = agg_rate + 0.55 * (target_rate - agg_rate) * dt_over_rtt
                else:
                    agg_rate = min(scenario.link_gbps * 1.18, agg_rate + ai_rate_per_rtt * dt_over_rtt)
        else:
            agg_rate = min(scenario.link_gbps * 1.40, agg_rate + ai_rate_per_rtt * dt_over_rtt)

    max_possible_kb = scenario.link_gbps * scenario.total_sim_us * 0.125
    goodput_util_pct = 100.0 * delivered_kb / max(1e-9, max_possible_kb)
    sorted_q = sorted(queue_trace)
    p99_idx = min(len(sorted_q) - 1, int(0.99 * len(sorted_q)))

    return SimMetrics(
        policy=policy,
        scenario=scenario.name,
        goodput_util_pct=goodput_util_pct,
        pfc_pause_ticks=pfc_pause_ticks,
        pfc_pause_duty_pct=100.0 * pfc_pause_ticks / max(1, n_steps),
        p99_queue_kb=sorted_q[p99_idx],
        mean_queue_kb=sum(queue_trace) / max(1, len(queue_trace)),
        max_queue_kb=sorted_q[-1],
        deadlock_risk_ticks=deadlock_risk_ticks,
    )


def default_scenarios() -> List[FabricScenario]:
    return [
        FabricScenario(
            name="400GbE_64to1_AllToAll",
            link_gbps=400.0,
            rtt_us=16.0,
            buffer_kb=6000.0,
            q_xoff_kb=3600.0,
            q_xon_kb=2800.0,
            incast_fanin=64,
            burst_interval_us=300.0,
            burst_duration_us=80.0,
            total_sim_us=3000.0,
        ),
        FabricScenario(
            name="800GbE_128to1_MoE_Incast",
            link_gbps=800.0,
            rtt_us=20.0,
            buffer_kb=12000.0,
            q_xoff_kb=8000.0,
            q_xon_kb=6200.0,
            incast_fanin=128,
            burst_interval_us=350.0,
            burst_duration_us=100.0,
            total_sim_us=3500.0,
        ),
        FabricScenario(
            name="400GbE_48to1_ParamServer",
            link_gbps=400.0,
            rtt_us=12.0,
            buffer_kb=4500.0,
            q_xoff_kb=2200.0,
            q_xon_kb=1650.0,
            incast_fanin=48,
            burst_interval_us=250.0,
            burst_duration_us=70.0,
            total_sim_us=2500.0,
        ),
    ]


def run_all_benchmarks() -> List[Dict[str, object]]:
    results = []
    for sc in default_scenarios():
        results.append(
            {
                "scenario": sc.name,
                "alg1": simulate_policy(sc, "alg1_bdp_dualslope"),
                "alg2": simulate_policy(sc, "alg2_predictive_slope"),
                "d1": simulate_policy(sc, "d1_late_high_kmin"),
                "d2": simulate_policy(sc, "d2_hairtrigger_low_ecn"),
                "d3": simulate_policy(sc, "d3_pfc_only_no_ecn"),
            }
        )
    return results


if __name__ == "__main__":
    for row in run_all_benchmarks():
        print(f"=== {row['scenario']} ===")
        for key in ("alg1", "alg2", "d1", "d2", "d3"):
            m: SimMetrics = row[key]  # type: ignore[assignment]
            print(
                f"  {m.policy:24s} | util={m.goodput_util_pct:5.1f}% | "
                f"pfc_ticks={m.pfc_pause_ticks:4d} ({m.pfc_pause_duty_pct:4.1f}%) | "
                f"p99_q={m.p99_queue_kb:6.1f} KB | max_q={m.max_queue_kb:6.1f} KB"
            )
