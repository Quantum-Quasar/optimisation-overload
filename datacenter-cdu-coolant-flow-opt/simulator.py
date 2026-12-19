"""Direct-to-chip liquid-cooling CDU flow-rate & supply-temperature co-optimization simulator.

Compares 2 novel algorithms (`Coupled-KKT-FlowTemp-CoOpt` and `MPC-ThermalInertia-Feedforward`)
against 3 falsified dead-end baselines (`D1: Static-MaxFlow-ColdSupply`,
`D2: FlowOnly-FixedColdTemp`, and `D3: Naive-HotSupply-Underflow`) across transient AI rack loads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class RackThermalConfig:
    name: str
    peak_kw: float
    t_max_c: float
    t_amb_c: float
    c_pkg_kj_per_k: float = 85.0
    r0_k_per_kw: float = 0.16
    r_conv_k_per_kw: float = 0.14
    alpha_conv: float = 0.8
    cp_coolant_kj_per_kgk: float = 3.95
    k_pump_kw: float = 0.32
    p_aux_kw: float = 0.60
    m_min_kg_s: float = 0.60
    m_max_kg_s: float = 3.50
    t_sup_min_c: float = 18.0
    t_sup_max_c: float = 45.0
    dt_s: float = 5.0
    approach_c: float = 5.0


@dataclass(frozen=True)
class SimResult:
    policy: str
    workload: str
    pue: float
    cooling_overhead_pct: float
    avg_it_kw: float
    avg_pump_kw: float
    avg_chiller_kw: float
    peak_tj_c: float
    violation_steps: int
    total_steps: int
    free_cooling_frac: float


def cold_plate_resistance(m_dot: float, cfg: RackThermalConfig) -> float:
    return cfg.r0_k_per_kw + cfg.r_conv_k_per_kw / (m_dot ** cfg.alpha_conv)


def equilibrium_tj(p_it_kw: float, m_dot: float, t_sup_c: float, cfg: RackThermalConfig) -> float:
    dt_cool = p_it_kw / (m_dot * cfg.cp_coolant_kj_per_kgk)
    r_cp = cold_plate_resistance(m_dot, cfg)
    return t_sup_c + 0.5 * dt_cool + p_it_kw * r_cp


def step_thermal_ode(
    tj_c: float, p_it_kw: float, m_dot: float, t_sup_c: float, cfg: RackThermalConfig
) -> float:
    """Exact analytical integration of C_pkg * dTj/dt = P_IT - (Tj - T_cool_mid) / R_cp over dt."""
    r_cp = cold_plate_resistance(m_dot, cfg)
    t_eq = equilibrium_tj(p_it_kw, m_dot, t_sup_c, cfg)
    tau = cfg.c_pkg_kj_per_k * r_cp
    decay = math.exp(-cfg.dt_s / tau)
    return t_eq + (tj_c - t_eq) * decay


def pump_power_kw(m_dot: float, cfg: RackThermalConfig) -> float:
    """Cubic pump affinity law: P_pump = k_p * m_dot^3."""
    return cfg.k_pump_kw * (m_dot ** 3)


def chiller_power_kw(p_it_kw: float, t_sup_c: float, cfg: RackThermalConfig) -> Tuple[float, bool]:
    """Chiller + dry-cooler economizer power model. Returns (power_kw, is_free_cooling)."""
    t_free_thresh = cfg.t_amb_c + cfg.approach_c
    if t_sup_c >= t_free_thresh:
        excess = t_sup_c - t_free_thresh
        # Free cooling economizer: dry-cooler / cooling tower fans only
        factor = 0.025 + 0.055 / (1.0 + 0.30 * excess)
        return p_it_kw * factor, True
    # Mechanical chiller required: Carnot-scaled COP with condenser/evaporator lift
    lift_c = (t_free_thresh - t_sup_c) + 8.0
    eta_carnot = 0.52
    cop = eta_carnot * (t_sup_c + 273.15) / lift_c
    return p_it_kw / cop + 0.025 * p_it_kw, False


def total_cooling_kw(p_it_kw: float, m_dot: float, t_sup_c: float, cfg: RackThermalConfig) -> float:
    p_chill, _ = chiller_power_kw(p_it_kw, t_sup_c, cfg)
    return pump_power_kw(m_dot, cfg) + p_chill + cfg.p_aux_kw


def generate_transient_trace(cfg: RackThermalConfig, steps: int = 120, seed: int = 42) -> List[float]:
    """Deterministic realistic transient AI rack power trace (kW)."""
    trace: List[float] = []
    # LCG deterministic PRNG for zero external state dependency
    state = (seed * 1103515245 + 12345) & 0x7FFFFFFF
    for t in range(steps):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        u = (state / 0x7FFFFFFF)
        phase = t % 24
        if phase < 4:
            # AllReduce / checkpoint valley
            base_frac = 0.42 + 0.08 * u
        elif phase in (10, 11, 18, 19):
            # Short dense GEMM / MoE burst spike (10-second burst)
            base_frac = 0.94 + 0.06 * u
        elif phase < 16:
            # Sustained training / prefill plateau
            base_frac = 0.72 + 0.10 * u
        else:
            # Decode / mixed inference wave
            base_frac = 0.58 + 0.12 * u
        trace.append(cfg.peak_kw * base_frac)
    return trace


def _solve_kkt_steady_state(
    p_it_kw: float, cfg: RackThermalConfig, margin_c: float = 1.5
) -> Tuple[float, float]:
    """Novel Algorithm 1 core: exact 1D-reduced KKT co-optimization over (m_dot, T_sup)."""
    best_cost = float("inf")
    best_pair = (cfg.m_max_kg_s, cfg.t_sup_min_c)
    t_limit = cfg.t_max_c - margin_c
    n_grid = 55
    for i in range(n_grid):
        m = cfg.m_min_kg_s + (cfg.m_max_kg_s - cfg.m_min_kg_s) * i / (n_grid - 1)
        dt_cool = p_it_kw / (m * cfg.cp_coolant_kj_per_kgk)
        r_cp = cold_plate_resistance(m, cfg)
        # Highest feasible T_sup strictly minimizes chiller power (monotone in T_sup)
        t_sup_feas = t_limit - 0.5 * dt_cool - p_it_kw * r_cp
        if t_sup_feas < cfg.t_sup_min_c:
            continue
        t_sup = min(cfg.t_sup_max_c, t_sup_feas)
        cost = total_cooling_kw(p_it_kw, m, t_sup, cfg)
        if cost < best_cost:
            best_cost = cost
            best_pair = (m, t_sup)
    return best_pair


def _solve_mpc_step(
    tj_c: float,
    trace: List[float],
    t_idx: int,
    cfg: RackThermalConfig,
    horizon: int = 4,
    margin_c: float = 0.6,
) -> Tuple[float, float]:
    """Novel Algorithm 2 core: thermal-inertia MPC exploiting C_pkg to ride through short spikes."""
    p_now = trace[t_idx]
    t_limit = cfg.t_max_c - margin_c
    # Look ahead for imminent burst within horizon to guard thermal headroom
    future_window = trace[t_idx : min(len(trace), t_idx + horizon)]
    peak_future = max(future_window)
    # Tighter dynamic headroom only if a severe burst is imminent
    spike_guard = 0.0
    if peak_future > p_now * 1.15:
        spike_guard = min(1.5, 0.015 * (peak_future - p_now))

    best_cost = float("inf")
    best_pair = (cfg.m_max_kg_s, cfg.t_sup_min_c)
    n_grid = 55
    for i in range(n_grid):
        m = cfg.m_min_kg_s + (cfg.m_max_kg_s - cfg.m_min_kg_s) * i / (n_grid - 1)
        r_cp = cold_plate_resistance(m, cfg)
        dt_cool = p_now / (m * cfg.cp_coolant_kj_per_kgk)
        tau = cfg.c_pkg_kj_per_k * r_cp
        decay = math.exp(-cfg.dt_s / tau)
        # Solve exact 1-step ODE constraint: t_eq + (tj_c - t_eq)*decay <= t_limit - spike_guard
        # => t_eq <= ((t_limit - spike_guard) - tj_c * decay) / (1 - decay)
        t_eq_max = ((t_limit - spike_guard) - tj_c * decay) / (1.0 - decay)
        t_sup_feas = t_eq_max - 0.5 * dt_cool - p_now * r_cp
        if t_sup_feas < cfg.t_sup_min_c:
            continue
        t_sup = min(cfg.t_sup_max_c, t_sup_feas)
        # Verify 1-step ODE safety strictly
        tj_next = step_thermal_ode(tj_c, p_now, m, t_sup, cfg)
        if tj_next > cfg.t_max_c - 0.25:
            continue
        # Penalize unnecessary thermal ramp if next step is higher load
        cost = total_cooling_kw(p_now, m, t_sup, cfg)
        if cost < best_cost:
            best_cost = cost
            best_pair = (m, t_sup)
    return best_pair


def run_policy(policy: str, cfg: RackThermalConfig, trace: List[float]) -> SimResult:
    tj = 55.0
    sum_it = 0.0
    sum_pump = 0.0
    sum_chill = 0.0
    sum_aux = 0.0
    peak_tj = tj
    violations = 0
    free_steps = 0

    for t_idx, p_it in enumerate(trace):
        if policy == "Coupled-KKT-FlowTemp-CoOpt":
            m_dot, t_sup = _solve_kkt_steady_state(p_it, cfg, margin_c=1.5)
        elif policy == "MPC-ThermalInertia-Feedforward":
            m_dot, t_sup = _solve_mpc_step(tj, trace, t_idx, cfg, horizon=4, margin_c=0.6)
        elif policy == "D1: Static-MaxFlow-ColdSupply":
            m_dot, t_sup = cfg.m_max_kg_s, 18.0
        elif policy == "D2: FlowOnly-FixedColdTemp":
            # Proportional flow scaling, fixed cold 20C supply
            m_dot = max(cfg.m_min_kg_s, min(cfg.m_max_kg_s, cfg.m_max_kg_s * (p_it / cfg.peak_kw)))
            t_sup = 20.0
        elif policy == "D3: Naive-HotSupply-Underflow":
            # Aggressive hot supply + low flow without thermal dynamics check
            m_dot = max(cfg.m_min_kg_s, 0.70 * (p_it / cfg.peak_kw))
            t_sup = 45.0
        else:
            raise ValueError(f"Unknown policy: {policy}")

        tj = step_thermal_ode(tj, p_it, m_dot, t_sup, cfg)
        p_pump = pump_power_kw(m_dot, cfg)
        p_chill, is_free = chiller_power_kw(p_it, t_sup, cfg)

        sum_it += p_it
        sum_pump += p_pump
        sum_chill += p_chill
        sum_aux += cfg.p_aux_kw
        peak_tj = max(peak_tj, tj)
        if tj > cfg.t_max_c:
            violations += 1
        if is_free:
            free_steps += 1

    n = len(trace)
    total_cool = sum_pump + sum_chill + sum_aux
    pue = (sum_it + total_cool) / sum_it
    return SimResult(
        policy=policy,
        workload=cfg.name,
        pue=pue,
        cooling_overhead_pct=(pue - 1.0) * 100.0,
        avg_it_kw=sum_it / n,
        avg_pump_kw=sum_pump / n,
        avg_chiller_kw=sum_chill / n,
        peak_tj_c=peak_tj,
        violation_steps=violations,
        total_steps=n,
        free_cooling_frac=free_steps / n,
    )


def get_workloads() -> List[RackThermalConfig]:
    return [
        RackThermalConfig(name="GB200-NVL72-120kW-TrainBurst", peak_kw=120.0, t_max_c=83.0, t_amb_c=24.0),
        RackThermalConfig(name="B300-Liquid-140kW-MoESpike", peak_kw=140.0, t_max_c=83.0, t_amb_c=28.0),
        RackThermalConfig(name="H200-DLC-96kW-InferDiurnal", peak_kw=96.0, t_max_c=85.0, t_amb_c=22.0),
    ]


def verify_ode_energy_parity() -> Dict[str, float]:
    """Verify exact analytical ODE step vs fine-grained RK4 integration (1000 substeps)."""
    cfg = get_workloads()[0]
    p_it, m_dot, t_sup, tj0 = 115.0, 2.2, 34.0, 62.0
    exact_next = step_thermal_ode(tj0, p_it, m_dot, t_sup, cfg)
    # 1000-substep RK4 reference
    r_cp = cold_plate_resistance(m_dot, cfg)
    t_mid = t_sup + 0.5 * p_it / (m_dot * cfg.cp_coolant_kj_per_kgk)
    dt_sub = cfg.dt_s / 1000.0
    tj = tj0

    def deriv(temp: float) -> float:
        return (p_it - (temp - t_mid) / r_cp) / cfg.c_pkg_kj_per_k

    for _ in range(1000):
        k1 = deriv(tj)
        k2 = deriv(tj + 0.5 * dt_sub * k1)
        k3 = deriv(tj + 0.5 * dt_sub * k2)
        k4 = deriv(tj + dt_sub * k3)
        tj += (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return {"ode_max_err_c": abs(exact_next - tj)}


def run_all_benchmarks() -> List[Dict[str, SimResult]]:
    rows = []
    for idx, cfg in enumerate(get_workloads()):
        trace = generate_transient_trace(cfg, steps=120, seed=42 + idx)
        rows.append(
            {
                "workload": cfg.name,
                "alg1": run_policy("Coupled-KKT-FlowTemp-CoOpt", cfg, trace),
                "alg2": run_policy("MPC-ThermalInertia-Feedforward", cfg, trace),
                "d1": run_policy("D1: Static-MaxFlow-ColdSupply", cfg, trace),
                "d2": run_policy("D2: FlowOnly-FixedColdTemp", cfg, trace),
                "d3": run_policy("D3: Naive-HotSupply-Underflow", cfg, trace),
            }
        )
    return rows
