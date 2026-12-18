"""
Coupled Thermal-RC Junction-Temperature Dynamics & Temperature-Dependent Leakage Model.

Models silicon junction temperature T(t) via the lumped thermal-RC ODE:
    C_th * dT/dt = P(f, V, T) - (T - T_amb) / R_th

with exponential subthreshold leakage feedback:
    P_leak(V, T) = P_leak_ref * (V(f) / V_ref)^gamma_leak * exp(beta_T * (T - T_ref))

and hardware thermal throttling (PROCHOT) cliffs at T_max = 83.0 C (with hysteresis
release at T_release = 79.0 C), plus Model-Predictive Thermal Control (MPC-Thermal-DVFS).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .gpu_power_model import B200_SXM, H100_SXM, GPUSpec


@dataclass(frozen=True)
class ThermalSpec:
    """Thermal-RC and leakage-feedback parameters for a datacenter GPU."""

    name: str
    r_th_k_per_w: float        # Junction-to-ambient thermal resistance (K/W)
    c_th_j_per_k: float        # Effective die + coldplate thermal capacitance (J/K)
    t_amb_c: float             # Inlet coolant / ambient temperature (C)
    t_ref_c: float             # Reference junction temperature for calibrated P_leak_ref (C)
    t_max_c: float             # Hardware PROCHOT thermal throttling cliff (C)
    t_release_c: float         # Hysteresis release temperature after PROCHOT (C)
    beta_leak_per_k: float     # Subthreshold leakage exponential coefficient (1/K)
    f_throttle_mhz: float      # Hardware PROCHOT fallback SM clock (MHz)

    @property
    def tau_th_s(self) -> float:
        """Thermal RC time constant tau_th = R_th * C_th (seconds)."""
        return self.r_th_k_per_w * self.c_th_j_per_k


# Calibrated to H100 SXM5 (700 W TDP, T_max = 83 C, warm datacenter inlet T_amb = 38 C).
# At 700 W nominal + T_ref=65 C, steady-state T_ss = 38 + 0.074*700 = 89.8 C > 83 C
# (and > 93 C with exponential leakage feedback), so sustained unmodulated 700 W prefill
# crosses the 83 C PROCHOT cliff, whereas MPC-Thermal-DVFS stays smoothly below 83 C.
# beta_leak = ln(2)/25 K^-1 (~2x leakage per 25 C rise, standard TSMC 4N/4NP FinFET).
H100_THERMAL = ThermalSpec(
    name="H100-SXM5-Thermal",
    r_th_k_per_w=0.074,
    c_th_j_per_k=140.0,
    t_amb_c=38.0,
    t_ref_c=65.0,
    t_max_c=83.0,
    t_release_c=79.0,
    beta_leak_per_k=math.log(2.0) / 25.0,
    f_throttle_mhz=900.0,
)

# Calibrated to B200 SXM (1000 W TDP, warm liquid-assisted coldplate, T_max = 83 C, T_amb = 38 C).
B200_THERMAL = ThermalSpec(
    name="B200-SXM-Thermal",
    r_th_k_per_w=0.052,
    c_th_j_per_k=190.0,
    t_amb_c=38.0,
    t_ref_c=65.0,
    t_max_c=83.0,
    t_release_c=79.0,
    beta_leak_per_k=math.log(2.0) / 25.0,
    f_throttle_mhz=900.0,
)


def thermal_power_breakdown(
    gpu: GPUSpec,
    thermal: ThermalSpec,
    f_mhz: float,
    u_sm: float,
    u_mem: float,
    temp_c: float,
    include_temp_leakage: bool = True,
) -> Tuple[float, float, float, float, float]:
    """
    Return (P_total, P_sm_dyn, P_board, P_leak_T, P_hbm) in Watts at junction temperature temp_c.
    At temp_c == thermal.t_ref_c (or include_temp_leakage=False), matches Loop-1 GPUSpec exactly.
    """
    f = max(gpu.f_min_mhz, min(gpu.f_max_mhz, f_mhz))
    u_sm_c = max(0.0, min(1.0, u_sm))
    u_mem_c = max(0.0, min(1.0, u_mem))

    v = gpu.voltage(f)
    f_ghz = f / 1000.0
    act_factor = gpu.alpha_clk + (1.0 - gpu.alpha_clk) * u_sm_c
    p_sm_dyn = gpu.c_eff * act_factor * (v ** 2) * f_ghz

    p_leak_base = gpu.p_leak_ref_w * ((v / gpu.v_ref()) ** gpu.gamma_leak)
    if include_temp_leakage:
        exponent = max(-10.0, min(10.0, thermal.beta_leak_per_k * (temp_c - thermal.t_ref_c)))
        p_leak_t = p_leak_base * math.exp(exponent)
    else:
        p_leak_t = p_leak_base

    p_hbm = gpu.p_hbm_idle_w + u_mem_c * gpu.p_hbm_act_w
    p_total = p_sm_dyn + gpu.p_board_w + p_leak_t + p_hbm
    return p_total, p_sm_dyn, gpu.p_board_w, p_leak_t, p_hbm


def thermal_stability_metrics(
    gpu: GPUSpec,
    thermal: ThermalSpec,
    f_mhz: float,
    temp_c: float,
) -> Dict[str, float]:
    """
    Compute exact linearized thermal-RC stability metrics at (f_mhz, temp_c):
        C_th * d(delta_T)/dt = (beta_T * P_leak(V, T) - 1/R_th) * delta_T
    Stability criterion: rho = beta_T * R_th * P_leak(V, T) < 1.
    """
    _, _, _, p_leak_t, _ = thermal_power_breakdown(
        gpu, thermal, f_mhz, u_sm=1.0, u_mem=0.65, temp_c=temp_c, include_temp_leakage=True
    )
    rho = thermal.beta_leak_per_k * thermal.r_th_k_per_w * p_leak_t
    eigenvalue_per_s = (thermal.beta_leak_per_k * p_leak_t - 1.0 / thermal.r_th_k_per_w) / thermal.c_th_j_per_k
    amp_factor = (1.0 / (1.0 - rho)) if rho < 1.0 else float("inf")
    return {
        "p_leak_w": round(p_leak_t, 3),
        "stability_rho": round(rho, 6),
        "eigenvalue_per_s": round(eigenvalue_per_s, 6),
        "is_stable": float(1.0 if rho < 1.0 else 0.0),
        "feedback_amplification": round(amp_factor, 4) if math.isfinite(amp_factor) else float("inf"),
    }


def step_thermal_rc_rk4(
    gpu: GPUSpec,
    thermal: ThermalSpec,
    temp_c: float,
    f_mhz: float,
    u_sm: float,
    u_mem: float,
    dt_s: float,
    include_temp_leakage: bool = True,
    n_substeps: int = 2,
) -> Tuple[float, float]:
    """
    Integrate C_th * dT/dt = P(f, V, T) - (T - T_amb) / R_th over dt_s using RK4.
    Returns (next_temp_c, avg_power_w).
    """
    if dt_s <= 0.0:
        p0 = thermal_power_breakdown(gpu, thermal, f_mhz, u_sm, u_mem, temp_c, include_temp_leakage)[0]
        return temp_c, p0

    h = dt_s / max(1, n_substeps)
    t_cur = temp_c
    energy_acc = 0.0

    # Precompute temperature-independent terms for speed
    f = max(gpu.f_min_mhz, min(gpu.f_max_mhz, f_mhz))
    u_sm_c = max(0.0, min(1.0, u_sm))
    u_mem_c = max(0.0, min(1.0, u_mem))
    v = gpu.voltage(f)
    p_const = (
        gpu.c_eff * (gpu.alpha_clk + (1.0 - gpu.alpha_clk) * u_sm_c) * (v ** 2) * (f / 1000.0)
        + gpu.p_board_w
        + gpu.p_hbm_idle_w
        + u_mem_c * gpu.p_hbm_act_w
    )
    p_leak_base = gpu.p_leak_ref_w * ((v / gpu.v_ref()) ** gpu.gamma_leak)
    beta = thermal.beta_leak_per_k if include_temp_leakage else 0.0
    inv_r = 1.0 / thermal.r_th_k_per_w
    inv_c = 1.0 / thermal.c_th_j_per_k
    t_amb = thermal.t_amb_c
    t_ref = thermal.t_ref_c

    def _deriv(t_val: float) -> Tuple[float, float]:
        if beta != 0.0:
            exp_arg = max(-10.0, min(10.0, beta * (t_val - t_ref)))
            p_tot = p_const + p_leak_base * math.exp(exp_arg)
        else:
            p_tot = p_const + p_leak_base
        return (p_tot - (t_val - t_amb) * inv_r) * inv_c, p_tot

    for _ in range(max(1, n_substeps)):
        k1, p1 = _deriv(t_cur)
        k2, p2 = _deriv(t_cur + 0.5 * h * k1)
        k3, p3 = _deriv(t_cur + 0.5 * h * k2)
        k4, p4 = _deriv(t_cur + h * k3)
        t_cur = t_cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        energy_acc += (h / 6.0) * (p1 + 2.0 * p2 + 2.0 * p3 + p4)

    return t_cur, energy_acc / dt_s


def max_freq_under_thermal_power_cap(
    gpu: GPUSpec,
    thermal: ThermalSpec,
    p_cap_w: float,
    u_sm: float,
    u_mem: float,
    temp_c: float,
    include_temp_leakage: bool = True,
) -> float:
    """Solve P_total(f, u_sm, u_mem, temp_c) <= p_cap_w via monotone bisection."""
    if thermal_power_breakdown(gpu, thermal, gpu.f_max_mhz, u_sm, u_mem, temp_c, include_temp_leakage)[0] <= p_cap_w:
        return gpu.f_max_mhz
    if thermal_power_breakdown(gpu, thermal, gpu.f_min_mhz, u_sm, u_mem, temp_c, include_temp_leakage)[0] >= p_cap_w:
        return gpu.f_min_mhz
    lo, hi = gpu.f_min_mhz, gpu.f_max_mhz
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if thermal_power_breakdown(gpu, thermal, mid, u_sm, u_mem, temp_c, include_temp_leakage)[0] <= p_cap_w:
            lo = mid
        else:
            hi = mid
    return lo


def mpc_safe_power_envelope(
    thermal: ThermalSpec,
    temp_c: float,
    horizon_s: float,
    temp_margin_c: float = 0.8,
) -> float:
    """
    Exact receding-horizon MPC safe power ceiling P_safe(T_t, H) guaranteeing
    T(t + H) <= T_max - temp_margin_c under the linear RC dynamics:
        P_safe = (T_target - T_amb) / R_th + (T_target - T_t) / (R_th * (1 - exp(-H / tau_th)))
    """
    t_target = thermal.t_max_c - temp_margin_c
    decay = math.exp(-max(1e-6, horizon_s) / thermal.tau_th_s)
    one_minus_decay = max(1e-6, 1.0 - decay)
    p_ss = (t_target - thermal.t_amb_c) / thermal.r_th_k_per_w
    p_transient = (t_target - temp_c) / (thermal.r_th_k_per_w * one_minus_decay)
    return max(0.0, p_ss + p_transient)


def mpc_thermal_dvfs_frequency(
    gpu: GPUSpec,
    thermal: ThermalSpec,
    temp_c: float,
    f_desired_mhz: float,
    u_sm: float,
    u_mem: float,
    horizon_s: float = 2.0,
    temp_margin_c: float = 0.8,
    include_temp_leakage: bool = True,
) -> Tuple[float, float]:
    """
    Compute the MPC-Thermal-DVFS frequency: highest frequency <= f_desired_mhz whose
    RK4-predicted junction temperature after horizon_s stays <= T_max - temp_margin_c.
    Returns (f_mpc_mhz, p_safe_w).
    """
    t_target = thermal.t_max_c - temp_margin_c
    p_safe = mpc_safe_power_envelope(thermal, temp_c, horizon_s, temp_margin_c)

    t_pred_des, _ = step_thermal_rc_rk4(
        gpu, thermal, temp_c, f_desired_mhz, u_sm, u_mem, horizon_s,
        include_temp_leakage=include_temp_leakage, n_substeps=2
    )
    if t_pred_des <= t_target:
        return f_desired_mhz, p_safe

    t_pred_min, _ = step_thermal_rc_rk4(
        gpu, thermal, temp_c, gpu.f_min_mhz, u_sm, u_mem, horizon_s,
        include_temp_leakage=include_temp_leakage, n_substeps=2
    )
    if t_pred_min >= t_target:
        return gpu.f_min_mhz, p_safe

    lo, hi = gpu.f_min_mhz, f_desired_mhz
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        t_pred, _ = step_thermal_rc_rk4(
            gpu, thermal, temp_c, mid, u_sm, u_mem, horizon_s,
            include_temp_leakage=include_temp_leakage, n_substeps=2
        )
        if t_pred <= t_target:
            lo = mid
        else:
            hi = mid
    return lo, p_safe


def simulate_leakage_ignorance_adversarial(
    gpu: GPUSpec = H100_SXM,
    thermal: ThermalSpec = H100_THERMAL,
    duration_s: float = 45.0,
    dt_s: float = 0.25,
    t_init_c: float = 70.0,
    burst_duty: float = 0.90,
) -> Dict[str, float]:
    """
    Adversarial falsification test:
    Compare a thermal controller that IGNORES temperature-dependent leakage (planning with
    beta_T=0 assuming T stays <= 82.5 C) against the REAL physical die (beta_T > 0) under
    bursty prefill, versus an honest coupled MPC-Thermal-DVFS controller.
    """
    n_steps = int(round(duration_s / dt_s))

    # 1. Leakage-ignorant planner: tracks open-loop model T_model (beta_T=0),
    #    executes planned frequencies on real die (beta_T > 0) with 83 C PROCHOT.
    t_real_ign = t_init_c
    t_model_ign = t_init_c
    throttled_ign = False
    prochot_events_ign = 0
    prochot_steps_ign = 0
    max_t_ign = t_init_c
    max_t_model_err = 0.0
    eff_work_ign = 0.0
    energy_ign_j = 0.0

    # 2. Coupled MPC-Thermal-DVFS: uses true beta_T > 0 in its predictive model
    t_real_mpc = t_init_c
    prochot_events_mpc = 0
    prochot_steps_mpc = 0
    max_t_mpc = t_init_c
    eff_work_mpc = 0.0
    energy_mpc_j = 0.0

    for step in range(n_steps):
        cycle_pos = (step * dt_s) % 10.0
        is_prefill = cycle_pos < (10.0 * burst_duty)
        u_sm = 0.98 if is_prefill else 0.25
        u_mem = 0.65 if is_prefill else 0.90
        f_des = gpu.f_max_mhz if is_prefill else 500.0

        # --- Leakage-ignorant MPC plans on beta_T=0 model ---
        f_plan_ign, _ = mpc_thermal_dvfs_frequency(
            gpu, thermal, t_model_ign, f_des, u_sm, u_mem,
            horizon_s=2.0, temp_margin_c=0.5, include_temp_leakage=False
        )
        if throttled_ign and t_real_ign <= thermal.t_release_c:
            throttled_ign = False
        if t_real_ign >= thermal.t_max_c:
            if not throttled_ign:
                prochot_events_ign += 1
            throttled_ign = True
        if throttled_ign:
            f_exec_ign = min(f_plan_ign, thermal.f_throttle_mhz)
            prochot_steps_ign += 1
        else:
            f_exec_ign = f_plan_ign

        t_model_ign, _ = step_thermal_rc_rk4(
            gpu, thermal, t_model_ign, f_plan_ign, u_sm, u_mem, dt_s, include_temp_leakage=False
        )
        t_real_ign, p_ign = step_thermal_rc_rk4(
            gpu, thermal, t_real_ign, f_exec_ign, u_sm, u_mem, dt_s, include_temp_leakage=True
        )
        max_t_ign = max(max_t_ign, t_real_ign)
        max_t_model_err = max(max_t_model_err, abs(t_real_ign - t_model_ign))
        energy_ign_j += p_ign * dt_s
        if is_prefill:
            eff_work_ign += (f_exec_ign / gpu.f_max_mhz) * dt_s

        # --- Coupled MPC-Thermal-DVFS ---
        f_mpc, _ = mpc_thermal_dvfs_frequency(
            gpu, thermal, t_real_mpc, f_des, u_sm, u_mem,
            horizon_s=2.0, temp_margin_c=0.5, include_temp_leakage=True
        )
        if t_real_mpc >= thermal.t_max_c:
            prochot_events_mpc += 1
            prochot_steps_mpc += 1
            f_mpc = min(f_mpc, thermal.f_throttle_mhz)
        t_real_mpc, p_mpc = step_thermal_rc_rk4(
            gpu, thermal, t_real_mpc, f_mpc, u_sm, u_mem, dt_s, include_temp_leakage=True
        )
        max_t_mpc = max(max_t_mpc, t_real_mpc)
        energy_mpc_j += p_mpc * dt_s
        if is_prefill:
            eff_work_mpc += (f_mpc / gpu.f_max_mhz) * dt_s

    return {
        "leakage_ignorant_max_temp_c": round(max_t_ign, 3),
        "leakage_ignorant_prochot_events": prochot_events_ign,
        "leakage_ignorant_prochot_time_s": round(prochot_steps_ign * dt_s, 2),
        "leakage_ignorant_max_model_error_c": round(max_t_model_err, 3),
        "leakage_ignorant_prefill_work_s": round(eff_work_ign, 3),
        "leakage_ignorant_energy_kj": round(energy_ign_j / 1000.0, 3),
        "coupled_mpc_max_temp_c": round(max_t_mpc, 3),
        "coupled_mpc_prochot_events": prochot_events_mpc,
        "coupled_mpc_prochot_time_s": round(prochot_steps_mpc * dt_s, 2),
        "coupled_mpc_prefill_work_s": round(eff_work_mpc, 3),
        "coupled_mpc_energy_kj": round(energy_mpc_j / 1000.0, 3),
        "prefill_throughput_gain_pct": round(100.0 * (eff_work_mpc / max(1e-9, eff_work_ign) - 1.0), 2),
    }


def thermal_runaway_bifurcation_rth(
    gpu: GPUSpec = H100_SXM,
    thermal: ThermalSpec = H100_THERMAL,
    f_mhz: Optional[float] = None,
    temp_c: float = 105.0,
) -> Dict[str, float]:
    """
    Compute the exact thermal resistance threshold R_th_crit where linearized stability
    breaks down (rho = beta_T * R_th * P_leak(V, T) >= 1) and the exact saddle-node
    thermal runaway bifurcation R_th_saddle_node where NO steady-state equilibrium exists.
    """
    f = gpu.f_max_mhz if f_mhz is None else f_mhz
    _, _, _, p_leak_t, _ = thermal_power_breakdown(
        gpu, thermal, f, u_sm=1.0, u_mem=0.65, temp_c=temp_c, include_temp_leakage=True
    )
    r_th_crit = 1.0 / (thermal.beta_leak_per_k * p_leak_t)

    _, p_dyn, p_board, p_leak_ref, p_hbm = thermal_power_breakdown(
        gpu, thermal, f, u_sm=1.0, u_mem=0.65, temp_c=thermal.t_ref_c, include_temp_leakage=True
    )
    p_non_leak = p_dyn + p_board + p_hbm
    beta = thermal.beta_leak_per_k

    # Saddle-node tangency: beta * R * P_leak_ref * exp(beta * (T_amb + R*P_non_leak + 1/beta - T_ref)) = 1
    lo, hi = 0.01, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        t_tan = thermal.t_amb_c + mid * p_non_leak + 1.0 / beta
        val = beta * mid * p_leak_ref * math.exp(min(20.0, beta * (t_tan - thermal.t_ref_c)))
        if val < 1.0:
            lo = mid
        else:
            hi = mid
    r_th_saddle_node = lo
    t_saddle_node = thermal.t_amb_c + r_th_saddle_node * p_non_leak + 1.0 / beta

    return {
        "p_leak_at_temp_w": round(p_leak_t, 2),
        "r_th_nominal_k_per_w": thermal.r_th_k_per_w,
        "r_th_crit_at_temp_k_per_w": round(r_th_crit, 4),
        "r_th_saddle_node_k_per_w": round(r_th_saddle_node, 4),
        "t_saddle_node_c": round(t_saddle_node, 2),
    }
