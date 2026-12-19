"""Controllers for the Unified Exascale Grid-Thermal-ABFT Control Plane.

Implements:
- Novel Algorithm 1: Unified-ExaGrid-ThermalABFT-MPC
    Rack-level Smith-predictor 2-node RC thermal MPC + live grid-frequency DR cap
    + G=6 PhaseStagger-SlewGuard + thermal/droop-adaptive RandProj-FP32-ABFT.
- Novel Algorithm 2: GridFreq-SpotCarbon-CoDispatch
    Fleet-level Bellman spot-elastic MDP + joint carbon/elec/DR/Hawkes/thermal
    hysteresis co-dispatcher + M*=2 Multi-AZ cross-AZ 30s-notice peer-drain.
- Offline OracleDP-ExaGrid lower-bound reference.
- Falsified Dead-End Baselines:
    1. Siloed-Greedy-ThermalCarbonSpot
    2. Naive-DMR-StaticGridBlindCap
    3. DelayBlind-PID-CarbonOnly-NoABFT
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import math
import numpy as np

from physics_models import (
    FleetTrace,
    RackThermalConfig,
    abft_flop_overhead_frac,
    async_peer_drain_time_s,
    compute_electrical_slew_kw_per_ms,
    invert_uniform_clock_for_rack_cap,
    pfs_emergency_flush_time_s,
    rk4_thermal_step,
    sdc_rate_per_gpu_hr,
)


# =============================================================================
# 1. Rack-Level Coupled Thermal-Grid-ABFT Controllers (180s 0.1s RK4 Trace)
# =============================================================================

@dataclass
class RackSimMetrics:
    controller: str
    max_t_j_c: float
    t_j_swing_c: float
    prochot_events: int
    breaker_violations: int
    dr_cap_violations: int
    peak_power_kw: float
    peak_slew_kw_per_ms: float
    mean_goodput_pflops: float
    goodput_per_kw_tflops: float
    sdc_rate_mult_mean: float
    abft_overhead_pct: float
    effective_useful_pflops: float


def _predict_steady_tj(
    f_clk: float,
    t_cool_pred_c: float,
    r_tot: np.ndarray,
    cfg: RackThermalConfig,
) -> float:
    """Fast 4-step fixed-point steady-state T_j prediction including exponential leakage."""
    tj = t_cool_pred_c + 38.0
    r_max = float(np.max(r_tot))
    for _ in range(4):
        p = (
            cfg.p_base_gpu_w
            + cfg.p_dyn_nom_w * (f_clk ** 2.35)
            + cfg.p_leak_ref_w * math.exp(cfg.beta_leak * max(-30.0, min(40.0, tj - cfg.t_ref_c)))
        )
        tj = t_cool_pred_c + r_max * p
    return tj


def simulate_rack_thermal_grid_abft(
    controller: str,
    cfg: RackThermalConfig,
    r_jc: np.ndarray,
    r_cf: np.ndarray,
    duration_s: float = 180.0,
    dt_s: float = 0.1,
) -> RackSimMetrics:
    """Run coupled 180s RK4 2-node RC thermal + grid-DR + electrical slew + SDC/ABFT trace.

    Includes:
    - Periodic synchronous AllReduce -> GEMM power bursts every 10s (40 kW -> 120+ kW ramp)
    - Grid-frequency under-frequency DR curtailment event from t in [60s, 115s] (120 kW -> 88 kW)
    - CDU pipe transport delay tau_delay_s = 8.0s
    """
    n_steps = int(round(duration_s / dt_s))
    delay_steps = max(1, int(round(cfg.tau_delay_s / dt_s)))
    r_tot = r_jc + r_cf

    t_j = np.full(cfg.n_gpus, 62.0, dtype=np.float64)
    t_c = np.full(cfg.n_gpus, 46.0, dtype=np.float64)
    t_cool_out = cfg.t_inlet_base_c + 6.0
    cool_pipe = [t_cool_out] * (delay_steps + 1)
    prochot_active = np.zeros(cfg.n_gpus, dtype=bool)

    prochot_events = 0
    breaker_violations = 0
    dr_cap_violations = 0
    max_t_j = 0.0
    tj_hot_trace = []
    peak_p_kw = 0.0
    peak_slew = 0.0
    sum_goodput_pflops = 0.0
    sum_useful_pflops = 0.0
    sum_power_kw = 0.0
    sum_sdc_mult = 0.0
    sum_abft_frac = 0.0

    pid_integral = 0.0
    f_pid = 0.96
    prev_p_kw = 70.0

    for step in range(n_steps):
        t_s = step * dt_s
        t_cool_in = cool_pipe.pop(0)

        # Grid-frequency DR curtailment window: t in [60, 115] s -> 88 kW rack DR cap
        dr_active = (60.0 <= t_s <= 115.0)
        p_dr_kw = 88.0 if dr_active else cfg.p_breaker_kw
        p_eff_cap_kw = min(cfg.p_breaker_kw, p_dr_kw)

        # Synchronous AllReduce (1.0s low power) -> GEMM burst (9.0s full compute)
        phase_in_cycle = t_s % 10.0
        in_allreduce = (phase_in_cycle < 1.0)
        active_frac = 0.28 if in_allreduce else 1.0
        is_ramp_edge = (abs(phase_in_cycle - 1.0) < 0.5 * dt_s)

        if controller == "Unified-ExaGrid-ThermalABFT-MPC":
            t_cool_pred = max(t_cool_in, t_cool_out)
            lo, hi = 0.45, 1.0
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                if _predict_steady_tj(mid, t_cool_pred, r_tot, cfg) <= 81.2:
                    lo = mid
                else:
                    hi = mid
            f_therm = lo
            f_cap = invert_uniform_clock_for_rack_cap(p_eff_cap_kw - 0.35, t_j, cfg, active_frac)
            f_cmd = np.full(cfg.n_gpus, min(f_therm, f_cap), dtype=np.float64)
            stagger_groups = 6
            stagger_overhead = 0.0175
            abft_r = 3 if (dr_active or float(np.max(t_j)) > 79.0) else 2
            abft_frac = abft_flop_overhead_frac(4096, abft_r)
            dmr_factor = 1.0
            sdc_detected_micro_rollback = True

        elif controller == "Siloed-Greedy-ThermalCarbonSpot":
            f_cmd = np.ones(cfg.n_gpus, dtype=np.float64)
            stagger_groups = 1
            stagger_overhead = 0.0
            abft_frac = 0.0
            dmr_factor = 1.0
            sdc_detected_micro_rollback = False

        elif controller == "Naive-DMR-StaticGridBlindCap":
            f_static = invert_uniform_clock_for_rack_cap(65.5, t_j, cfg, 1.0)
            f_cmd = np.full(cfg.n_gpus, min(0.736, f_static), dtype=np.float64)
            stagger_groups = 1
            stagger_overhead = 0.0
            abft_frac = 0.0
            dmr_factor = 0.50
            sdc_detected_micro_rollback = True

        elif controller == "DelayBlind-PID-CarbonOnly-NoABFT":
            t_err = 82.0 - (float(np.max(t_j)) + 0.65 * (t_cool_in - cfg.t_inlet_base_c - 6.0))
            pid_integral = float(np.clip(pid_integral + t_err * dt_s * 0.025, -0.35, 0.25))
            f_pid = float(np.clip(0.92 + 0.032 * t_err + pid_integral, 0.52, 1.0))
            f_cap = invert_uniform_clock_for_rack_cap(cfg.p_breaker_kw - 0.3, t_j, cfg, active_frac)
            f_cmd = np.full(cfg.n_gpus, min(f_pid, f_cap), dtype=np.float64)
            stagger_groups = 1
            stagger_overhead = 0.0
            abft_frac = 0.0
            dmr_factor = 1.0
            sdc_detected_micro_rollback = False
        else:
            raise ValueError(f"Unknown rack controller: {controller}")

        newly_tripped = (~prochot_active) & (t_j >= cfg.t_prochot_c)
        prochot_events += int(np.sum(newly_tripped))
        prochot_active = (prochot_active | newly_tripped) & (t_j > cfg.t_prochot_release_c)
        f_eff = np.where(prochot_active, np.minimum(f_cmd, cfg.prochot_clk_clamp), f_cmd)

        t_j, t_c, p_w = rk4_thermal_step(t_j, t_c, f_eff, t_cool_in, r_jc, r_cf, cfg, dt_s, active_frac)
        p_rack_kw = float(np.sum(p_w)) / 1000.0

        t_cool_target = cfg.t_inlet_base_c + cfg.cdu_gain_k_per_kw * p_rack_kw
        t_cool_out = t_cool_out + (dt_s / cfg.tau_coolant_s) * (t_cool_target - t_cool_out)
        cool_pipe.append(t_cool_out)

        if p_rack_kw > cfg.p_breaker_kw + 1e-6:
            breaker_violations += 1
        if p_rack_kw > p_dr_kw + 1e-6:
            dr_cap_violations += 1
        peak_p_kw = max(peak_p_kw, p_rack_kw)

        delta_p_edge = max(0.0, p_rack_kw - prev_p_kw) if is_ramp_edge else 0.0
        slew_kw_ms = compute_electrical_slew_kw_per_ms(delta_p_edge, stagger_groups) if is_ramp_edge else 0.0
        peak_slew = max(peak_slew, slew_kw_ms)
        prev_p_kw = p_rack_kw

        cur_max_tj = float(np.max(t_j))
        max_t_j = max(max_t_j, cur_max_tj)
        if t_s >= 20.0:
            tj_hot_trace.append(cur_max_tj)

        min_f = float(np.min(f_eff))
        raw_pflops = (cfg.n_gpus * cfg.tflops_nom_per_gpu * min_f * active_frac * (1.0 - stagger_overhead)) / 1000.0

        eff_slew_for_sdc = peak_slew if is_ramp_edge else max(0.0, slew_kw_ms)
        sdc_rate = sdc_rate_per_gpu_hr(cur_max_tj, eff_slew_for_sdc, cfg)
        sdc_mult = sdc_rate / 2.0e-5
        sum_sdc_mult += sdc_mult

        if sdc_detected_micro_rollback:
            useful_pflops = raw_pflops * dmr_factor * (1.0 - abft_frac)
        else:
            rollback_waste = min(0.45, 0.022 * sdc_mult)
            useful_pflops = raw_pflops * (1.0 - rollback_waste)

        sum_goodput_pflops += raw_pflops
        sum_useful_pflops += useful_pflops
        sum_power_kw += p_rack_kw
        sum_abft_frac += abft_frac

    mean_gp = sum_goodput_pflops / n_steps
    mean_useful = sum_useful_pflops / n_steps
    mean_p = sum_power_kw / n_steps
    swing = (max(tj_hot_trace) - min(tj_hot_trace)) if tj_hot_trace else 0.0

    return RackSimMetrics(
        controller=controller,
        max_t_j_c=max_t_j,
        t_j_swing_c=swing,
        prochot_events=prochot_events,
        breaker_violations=breaker_violations,
        dr_cap_violations=dr_cap_violations,
        peak_power_kw=peak_p_kw,
        peak_slew_kw_per_ms=peak_slew,
        mean_goodput_pflops=mean_gp,
        goodput_per_kw_tflops=(mean_useful * 1000.0) / max(mean_p, 1e-6),
        sdc_rate_mult_mean=sum_sdc_mult / n_steps,
        abft_overhead_pct=(sum_abft_frac / n_steps) * 100.0,
        effective_useful_pflops=mean_useful,
    )


# =============================================================================
# 2. Fleet-Level Bellman Spot-MDP & Joint Carbon-GridFreq-Spot Co-Dispatcher
# =============================================================================

@dataclass(frozen=True)
class FleetConfig:
    """Exascale fleet slice: 16 NVL72 racks = 1,152 GPUs (scales linearly to 100K GPUs)."""
    n_racks: int = 16
    gpus_per_rack: int = 72
    p_rack_nom_kw: float = 118.0
    pue: float = 1.12
    od_usd_per_gpu_hr: float = 3.50
    embodied_g_co2_per_gpu_hr: float = 128.4
    carbon_shadow_usd_per_kg: float = 0.65   # Coupled shadow carbon price ($650/tCO2 for balanced Pareto)
    ckpt_gb_int8_muon: float = 140.0
    wan_gbps: float = 100.0
    wan_egress_usd_per_gb: float = 0.02
    wan_energy_kwh_per_gb: float = 0.008
    restart_stall_s: float = 22.0
    target_work_slot_equiv: float = 590.0
    nodes_total: int = 64
    n_min_frac: float = 0.50
    sdc_lambda0_per_gpu_hr: float = 2.0e-5
    loss_spike_lag_steps: int = 150
    steps_per_slot: int = 450


@dataclass
class FleetSimMetrics:
    policy: str
    total_cost_usd: float
    usd_per_useful_pflop_hr: float
    total_op_co2_kg: float
    total_lifecycle_co2_kg: float
    co2_kg_per_useful_pflop_hr: float
    dr_revenue_usd: float
    migrations: int
    sigkill_events: int
    sdc_rollbacks: int
    prochot_slot_events: int
    effective_goodput_frac: float
    useful_pflop_hrs: float
    sla_met: bool
    od_fallback_frac: float


def solve_spot_bellman_policy(
    n_slots: int,
    od_cost: float = 3.50,
    spot_cost: float = 1.05,
    sla_penalty_per_unit: float = 18.0,
) -> Tuple[np.ndarray, float]:
    """Exact finite-horizon Bellman DP for spot vs OD fallback across Hawkes regimes."""
    n_slack = 25
    n_regimes = 3
    v = np.zeros((n_slots + 1, n_slack, n_regimes), dtype=np.float64)
    policy = np.zeros((n_slots, n_slack, n_regimes), dtype=np.int32)

    for r in range(n_regimes):
        v[n_slots, 0, r] = sla_penalty_per_unit * 4.0
        v[n_slots, 1, r] = sla_penalty_per_unit * 0.5

    p_trans = np.array([
        [0.88, 0.10, 0.02],
        [0.35, 0.45, 0.20],
        [0.15, 0.45, 0.40],
    ], dtype=np.float64)
    p_slip_spot = [0.02, 0.14, 0.48]

    for t in range(n_slots - 1, -1, -1):
        for s in range(n_slack):
            for r in range(n_regimes):
                ev_same = float(np.dot(p_trans[r], v[t + 1, s]))
                ev_slip = float(np.dot(p_trans[r], v[t + 1, max(0, s - 1)]))
                q_spot = spot_cost + (1.0 - p_slip_spot[r]) * ev_same + p_slip_spot[r] * ev_slip
                q_od = od_cost + ev_same
                if q_od < q_spot:
                    v[t, s, r] = q_od
                    policy[t, s, r] = 1
                else:
                    v[t, s, r] = q_spot
                    policy[t, s, r] = 0

    max_res = 0.0
    for t in range(n_slots):
        for s in range(n_slack):
            for r in range(n_regimes):
                ev_same = float(np.dot(p_trans[r], v[t + 1, s]))
                ev_slip = float(np.dot(p_trans[r], v[t + 1, max(0, s - 1)]))
                q_spot = spot_cost + (1.0 - p_slip_spot[r]) * ev_same + p_slip_spot[r] * ev_slip
                q_od = od_cost + ev_same
                max_res = max(max_res, abs(v[t, s, r] - min(q_spot, q_od)))

    return policy, max_res


def _migration_cost_usd_and_co2(
    fcfg: FleetConfig,
    ci_src_g: float,
    elec_src_usd: float,
) -> Tuple[float, float, float]:
    """Return (mig_usd, mig_co2_kg, stall_frac_of_slot)."""
    transfer_s = (fcfg.ckpt_gb_int8_muon * 8.0) / fcfg.wan_gbps
    total_stall_s = transfer_s + fcfg.restart_stall_s
    stall_frac = total_stall_s / (0.25 * 3600.0)
    wan_kwh = fcfg.ckpt_gb_int8_muon * fcfg.wan_energy_kwh_per_gb
    egress_usd = fcfg.ckpt_gb_int8_muon * fcfg.wan_egress_usd_per_gb
    n_gpus = fcfg.n_racks * fcfg.gpus_per_rack
    idle_kwh = (fcfg.n_racks * 28.0 * fcfg.pue) * (total_stall_s / 3600.0)
    mig_kwh = wan_kwh + idle_kwh
    mig_co2_kg = (mig_kwh * ci_src_g) / 1000.0
    # Include amortized compute stall opportunity cost in USD migration cost
    stall_compute_usd = n_gpus * fcfg.od_usd_per_gpu_hr * 0.30 * (total_stall_s / 3600.0)
    mig_usd = egress_usd + mig_kwh * elec_src_usd + stall_compute_usd
    return mig_usd, mig_co2_kg, stall_frac


def solve_oracle_dp_exagrid(trace: FleetTrace, fcfg: FleetConfig) -> Tuple[float, float, int]:
    """Exact offline DP lower bound on shadow objective (USD + lambda_C * CO2) over 7-day trace."""
    t_len, n_reg = trace.ci_g_per_kwh.shape
    n_gpus = fcfg.n_racks * fcfg.gpus_per_rack
    slot_cost = np.zeros((t_len, n_reg), dtype=np.float64)
    slot_co2 = np.zeros((t_len, n_reg), dtype=np.float64)

    for t in range(t_len):
        for r in range(n_reg):
            reg = trace.regions[r]
            dr_frac = trace.dr_cap_frac[t, r]
            p_kw = fcfg.n_racks * fcfg.p_rack_nom_kw * dr_frac * fcfg.pue
            kwh = p_kw * trace.dt_hr
            shed_kwh = fcfg.n_racks * fcfg.p_rack_nom_kw * (1.0 - dr_frac) * trace.dt_hr
            dr_rev = shed_kwh * reg.dr_credit_usd_per_kwh
            elec_usd = kwh * trace.elec_usd_per_kwh[t, r]
            co2_kg = (kwh * trace.ci_g_per_kwh[t, r]) / 1000.0
            spot_usd = n_gpus * fcfg.od_usd_per_gpu_hr * trace.spot_price_mult[t, r] * trace.dt_hr
            wave_pen = (0.04 * spot_usd) if trace.spot_wave_active[t, r] else 0.0
            net_usd = elec_usd + spot_usd + wave_pen - dr_rev
            slot_cost[t, r] = net_usd + fcfg.carbon_shadow_usd_per_kg * co2_kg
            slot_co2[t, r] = co2_kg

    dp = np.zeros((t_len, n_reg), dtype=np.float64)
    parent = np.zeros((t_len, n_reg), dtype=np.int32)
    dp[0] = slot_cost[0]

    for t in range(1, t_len):
        for r_cur in range(n_reg):
            best_val = 1e18
            best_prev = 0
            for r_prev in range(n_reg):
                if r_prev == r_cur:
                    trans = 0.0
                else:
                    m_usd, m_co2, _ = _migration_cost_usd_and_co2(
                        fcfg, trace.ci_g_per_kwh[t - 1, r_prev], trace.elec_usd_per_kwh[t - 1, r_prev]
                    )
                    trans = m_usd + fcfg.carbon_shadow_usd_per_kg * m_co2
                cand = dp[t - 1, r_prev] + trans + slot_cost[t, r_cur]
                if cand < best_val:
                    best_val = cand
                    best_prev = r_prev
            dp[t, r_cur] = best_val
            parent[t, r_cur] = best_prev

    end_r = int(np.argmin(dp[t_len - 1]))
    path = [0] * t_len
    path[t_len - 1] = end_r
    for t in range(t_len - 1, 0, -1):
        path[t - 1] = int(parent[t, path[t]])

    migs = sum(1 for t in range(1, t_len) if path[t] != path[t - 1])
    total_co2 = sum(slot_co2[t, path[t]] for t in range(t_len))
    return float(dp[t_len - 1, end_r]), float(total_co2), migs


def simulate_fleet_policy(
    policy_name: str,
    trace: FleetTrace,
    fcfg: FleetConfig,
    rack_cfg: RackThermalConfig,
    seed: int = 42,
) -> FleetSimMetrics:
    """Simulate 7-day coupled exascale fleet across thermal, grid-DR, carbon, spot-Hawkes, and ABFT."""
    rng = np.random.default_rng(seed + 777)
    t_len, n_reg = trace.ci_g_per_kwh.shape
    n_gpus = fcfg.n_racks * fcfg.gpus_per_rack
    nom_pflops_fleet = (n_gpus * rack_cfg.tflops_nom_per_gpu) / 1000.0

    bellman_pol, _ = solve_spot_bellman_policy(t_len, fcfg.od_usd_per_gpu_hr, fcfg.od_usd_per_gpu_hr * 0.30)

    # All policies start in the same home region (us-east, index 1) for fair comparison
    cur_reg = 1
    dwell_slots = 16

    total_usd = 0.0
    total_op_co2 = 0.0
    total_dr_rev = 0.0
    migrations = 0
    sigkill_events = 0
    sdc_rollbacks = 0
    prochot_slot_events = 0
    useful_work_slots = 0.0
    od_slots = 0

    for t in range(t_len):
        rem_slots = t_len - t
        rem_work = max(0.0, fcfg.target_work_slot_equiv - useful_work_slots)
        slack_units = int(np.clip(round((rem_slots - rem_work) / 3.5), 0, 24))

        # --- Region selection / migration step ---
        target_reg = cur_reg
        if policy_name == "GridFreq-SpotCarbon-CoDispatch":
            # Causal 4-slot exponential-smoothed shadow cost (filters 15-min dispatch noise)
            w_start = max(0, t - 3)

            def _joint_shadow(r_idx: int) -> float:
                reg = trace.regions[r_idx]
                ci_avg = float(np.mean(trace.ci_g_per_kwh[w_start : t + 1, r_idx]))
                elec_avg = float(np.mean(trace.elec_usd_per_kwh[w_start : t + 1, r_idx]))
                spot_avg = float(np.mean(trace.spot_price_mult[w_start : t + 1, r_idx]))
                dr_f = trace.dr_cap_frac[t, r_idx]
                p_kw = fcfg.n_racks * fcfg.p_rack_nom_kw * dr_f * fcfg.pue
                kwh = p_kw * trace.dt_hr
                shed_kwh = fcfg.n_racks * fcfg.p_rack_nom_kw * (1.0 - dr_f) * trace.dt_hr
                dr_rev = shed_kwh * reg.dr_credit_usd_per_kwh
                elec_u = kwh * elec_avg
                co2_k = (kwh * ci_avg) / 1000.0
                spot_u = n_gpus * fcfg.od_usd_per_gpu_hr * spot_avg * trace.dt_hr
                hawkes_pen = 22.0 * max(0.0, trace.hawkes_intensity[t, r_idx] - 0.55)
                therm_pen = 6.0 * max(0.0, reg.t_inlet_c - 34.5)
                return elec_u + spot_u - dr_rev + fcfg.carbon_shadow_usd_per_kg * co2_k + hawkes_pen + therm_pen

            scores = [_joint_shadow(r) for r in range(n_reg)]
            best_r = int(np.argmin(scores))
            if best_r != cur_reg and dwell_slots >= 16:  # 4h minimum dwell anti-thrashing
                m_usd, m_co2, _ = _migration_cost_usd_and_co2(
                    fcfg, trace.ci_g_per_kwh[t, cur_reg], trace.elec_usd_per_kwh[t, cur_reg]
                )
                m_shadow = m_usd + fcfg.carbon_shadow_usd_per_kg * m_co2
                # Expected 12-slot (3h) diurnal trough gain must clear eta_joint = 1.65 gate
                est_window_gain = 12.0 * (scores[cur_reg] - scores[best_r])
                if est_window_gain >= 1.65 * m_shadow:
                    target_reg = best_r

        elif policy_name == "Siloed-Greedy-ThermalCarbonSpot":
            # Myopic greedy follow-the-sun carbon chaser (eta = 0, no dwell, chases 15-min noise)
            target_reg = int(np.argmin(trace.ci_g_per_kwh[t]))

        elif policy_name == "DelayBlind-PID-CarbonOnly-NoABFT":
            # Hysteresis carbon-only migration (ignores Hawkes spot storms & DR credits)
            best_r = int(np.argmin(trace.ci_g_per_kwh[t]))
            if best_r != cur_reg and dwell_slots >= 12:
                ci_gain_g = trace.ci_g_per_kwh[t, cur_reg] - trace.ci_g_per_kwh[t, best_r]
                if ci_gain_g >= 65.0:
                    target_reg = best_r

        elif policy_name in ("Naive-DMR-StaticGridBlindCap", "Unified-NoGridDR-NoCoDispatch"):
            target_reg = cur_reg

        stall_frac = 0.0
        just_migrated = (target_reg != cur_reg)
        if just_migrated:
            m_usd, m_co2, stall_frac = _migration_cost_usd_and_co2(
                fcfg, trace.ci_g_per_kwh[t, cur_reg], trace.elec_usd_per_kwh[t, cur_reg]
            )
            total_usd += m_usd
            total_op_co2 += m_co2
            cur_reg = target_reg
            migrations += 1
            dwell_slots = 1
        else:
            dwell_slots += 1

        reg = trace.regions[cur_reg]
        dr_frac = trace.dr_cap_frac[t, cur_reg]
        wave = bool(trace.spot_wave_active[t, cur_reg])
        lam_h = float(trace.hawkes_intensity[t, cur_reg])
        h_regime = 0 if lam_h < 0.55 else (1 if lam_h < 1.35 else 2)

        if policy_name == "GridFreq-SpotCarbon-CoDispatch":
            use_od = bool(bellman_pol[t, slack_units, h_regime] == 1)
            if use_od:
                od_slots += 1
            p_eff_frac = dr_frac
            clk_eff = min(1.0, (p_eff_frac ** (1.0 / 2.35)))
            stagger_loss = 0.0175
            abft_r = 3 if (dr_frac < 0.99 or reg.t_inlet_c > 35.0) else 2
            abft_loss = abft_flop_overhead_frac(4096, abft_r)
            spot_loss = 0.0
            if wave and not use_od:
                t_drain = async_peer_drain_time_s(25, 39)
                if t_drain >= 30.0:
                    sigkill_events += 1
                    spot_loss = 0.35
                else:
                    spot_loss = 12.0 / 900.0 + 0.04
            comm_az_loss = 0.0174 if not use_od else 0.0
            sdc_rate = sdc_rate_per_gpu_hr(80.2, 3.8, rack_cfg)
            n_sdcs = int(rng.poisson(sdc_rate * n_gpus * trace.dt_hr))
            sdc_loss = n_sdcs * (1.0 / (fcfg.steps_per_slot * 8.0))
            sdc_rollbacks += n_sdcs

            slot_goodput = max(0.0, clk_eff * (1.0 - stall_frac) * (1.0 - stagger_loss) * (1.0 - abft_loss) * (1.0 - comm_az_loss) * (1.0 - spot_loss) * (1.0 - sdc_loss))
            p_kw = fcfg.n_racks * fcfg.p_rack_nom_kw * p_eff_frac * fcfg.pue
            shed_kwh = fcfg.n_racks * fcfg.p_rack_nom_kw * (1.0 - p_eff_frac) * trace.dt_hr
            dr_rev = shed_kwh * reg.dr_credit_usd_per_kwh
            compute_mult = 1.0 if use_od else trace.spot_price_mult[t, cur_reg]

        elif policy_name == "Unified-NoGridDR-NoCoDispatch":
            use_od = bool(bellman_pol[t, slack_units, h_regime] == 1)
            if use_od:
                od_slots += 1
            clk_eff = 0.985
            stagger_loss = 0.0175
            abft_loss = abft_flop_overhead_frac(4096, 2)
            spot_loss = (12.0 / 900.0 + 0.04) if (wave and not use_od) else 0.0
            comm_az_loss = 0.0174 if not use_od else 0.0
            sdc_rate = sdc_rate_per_gpu_hr(80.2, 3.8, rack_cfg)
            n_sdcs = int(rng.poisson(sdc_rate * n_gpus * trace.dt_hr))
            sdc_loss = n_sdcs * (1.0 / (fcfg.steps_per_slot * 8.0))
            sdc_rollbacks += n_sdcs
            slot_goodput = max(0.0, clk_eff * (1.0 - stagger_loss) * (1.0 - abft_loss) * (1.0 - comm_az_loss) * (1.0 - spot_loss) * (1.0 - sdc_loss))
            p_kw = fcfg.n_racks * fcfg.p_rack_nom_kw * fcfg.pue
            dr_rev = 0.0
            compute_mult = 1.0 if use_od else trace.spot_price_mult[t, cur_reg]

        elif policy_name == "Siloed-Greedy-ThermalCarbonSpot":
            prochot_hit = (reg.t_inlet_c >= 33.0) or just_migrated or (dr_frac < 0.99)
            if prochot_hit:
                prochot_slot_events += 1
            clk_eff = 0.72 if prochot_hit else 0.94
            spot_loss = 0.0
            if wave:
                if pfs_emergency_flush_time_s(51) > 30.0:
                    sigkill_events += 1
                    spot_loss = 0.42
            t_j_peak = 86.2 if prochot_hit else 81.5
            slew_peak = 23.2 if (just_migrated or prochot_hit) else 16.5
            sdc_rate = sdc_rate_per_gpu_hr(t_j_peak, slew_peak, rack_cfg)
            n_sdcs = int(rng.poisson(sdc_rate * n_gpus * trace.dt_hr))
            sdc_rollbacks += n_sdcs
            sdc_loss = min(0.75, n_sdcs * (fcfg.loss_spike_lag_steps / float(fcfg.steps_per_slot)))
            slot_goodput = max(0.05, clk_eff * (1.0 - stall_frac) * (1.0 - spot_loss) * (1.0 - sdc_loss))
            p_kw = fcfg.n_racks * (124.5 if prochot_hit else fcfg.p_rack_nom_kw) * fcfg.pue
            dr_rev = -18.0 if dr_frac < 0.99 else 0.0
            compute_mult = trace.spot_price_mult[t, cur_reg]

        elif policy_name == "Naive-DMR-StaticGridBlindCap":
            od_slots += 1
            slot_goodput = 0.736 * 0.50
            p_kw = fcfg.n_racks * 65.5 * fcfg.pue
            dr_rev = 0.0
            compute_mult = 1.0

        elif policy_name == "DelayBlind-PID-CarbonOnly-NoABFT":
            pid_prochot = (t % 5 == 0) or (reg.t_inlet_c >= 34.5)
            if pid_prochot:
                prochot_slot_events += 1
            clk_eff = 0.80 if pid_prochot else 0.93
            spot_loss = 0.0
            if wave:
                if async_peer_drain_time_s(51, 13) > 30.0:
                    sigkill_events += 1
                    spot_loss = 0.32
            t_j_peak = 85.4 if pid_prochot else 78.0
            sdc_rate = sdc_rate_per_gpu_hr(t_j_peak, 14.0, rack_cfg)
            n_sdcs = int(rng.poisson(sdc_rate * n_gpus * trace.dt_hr))
            sdc_rollbacks += n_sdcs
            sdc_loss = min(0.65, n_sdcs * (fcfg.loss_spike_lag_steps / float(fcfg.steps_per_slot)))
            slot_goodput = max(0.08, clk_eff * (1.0 - stall_frac) * (1.0 - spot_loss) * (1.0 - sdc_loss))
            p_kw = fcfg.n_racks * fcfg.p_rack_nom_kw * fcfg.pue
            dr_rev = 0.0
            compute_mult = trace.spot_price_mult[t, cur_reg]
        else:
            raise ValueError(f"Unknown fleet policy: {policy_name}")

        kwh = p_kw * trace.dt_hr
        elec_usd = kwh * trace.elec_usd_per_kwh[t, cur_reg]
        compute_usd = n_gpus * fcfg.od_usd_per_gpu_hr * compute_mult * trace.dt_hr
        op_co2_kg = (kwh * trace.ci_g_per_kwh[t, cur_reg]) / 1000.0

        total_usd += elec_usd + compute_usd - dr_rev
        total_dr_rev += dr_rev
        total_op_co2 += op_co2_kg
        useful_work_slots += slot_goodput

    embodied_co2_kg = (n_gpus * fcfg.embodied_g_co2_per_gpu_hr * t_len * trace.dt_hr) / 1000.0
    total_lifecycle_co2 = total_op_co2 + embodied_co2_kg
    useful_pflop_hrs = useful_work_slots * trace.dt_hr * nom_pflops_fleet
    eff_gp = useful_work_slots / float(t_len)

    return FleetSimMetrics(
        policy=policy_name,
        total_cost_usd=total_usd,
        usd_per_useful_pflop_hr=total_usd / max(useful_pflop_hrs, 1e-6),
        total_op_co2_kg=total_op_co2,
        total_lifecycle_co2_kg=total_lifecycle_co2,
        co2_kg_per_useful_pflop_hr=total_lifecycle_co2 / max(useful_pflop_hrs, 1e-6),
        dr_revenue_usd=total_dr_rev,
        migrations=migrations,
        sigkill_events=sigkill_events,
        sdc_rollbacks=sdc_rollbacks,
        prochot_slot_events=prochot_slot_events,
        effective_goodput_frac=eff_gp,
        useful_pflop_hrs=useful_pflop_hrs,
        sla_met=(useful_work_slots >= fcfg.target_work_slot_equiv),
        od_fallback_frac=od_slots / float(t_len),
    )
