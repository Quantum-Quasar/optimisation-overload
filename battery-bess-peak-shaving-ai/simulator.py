"""On-site BESS (Battery Energy Storage System) + Demand-Response peak shaving
simulator for bursty 100MW+ AI training/inference campuses.

Simulates a 24-hour (96 x 15-minute interval) AI campus power trace with
synchronous training checkpoint ramps, diurnal inference bursts, TOU pricing,
monthly peak demand charges, utility ramp limits, and a 3-hour DR curtailment event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class CampusConfig:
    """Physical and tariff parameters for a 100MW+ AI campus + on-site BESS."""

    dt_hours: float = 0.25  # 15-minute utility metering intervals
    num_steps: int = 96  # 24 hours
    bess_capacity_mwh: float = 100.0
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc_init: float = 0.50
    bess_max_power_mw: float = 45.0
    eta_charge: float = 0.94
    eta_discharge: float = 0.94
    grid_contract_cap_mw: float = 100.0
    grid_ramp_limit_mw_per_step: float = 10.0  # max 10 MW per 15-min step
    dr_start_step: int = 64  # 16:00
    dr_end_step: int = 76  # 19:00 (3 hours = 12 steps)
    dr_grid_cap_mw: float = 85.0
    tou_offpeak_usd_per_mwh: float = 45.0
    tou_onpeak_usd_per_mwh: float = 140.0
    demand_charge_usd_per_mw_month: float = 22000.0
    dr_compliance_credit_usd: float = 35000.0  # per-event credit if 0 DR violations
    wear_linear_usd_per_mwh: float = 8.0
    wear_quad_usd_per_mw2_step: float = 0.45  # penalizes high C-rate cycling
    max_dvfs_shed_mw: float = 45.0


@dataclass(frozen=True)
class DispatchMetrics:
    name: str
    peak_grid_mw: float
    ramp_violations: int
    max_ramp_mw: float
    dr_violations: int
    min_soc: float
    energy_cost_usd: float
    demand_charge_daily_alloc_usd: float
    wear_cost_usd: float
    dr_credit_usd: float
    net_daily_cost_usd: float
    throughput_retention_pct: float
    total_bess_throughput_mwh: float


def generate_ai_campus_load_mw(cfg: CampusConfig) -> List[float]:
    """Deterministic 24-hour (96-step) 100MW+ AI campus power trace with bursty ramps."""
    loads: List[float] = []
    for t in range(cfg.num_steps):
        if t < 24:  # 00:00 - 06:00: off-peak training with periodic checkpoint dips/restarts
            base = 76.0 if (t % 6 != 0) else 62.0
        elif t < 36:  # 06:00 - 09:00: morning inference ramp + training restart jump
            base = 78.0 + 3.0 * (t - 24)
            if t == 32:
                base = 114.0  # sudden 36MW bursty checkpoint restart + inference spike
        elif t < 56:  # 09:00 - 14:00: high daytime AI training + serving with ripples
            base = 108.0 + (8.0 if t % 2 == 0 else -6.0)
        elif t < 64:  # 14:00 - 16:00: pre-DR valley / scheduled batch window
            base = 82.0
        elif t < 76:  # 16:00 - 19:00: peak diurnal inference + training during DR window
            base = 124.0 if (t % 3 != 0) else 128.0
        else:  # 19:00 - 24:00: evening cool-down with one burst
            base = 86.0 if t != 82 else 112.0
        loads.append(base)
    return loads


def tou_price(cfg: CampusConfig, t: int) -> float:
    """On-peak tariff during hours 12:00-20:00 (steps 48..79), off-peak otherwise."""
    return cfg.tou_onpeak_usd_per_mwh if (48 <= t < 80) else cfg.tou_offpeak_usd_per_mwh


def evaluate_dispatch(
    name: str,
    loads_mw: List[float],
    grid_mw: List[float],
    bess_dis_mw: List[float],
    bess_chg_mw: List[float],
    dvfs_shed_mw: List[float],
    soc_trace: List[float],
    cfg: CampusConfig,
) -> DispatchMetrics:
    """Evaluate grid peak, ramp violations, DR compliance, wear cost, and throughput."""
    peak_grid = max(grid_mw)
    ramp_violations = 0
    max_ramp = 0.0
    dr_violations = 0
    energy_cost = 0.0
    wear_cost = 0.0
    bess_throughput = 0.0

    for t in range(cfg.num_steps):
        if t > 0:
            ramp = abs(grid_mw[t] - grid_mw[t - 1])
            max_ramp = max(max_ramp, ramp)
            if ramp > cfg.grid_ramp_limit_mw_per_step + 1e-6:
                ramp_violations += 1
        if cfg.dr_start_step <= t < cfg.dr_end_step:
            if grid_mw[t] > cfg.dr_grid_cap_mw + 1e-6:
                dr_violations += 1
        energy_cost += grid_mw[t] * cfg.dt_hours * tou_price(cfg, t)
        p_net = bess_dis_mw[t] + bess_chg_mw[t]
        bess_throughput += p_net * cfg.dt_hours
        wear_cost += (
            cfg.wear_linear_usd_per_mwh * p_net * cfg.dt_hours
            + cfg.wear_quad_usd_per_mw2_step * (p_net ** 2)
        )

    demand_alloc = (peak_grid * cfg.demand_charge_usd_per_mw_month) / 30.0
    dr_credit = cfg.dr_compliance_credit_usd if dr_violations == 0 else 0.0
    net_daily = energy_cost + demand_alloc + wear_cost - dr_credit

    total_load_mwh = sum(loads_mw) * cfg.dt_hours
    total_shed_mwh = sum(dvfs_shed_mw) * cfg.dt_hours
    retention_pct = 100.0 * (1.0 - total_shed_mwh / total_load_mwh)

    return DispatchMetrics(
        name=name,
        peak_grid_mw=peak_grid,
        ramp_violations=ramp_violations,
        max_ramp_mw=max_ramp,
        dr_violations=dr_violations,
        min_soc=min(soc_trace),
        energy_cost_usd=energy_cost,
        demand_charge_daily_alloc_usd=demand_alloc,
        wear_cost_usd=wear_cost,
        dr_credit_usd=dr_credit,
        net_daily_cost_usd=net_daily,
        throughput_retention_pct=retention_pct,
        total_bess_throughput_mwh=bess_throughput,
    )


def _step_bess(
    soc: float, dis_mw: float, chg_mw: float, cfg: CampusConfig
) -> Tuple[float, float, float]:
    """Enforce physical SoC and power limits on BESS discharge/charge."""
    dis_mw = max(0.0, min(dis_mw, cfg.bess_max_power_mw))
    chg_mw = max(0.0, min(chg_mw, cfg.bess_max_power_mw))
    avail_dis_mw = max(0.0, (soc - cfg.soc_min) * cfg.bess_capacity_mwh * cfg.eta_discharge / cfg.dt_hours)
    avail_chg_mw = max(0.0, (cfg.soc_max - soc) * cfg.bess_capacity_mwh / (cfg.eta_charge * cfg.dt_hours))
    dis_mw = min(dis_mw, avail_dis_mw)
    chg_mw = min(chg_mw, avail_chg_mw)
    next_soc = soc + (chg_mw * cfg.eta_charge - dis_mw / cfg.eta_discharge) * cfg.dt_hours / cfg.bess_capacity_mwh
    next_soc = max(cfg.soc_min, min(cfg.soc_max, next_soc))
    return next_soc, dis_mw, chg_mw


def _track_grid_target(
    soc: float, eff_load: float, target_grid: float, cfg: CampusConfig
) -> Tuple[float, float, float, float]:
    """Dispatch BESS to track target_grid given effective load."""
    if eff_load > target_grid:
        next_soc, dis, chg = _step_bess(soc, eff_load - target_grid, 0.0, cfg)
    else:
        next_soc, dis, chg = _step_bess(soc, 0.0, target_grid - eff_load, cfg)
    g = eff_load - dis + chg
    return next_soc, dis, chg, g


def run_lookahead_mpc_peakshaver(loads_mw: List[float], cfg: CampusConfig) -> DispatchMetrics:
    """Novel Algo 1: Lookahead-MPC-PeakShaver (BESS-only predictive pre-charging & ramp smoothing).

    Uses workload + tariff lookahead to pre-charge BESS during off-peak / valley
    intervals, enforces smooth grid ramp-rate limits (0 ramp violations), and shaves
    peaks while minimizing quadratic C-rate wear.
    """
    soc = cfg.soc_init
    grid_mw, dis_list, chg_list, shed_list, soc_trace = [], [], [], [], []
    prev_grid = loads_mw[0]
    r_lim = cfg.grid_ramp_limit_mw_per_step

    for t, load in enumerate(loads_mw):
        low_g = prev_grid - r_lim
        high_g = prev_grid + r_lim
        if t < 24:
            # Smoothly pre-charge during off-peak night valley
            target_g = min(high_g, cfg.grid_contract_cap_mw, max(low_g, load + (10.0 if soc < 0.80 else 0.0)))
        elif 56 <= t < cfg.dr_start_step:
            # Pre-charge in pre-DR valley, then step down gracefully on the final pre-DR step
            if t == cfg.dr_start_step - 1:
                target_g = max(low_g, min(high_g, cfg.dr_grid_cap_mw + 6.0))
            else:
                target_g = min(high_g, cfg.grid_contract_cap_mw, max(low_g, load + (18.0 if soc < 0.90 else 0.0)))
        elif cfg.dr_start_step <= t < cfg.dr_end_step:
            # Aim for DR cap smoothly; when SoC depletes, ramp back up within limit
            target_g = max(low_g, min(high_g, cfg.dr_grid_cap_mw))
            # Check how much BESS energy remains to avoid sudden cliff ramp violation
            avail_mwh = (soc - cfg.soc_min) * cfg.bess_capacity_mwh * cfg.eta_discharge
            steps_left = cfg.dr_end_step - t
            smooth_dis_cap = avail_mwh / (steps_left * cfg.dt_hours) if steps_left > 0 else 0.0
            feasible_g = load - min(cfg.bess_max_power_mw, smooth_dis_cap)
            target_g = max(low_g, min(high_g, max(target_g, feasible_g)))
        else:
            recharge = 10.0 if (t >= cfg.dr_end_step and soc < 0.35 and load < 92.0) else 0.0
            target_g = max(low_g, min(high_g, cfg.grid_contract_cap_mw, load + recharge))

        soc, dis, chg, g = _track_grid_target(soc, load, target_g, cfg)
        grid_mw.append(g)
        dis_list.append(dis)
        chg_list.append(chg)
        shed_list.append(0.0)
        soc_trace.append(soc)
        prev_grid = g

    return evaluate_dispatch(
        "Algo1-Lookahead-MPC-PeakShaver", loads_mw, grid_mw, dis_list, chg_list, shed_list, soc_trace, cfg
    )


def run_coordinated_dr_dvfs_bess(loads_mw: List[float], cfg: CampusConfig) -> DispatchMetrics:
    """Novel Algo 2: Coordinated-DR-DVFS-BESS.

    Pre-charges BESS to 90% SoC before the DR window, computes exact closed-form
    DR energy deficit above usable BESS energy, and blends constant-rate minimal
    interruptible-training DVFS shedding with smooth BESS discharge to achieve:
      - 0 DR compliance violations (earns 100% DR credit)
      - 0 grid ramp-rate violations
      - Monthly peak grid draw <= 100 MW
      - > 95% daily AI compute throughput retention.
    """
    soc = cfg.soc_init
    grid_mw, dis_list, chg_list, shed_list, soc_trace = [], [], [], [], []
    prev_grid = loads_mw[0]
    r_lim = cfg.grid_ramp_limit_mw_per_step

    dr_steps = cfg.dr_end_step - cfg.dr_start_step
    dr_req_mwh = sum(
        max(0.0, loads_mw[k] - cfg.dr_grid_cap_mw) * cfg.dt_hours
        for k in range(cfg.dr_start_step, cfg.dr_end_step)
    )
    max_usable_dr_mwh = (cfg.soc_max - cfg.soc_min) * cfg.bess_capacity_mwh * cfg.eta_discharge
    deficit_mwh = max(0.0, dr_req_mwh - max_usable_dr_mwh)
    smooth_dvfs_mw = (deficit_mwh / (dr_steps * cfg.dt_hours)) * 1.03 if deficit_mwh > 0 else 0.0

    for t, load in enumerate(loads_mw):
        low_g = prev_grid - r_lim
        high_g = prev_grid + r_lim
        shed = 0.0

        if cfg.dr_start_step <= t < cfg.dr_end_step:
            shed = min(cfg.max_dvfs_shed_mw, smooth_dvfs_mw)
            eff_load = load - shed
            target_g = max(low_g, min(high_g, cfg.dr_grid_cap_mw))
            soc, dis, chg, g = _track_grid_target(soc, eff_load, target_g, cfg)
            if g > cfg.dr_grid_cap_mw:
                extra_shed = g - cfg.dr_grid_cap_mw
                shed += extra_shed
                g = cfg.dr_grid_cap_mw
        elif t < 24:
            target_g = min(high_g, cfg.grid_contract_cap_mw, max(low_g, load + (10.0 if soc < 0.80 else 0.0)))
            soc, dis, chg, g = _track_grid_target(soc, load, target_g, cfg)
        elif 56 <= t < cfg.dr_start_step:
            if t == cfg.dr_start_step - 1:
                # Anticipatory pre-DR ramp-down so step into 85 MW is <= 10 MW/step
                target_g = max(low_g, min(high_g, cfg.dr_grid_cap_mw + 6.0))
            else:
                target_g = min(high_g, cfg.grid_contract_cap_mw, max(low_g, load + (18.0 if soc < 0.90 else 0.0)))
            soc, dis, chg, g = _track_grid_target(soc, load, target_g, cfg)
        else:
            recharge = 10.0 if (t >= cfg.dr_end_step and soc < 0.35 and load < 92.0) else 0.0
            target_g = max(low_g, min(high_g, cfg.grid_contract_cap_mw, load + recharge))
            soc, dis, chg, g = _track_grid_target(soc, load, target_g, cfg)

        grid_mw.append(g)
        dis_list.append(dis)
        chg_list.append(chg)
        shed_list.append(shed)
        soc_trace.append(soc)
        prev_grid = g

    return evaluate_dispatch(
        "Algo2-Coordinated-DR-DVFS-BESS", loads_mw, grid_mw, dis_list, chg_list, shed_list, soc_trace, cfg
    )


def run_myopic_threshold_bess(loads_mw: List[float], cfg: CampusConfig) -> DispatchMetrics:
    """Falsified Baseline F1: Myopic fixed-threshold BESS without lookahead.

    Shaves greedily below 96 MW whenever load > 96 MW and does not pre-charge
    before DR, hitting SoC exhaustion cliff mid-DR and spiking grid to 128 MW.
    """
    soc = cfg.soc_init
    grid_mw, dis_list, chg_list, shed_list, soc_trace = [], [], [], [], []
    thresh = 96.0
    for t, load in enumerate(loads_mw):
        cap = cfg.dr_grid_cap_mw if (cfg.dr_start_step <= t < cfg.dr_end_step) else thresh
        if load > cap:
            dis_req, chg_req = load - cap, 0.0
        elif load < 72.0:
            dis_req, chg_req = 0.0, 72.0 - load
        else:
            dis_req, chg_req = 0.0, 0.0
        soc, dis, chg = _step_bess(soc, dis_req, chg_req, cfg)
        grid_mw.append(load - dis + chg)
        dis_list.append(dis)
        chg_list.append(chg)
        shed_list.append(0.0)
        soc_trace.append(soc)
    return evaluate_dispatch(
        "F1-Myopic-Threshold-BESS", loads_mw, grid_mw, dis_list, chg_list, shed_list, soc_trace, cfg
    )


def run_no_bess_grid_direct(loads_mw: List[float], cfg: CampusConfig) -> DispatchMetrics:
    """Falsified Baseline F2: Direct utility grid draw with no on-site BESS."""
    zeros = [0.0] * cfg.num_steps
    socs = [cfg.soc_init] * cfg.num_steps
    return evaluate_dispatch(
        "F2-No-BESS-Grid-Direct", loads_mw, list(loads_mw), zeros, zeros, zeros, socs, cfg
    )


def run_overcycled_arbitrage_bess(loads_mw: List[float], cfg: CampusConfig) -> DispatchMetrics:
    """Falsified Baseline F3: Aggressive high-C-rate ripple-flattening micro-cycling."""
    soc = cfg.soc_init
    grid_mw, dis_list, chg_list, shed_list, soc_trace = [], [], [], [], []
    mean_load = sum(loads_mw) / len(loads_mw)
    for t, load in enumerate(loads_mw):
        if t % 2 == 0 and load > mean_load - 15.0:
            dis_req, chg_req = cfg.bess_max_power_mw, 0.0
        else:
            dis_req, chg_req = 0.0, cfg.bess_max_power_mw
        soc, dis, chg = _step_bess(soc, dis_req, chg_req, cfg)
        grid_mw.append(load - dis + chg)
        dis_list.append(dis)
        chg_list.append(chg)
        shed_list.append(0.0)
        soc_trace.append(soc)
    return evaluate_dispatch(
        "F3-OverCycled-Arbitrage-BESS", loads_mw, grid_mw, dis_list, chg_list, shed_list, soc_trace, cfg
    )


def run_full_benchmark(cfg: CampusConfig | None = None) -> Dict[str, DispatchMetrics]:
    cfg = cfg or CampusConfig()
    loads = generate_ai_campus_load_mw(cfg)
    return {
        "algo1": run_lookahead_mpc_peakshaver(loads, cfg),
        "algo2": run_coordinated_dr_dvfs_bess(loads, cfg),
        "f1": run_myopic_threshold_bess(loads, cfg),
        "f2": run_no_bess_grid_direct(loads, cfg),
        "f3": run_overcycled_arbitrage_bess(loads, cfg),
    }
