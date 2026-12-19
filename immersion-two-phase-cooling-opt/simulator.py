"""Two-phase liquid immersion cooling CHF thermal-aware workload placement
and pump-power Pareto optimization simulator.

Models a 2-phase dielectric immersion tank (e.g., Fluorinert/Opteon class) with
vertical vapor-chimney columns, upstream vapor-plume CHF degradation, cubic
pump affinity power, and condenser subcooling power.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class TankConfig:
    """Physical parameters for a 2-phase immersion cooling tank."""

    num_columns: int = 4
    slots_per_column: int = 4  # 0 = bottom (coolant inlet), slots_per_column-1 = top (outlet)
    boiler_area_cm2: float = 40.0  # 63mm x 63mm microporous-coated IHS boiling surface
    hotspot_factor: float = 1.25  # local peak heat flux / average boiler flux
    chf_base_w_cm2: float = 34.0  # microporous pool-boiling CHF at nominal flow
    flow_coeff: float = 0.35  # forced-convection CHF boost coeff
    flow_exp: float = 0.50  # forced-convection CHF boost exponent
    subcool_coeff_per_c: float = 0.025  # subcooling CHF boost per deg C
    plume_degrad_per_kw: float = 0.14  # CHF fractional loss per kW of upstream vapor heat
    safety_margin: float = 0.20  # require q'' <= (1 - safety_margin) * CHF_eff
    p_pump_nom_w: float = 1200.0  # pump power at flow_ratio = 1.0
    p_cond_base_w: float = 650.0  # base condenser fan/loop power
    p_cond_subcool_w_per_c_kw: float = 12.0  # extra chiller power per degC subcooling per kW IT
    max_flow_ratio: float = 1.80
    min_flow_ratio: float = 0.50
    max_subcool_c: float = 15.0
    min_subcool_c: float = 2.0


@dataclass(frozen=True)
class PlacementResult:
    name: str
    flow_ratio: float
    subcool_c: float
    max_chf_ratio: float  # max_i (q''_i / CHF_eff_i); > 1.0 = dryout, > 0.80 = safety violation
    dryout_slots: int
    margin_violations: int
    pump_power_w: float
    cond_power_w: float
    total_cooling_w: float
    it_power_w: float
    ppue: float
    effective_throughput_ratio: float  # 1.0 = zero throttling


def nominal_workload_powers_w() -> List[float]:
    """16 heterogeneous AI workloads (W per GPU package): 8 heavy training + 8 decode/mixed."""
    return [
        1180.0, 1150.0, 1120.0, 1100.0,
        1060.0, 1040.0, 1020.0, 980.0,
        620.0, 600.0, 580.0, 550.0,
        420.0, 400.0, 380.0, 350.0,
    ]


def chf_base_enhanced(cfg: TankConfig, flow_ratio: float, subcool_c: float) -> float:
    """CHF (W/cm^2) at chimney inlet (zero upstream vapor) for given flow & subcooling."""
    flow_term = 1.0 + cfg.flow_coeff * (flow_ratio ** cfg.flow_exp)
    subcool_term = 1.0 + cfg.subcool_coeff_per_c * subcool_c
    return cfg.chf_base_w_cm2 * flow_term * subcool_term


def cooling_power_w(
    cfg: TankConfig, it_power_w: float, flow_ratio: float, subcool_c: float
) -> Tuple[float, float, float]:
    """Return (pump_w, cond_w, total_cooling_w) using cubic pump affinity law."""
    pump_w = cfg.p_pump_nom_w * (flow_ratio ** 3)
    it_kw = it_power_w / 1000.0
    cond_w = cfg.p_cond_base_w + cfg.p_cond_subcool_w_per_c_kw * subcool_c * it_kw
    return pump_w, cond_w, pump_w + cond_w


def evaluate_columns(
    name: str,
    columns: List[List[float]],
    cfg: TankConfig,
    flow_ratio: float,
    subcool_c: float,
    throughput_ratio: float = 1.0,
) -> PlacementResult:
    """Evaluate CHF ratios, dryout violations, cooling power, and pPUE for column placement."""
    base_chf = chf_base_enhanced(cfg, flow_ratio, subcool_c)
    max_ratio = 0.0
    dryout_slots = 0
    margin_violations = 0
    it_power_w = 0.0
    safe_limit = 1.0 - cfg.safety_margin

    for col in columns:
        upstream_kw = 0.0
        for p_w in col:
            it_power_w += p_w
            plume_factor = max(0.15, 1.0 - cfg.plume_degrad_per_kw * upstream_kw)
            local_chf = base_chf * plume_factor
            local_flux = (p_w / cfg.boiler_area_cm2) * cfg.hotspot_factor
            ratio = local_flux / local_chf
            if ratio > max_ratio:
                max_ratio = ratio
            if ratio > 1.0:
                dryout_slots += 1
            if ratio > safe_limit + 1e-12:
                margin_violations += 1
            upstream_kw += p_w / 1000.0

    pump_w, cond_w, total_cool_w = cooling_power_w(cfg, it_power_w, flow_ratio, subcool_c)
    ppue = (it_power_w + total_cool_w) / it_power_w if it_power_w > 0 else 1.0
    return PlacementResult(
        name=name,
        flow_ratio=flow_ratio,
        subcool_c=subcool_c,
        max_chf_ratio=max_ratio,
        dryout_slots=dryout_slots,
        margin_violations=margin_violations,
        pump_power_w=pump_w,
        cond_power_w=cond_w,
        total_cooling_w=total_cool_w,
        it_power_w=it_power_w,
        ppue=ppue,
        effective_throughput_ratio=throughput_ratio,
    )


def place_vapor_plume_aware(powers_w: List[float], cfg: TankConfig) -> List[List[float]]:
    """Novel Algo 1: VaporPlume-CHFAware-Placer.

    Balances total column heat via snake-draft across columns, then sorts each
    chimney column descending (highest TDP at bottom inlet, lowest at top outlet)
    so high-flux dies see zero/minimal upstream vapor blanketing.
    """
    sorted_desc = sorted(powers_w, reverse=True)
    cols: List[List[float]] = [[] for _ in range(cfg.num_columns)]
    for idx, p in enumerate(sorted_desc):
        tier = idx // cfg.num_columns
        offset = idx % cfg.num_columns
        col_idx = offset if tier % 2 == 0 else (cfg.num_columns - 1 - offset)
        cols[col_idx].append(p)
    return [sorted(c, reverse=True) for c in cols]


def optimize_subcool_flow_pareto(
    columns: List[List[float]],
    cfg: TankConfig,
    grid_flow: int = 65,
    grid_subcool: int = 65,
) -> Tuple[PlacementResult, List[PlacementResult]]:
    """Novel Algo 2: SubcoolFlow-Pareto-Optimizer.

    Finds the minimum-cooling-power (flow_ratio, subcool_c) operating point that
    satisfies the CHF safety margin across all slots, and returns the Pareto
    frontier of (max_chf_ratio, total_cooling_w).
    """
    safe_limit = 1.0 - cfg.safety_margin
    best: PlacementResult | None = None
    candidates: List[PlacementResult] = []

    for i in range(grid_flow):
        f = cfg.min_flow_ratio + (cfg.max_flow_ratio - cfg.min_flow_ratio) * i / (grid_flow - 1)
        for j in range(grid_subcool):
            s = cfg.min_subcool_c + (cfg.max_subcool_c - cfg.min_subcool_c) * j / (grid_subcool - 1)
            res = evaluate_columns("SubcoolFlow-Pareto-Optimizer", columns, cfg, f, s)
            candidates.append(res)
            if res.max_chf_ratio <= safe_limit:
                if best is None or res.total_cooling_w < best.total_cooling_w:
                    best = res

    if best is None:
        best = evaluate_columns(
            "SubcoolFlow-Pareto-Optimizer", columns, cfg, cfg.max_flow_ratio, cfg.max_subcool_c
        )

    candidates.sort(key=lambda r: (r.max_chf_ratio, r.total_cooling_w))
    pareto: List[PlacementResult] = []
    min_cool = float("inf")
    for c in candidates:
        if c.total_cooling_w < min_cool - 1e-6:
            pareto.append(c)
            min_cool = c.total_cooling_w
    return best, pareto


def place_chf_blind_top_heavy(powers_w: List[float], cfg: TankConfig) -> List[List[float]]:
    """Falsified Baseline F1: Thermal-blind / top-heavy placement (heavy jobs placed at top)."""
    sorted_asc = sorted(powers_w)
    cols: List[List[float]] = [[] for _ in range(cfg.num_columns)]
    for idx, p in enumerate(sorted_asc):
        cols[idx % cfg.num_columns].append(p)
    return [sorted(c) for c in cols]


def run_reactive_throttle_baseline(
    columns: List[List[float]],
    cfg: TankConfig,
    flow_ratio: float,
    subcool_c: float,
) -> PlacementResult:
    """Falsified Baseline F3: Reactive DVFS/TDP throttling on CHF-blind placement.

    Caps any slot exceeding the safe CHF limit; synchronous AllReduce training
    throughput is bounded by the most-throttled heavy GPU (straggler bottleneck).
    """
    base_chf = chf_base_enhanced(cfg, flow_ratio, subcool_c)
    safe_limit = 1.0 - cfg.safety_margin
    throttled_cols: List[List[float]] = []
    min_throttle_ratio = 1.0

    for col in columns:
        new_col: List[float] = []
        upstream_kw = 0.0
        for p_w in col:
            plume_factor = max(0.15, 1.0 - cfg.plume_degrad_per_kw * upstream_kw)
            local_chf = base_chf * plume_factor
            max_safe_p_w = safe_limit * local_chf * cfg.boiler_area_cm2 / cfg.hotspot_factor
            eff_p_w = min(p_w, max_safe_p_w)
            if p_w > 0:
                min_throttle_ratio = min(min_throttle_ratio, eff_p_w / p_w)
            new_col.append(eff_p_w)
            upstream_kw += eff_p_w / 1000.0
        throttled_cols.append(new_col)

    return evaluate_columns(
        "F3-Reactive-TDP-ThrottleOnly",
        throttled_cols,
        cfg,
        flow_ratio,
        subcool_c,
        throughput_ratio=min_throttle_ratio,
    )


def run_full_benchmark(cfg: TankConfig | None = None) -> Dict[str, PlacementResult]:
    """Run all 2 novel algorithms and 3 falsified baselines on the 16-GPU immersion tank."""
    cfg = cfg or TankConfig()
    powers = nominal_workload_powers_w()

    nom_flow, nom_sub = 1.0, 6.0

    aware_cols = place_vapor_plume_aware(powers, cfg)
    algo1 = evaluate_columns("Algo1-VaporPlume-CHFAware-Placer", aware_cols, cfg, nom_flow, nom_sub)

    algo2, _ = optimize_subcool_flow_pareto(aware_cols, cfg)

    blind_cols = place_chf_blind_top_heavy(powers, cfg)
    f1 = evaluate_columns("F1-Uniform-CHF-Blind-BinPack", blind_cols, cfg, nom_flow, nom_sub)

    f2 = evaluate_columns(
        "F2-Fixed-MaxFlow-Overpump", blind_cols, cfg, cfg.max_flow_ratio, cfg.max_subcool_c
    )

    f3 = run_reactive_throttle_baseline(blind_cols, cfg, nom_flow, nom_sub)

    return {
        "algo1": algo1,
        "algo2": algo2,
        "f1": f1,
        "f2": f2,
        "f3": f3,
    }
