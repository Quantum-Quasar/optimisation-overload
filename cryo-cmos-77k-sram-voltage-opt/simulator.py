"""
77K Liquid-Nitrogen Cryo-CMOS SRAM & Tensor-Core Near-Threshold Voltage Scaling
with Refrigeration COP Pareto Bounds.

Deterministic FP64 physical simulator modeling:
- Carnot and practical Gifford-McMahon / LN2 cryocooler COP vs temperature (77K-300K)
- Cryo-CMOS alpha-power delay, mobility enhancement, threshold-voltage shift,
  and steepened subthreshold swing (SS ~ T -> 22 mV/dec at 77K)
- 6T SRAM V_min stability constraints (standard vs read/write-assist)
- Wall-plug energy-per-MAC (fJ/MAC) including cryostat parasitic heat leak
- Novel Algorithm 1: DualRail-CryoNTV-CoOpt
- Novel Algorithm 2: COP-Pareto-ThermalIsoPower-Allocator
- Falsified Baselines F1, F2, F3
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class CryoTechParams:
    t_amb_k: float = 300.0
    eta_cryo: float = 0.28           # Practical fraction of Carnot COP at 77K
    pue_300k: float = 1.15           # Liquid-cooled 300K datacenter PUE
    c_tensor_nf: float = 18.0        # Effective switched capacitance per tensor cluster (nF)
    c_sram_nf: float = 6.0           # Effective switched capacitance of on-die SRAM (nF)
    act_tensor: float = 0.35         # Tensor-core activity factor
    act_sram: float = 0.15           # SRAM activity factor
    alpha_delay: float = 1.35        # Alpha-power MOSFET velocity saturation exponent
    f0_ghz: float = 2.65             # Nominal reference frequency scaling constant (GHz)
    vth_300k: float = 0.25           # Standard 300K threshold voltage (V)
    dvth_cryo_shift: float = 0.12    # Fermi-potential Vth increase from 300K -> 77K (V)
    vth_retuned_77k: float = 0.15    # Cryo-process retuned Vth at 77K (still 6.8 dec turn-off!)
    i_leak_300k_tensor_a: float = 42.0  # Leakage current at 300K nominal (A)
    i_leak_300k_sram_a: float = 28.0    # SRAM leakage current at 300K nominal (A)
    ss_300k_v_dec: float = 0.075     # Subthreshold swing at 300K (V/dec)
    macs_per_cycle: int = 65536      # Tensor-core MACs per cycle (256x256 systolic equivalent)
    p_parasitic_cryo_w: float = 4.5  # Cryostat thermal conduction/radiation heat leak at 77K (W)
    vmin_sram_300k: float = 0.68     # 6T SRAM V_min at 300K (V)
    vmin_sram_77k_no_assist: float = 0.55   # 6T SRAM V_min at 77K without assist (V)
    vmin_sram_77k_assist: float = 0.40      # 6T SRAM V_min at 77K with WL underdrive + neg-BL (V)


@dataclass(frozen=True)
class OperatingPoint:
    name: str
    temp_k: float
    vdd_tensor: float
    vdd_sram: float
    vth: float
    freq_ghz: float
    tops: float
    p_dyn_w: float
    p_leak_w: float
    p_die_w: float
    cop_used: float
    wall_multiplier: float
    p_wall_w: float
    energy_die_fj_per_mac: float
    energy_wall_fj_per_mac: float
    sram_valid: bool


def carnot_cop(temp_k: float, t_amb_k: float = 300.0) -> float:
    if temp_k >= t_amb_k:
        return float("inf")
    if temp_k <= 0.0:
        raise ValueError("Temperature must be positive")
    return temp_k / (t_amb_k - temp_k)


def practical_cop(temp_k: float, params: CryoTechParams = CryoTechParams()) -> float:
    if temp_k >= params.t_amb_k:
        return 1.0 / (params.pue_300k - 1.0)
    return params.eta_cryo * carnot_cop(temp_k, params.t_amb_k)


def wall_plug_multiplier(temp_k: float, params: CryoTechParams = CryoTechParams(), ideal_carnot: bool = False) -> float:
    if temp_k >= params.t_amb_k:
        return params.pue_300k
    cop = carnot_cop(temp_k, params.t_amb_k) if ideal_carnot else practical_cop(temp_k, params)
    return 1.0 + 1.0 / cop


def mobility_factor(temp_k: float, t_amb_k: float = 300.0) -> float:
    ratio = t_amb_k / max(temp_k, 40.0)
    return min(2.10, ratio ** 0.545)


def subthreshold_swing(temp_k: float, params: CryoTechParams = CryoTechParams()) -> float:
    return max(0.022, params.ss_300k_v_dec * (temp_k / params.t_amb_k))


def vth_at_temp(temp_k: float, retuned: bool, params: CryoTechParams = CryoTechParams()) -> float:
    frac = max(0.0, min(1.0, (params.t_amb_k - temp_k) / (params.t_amb_k - 77.0)))
    if retuned:
        return params.vth_300k - frac * (params.vth_300k - params.vth_retuned_77k)
    return params.vth_300k + params.dvth_cryo_shift * frac


def sram_vmin(temp_k: float, assist: bool, params: CryoTechParams = CryoTechParams()) -> float:
    frac = max(0.0, min(1.0, (params.t_amb_k - temp_k) / (params.t_amb_k - 77.0)))
    target_77 = params.vmin_sram_77k_assist if assist else params.vmin_sram_77k_no_assist
    return params.vmin_sram_300k - frac * (params.vmin_sram_300k - target_77)


def evaluate_point(
    name: str,
    temp_k: float,
    vdd_tensor: float,
    vdd_sram: float,
    retuned_vth: bool,
    sram_assist: bool,
    params: CryoTechParams = CryoTechParams(),
    ideal_carnot: bool = False,
) -> OperatingPoint:
    vth = vth_at_temp(temp_k, retuned=retuned_vth, params=params)
    vmin_req = sram_vmin(temp_k, assist=sram_assist, params=params)
    sram_valid = vdd_sram >= vmin_req - 1e-9

    mu = mobility_factor(temp_k, params.t_amb_k)
    ss = subthreshold_swing(temp_k, params)

    overdrive = vdd_tensor - vth
    if overdrive > 0.015:
        freq_ghz = params.f0_ghz * mu * (overdrive ** params.alpha_delay) / vdd_tensor
    else:
        f_edge = params.f0_ghz * mu * (0.015 ** params.alpha_delay) / max(vdd_tensor, 0.1)
        freq_ghz = f_edge * (10.0 ** ((overdrive - 0.015) / ss))

    tmac_s = freq_ghz * params.macs_per_cycle / 1000.0

    p_dyn_tensor = params.act_tensor * params.c_tensor_nf * (vdd_tensor ** 2) * freq_ghz
    p_dyn_sram = params.act_sram * params.c_sram_nf * (vdd_sram ** 2) * freq_ghz
    p_dyn = p_dyn_tensor + p_dyn_sram

    decades_300 = params.vth_300k / params.ss_300k_v_dec
    decades_t = vth / ss
    leak_scale = 10.0 ** (decades_300 - decades_t)
    dibl_tensor = 10.0 ** (0.08 * (vdd_tensor - 0.75) / ss)
    dibl_sram = 10.0 ** (0.08 * (vdd_sram - 0.75) / ss)
    p_leak_tensor = params.i_leak_300k_tensor_a * leak_scale * dibl_tensor * vdd_tensor
    p_leak_sram = params.i_leak_300k_sram_a * leak_scale * dibl_sram * vdd_sram
    p_leak = p_leak_tensor + p_leak_sram

    p_die = p_dyn + p_leak
    cop = carnot_cop(temp_k, params.t_amb_k) if ideal_carnot else practical_cop(temp_k, params)
    mult = wall_plug_multiplier(temp_k, params=params, ideal_carnot=ideal_carnot)

    parasitic_w = params.p_parasitic_cryo_w * max(0.0, (params.t_amb_k - temp_k) / (params.t_amb_k - 77.0))
    p_wall = (p_die + parasitic_w) * mult if temp_k < params.t_amb_k else p_die * mult

    e_die_fj = (p_die / max(tmac_s, 1e-12)) * 1000.0
    e_wall_fj = (p_wall / max(tmac_s, 1e-12)) * 1000.0

    return OperatingPoint(
        name=name,
        temp_k=temp_k,
        vdd_tensor=vdd_tensor,
        vdd_sram=vdd_sram,
        vth=vth,
        freq_ghz=freq_ghz,
        tops=tmac_s,
        p_dyn_w=p_dyn,
        p_leak_w=p_leak,
        p_die_w=p_die,
        cop_used=cop,
        wall_multiplier=mult,
        p_wall_w=p_wall,
        energy_die_fj_per_mac=e_die_fj,
        energy_wall_fj_per_mac=e_wall_fj,
        sram_valid=sram_valid,
    )


def baseline_300k_cmos(params: CryoTechParams = CryoTechParams()) -> OperatingPoint:
    """Strong 300K liquid-cooled CMOS tensor-core baseline (Vdd=0.75V)."""
    return evaluate_point(
        name="Baseline-300K-CMOS",
        temp_k=300.0,
        vdd_tensor=0.75,
        vdd_sram=0.75,
        retuned_vth=False,
        sram_assist=False,
        params=params,
    )


def algo1_dual_rail_cryo_ntv(
    params: CryoTechParams = CryoTechParams(),
    min_tmac_s: float = 40.0,
) -> OperatingPoint:
    """
    Novel Algorithm 1: DualRail-CryoNTV-CoOpt
    Decouples Vdd_tensor (near-threshold on Vt-retuned 77K logic, Vth=0.15V) from
    Vdd_sram (clamped to assist-enabled Vmin_sram=0.40V) and solves exact 1D
    minimization of wall-plug fJ/MAC subject to throughput >= min_tmac_s.
    """
    v_sram = sram_vmin(77.0, assist=True, params=params)
    best: OperatingPoint | None = None
    for i in range(180, 751):
        v_t = i / 1000.0
        pt = evaluate_point(
            name="Algo1-DualRail-CryoNTV",
            temp_k=77.0,
            vdd_tensor=v_t,
            vdd_sram=v_sram,
            retuned_vth=True,
            sram_assist=True,
            params=params,
        )
        if pt.sram_valid and pt.tops >= min_tmac_s:
            if best is None or pt.energy_wall_fj_per_mac < best.energy_wall_fj_per_mac:
                best = pt
    assert best is not None
    return best


def algo2_cop_pareto_frontier(
    params: CryoTechParams = CryoTechParams(),
    min_tmac_s: float = 35.0,
) -> Tuple[List[OperatingPoint], float]:
    """
    Novel Algorithm 2: COP-Pareto-ThermalIsoPower-Allocator
    Sweeps (T, Vdd_tensor) jointly across 77K..300K, extracts the non-dominated
    Pareto frontier over (wall-plug energy fJ/MAC, throughput TMAC/s), and computes
    the exact minimum practical COP breakeven threshold where 77K beats 300K.
    """
    candidates: List[OperatingPoint] = []
    temps = [77.0, 90.0, 110.0, 140.0, 180.0, 220.0, 260.0, 300.0]
    for temp in temps:
        retuned = temp <= 140.0
        assist = temp <= 140.0
        v_sram = sram_vmin(temp, assist=assist, params=params)
        for v_mv in range(200, 901, 10):
            v_t = v_mv / 1000.0
            pt = evaluate_point(
                name=f"Pareto-T{int(temp)}K-V{v_mv}mV",
                temp_k=temp,
                vdd_tensor=v_t,
                vdd_sram=max(v_sram, v_t) if temp > 140.0 else v_sram,
                retuned_vth=retuned,
                sram_assist=assist,
                params=params,
            )
            if pt.sram_valid and pt.tops >= min_tmac_s:
                candidates.append(pt)

    candidates.sort(key=lambda p: (-p.tops, p.energy_wall_fj_per_mac))
    frontier: List[OperatingPoint] = []
    min_e = float("inf")
    for pt in candidates:
        if pt.energy_wall_fj_per_mac < min_e - 1e-9:
            frontier.append(pt)
            min_e = pt.energy_wall_fj_per_mac
    frontier.sort(key=lambda p: p.energy_wall_fj_per_mac)

    base_300 = baseline_300k_cmos(params)
    a1 = algo1_dual_rail_cryo_ntv(params, min_tmac_s=min_tmac_s)
    e_die_plus_par = ((a1.p_die_w + params.p_parasitic_cryo_w) / a1.tops) * 1000.0
    ratio = base_300.energy_wall_fj_per_mac / e_die_plus_par
    cop_breakeven = 1.0 / max(ratio - 1.0, 1e-9)
    return frontier, cop_breakeven


def falsified_f1_single_rail_std_vt(params: CryoTechParams = CryoTechParams()) -> OperatingPoint:
    """F1: Single-rail 77K with standard 300K Vt (shifts to 0.37V) locked to SRAM Vmin=0.55V."""
    v_min = sram_vmin(77.0, assist=False, params=params)
    return evaluate_point(
        name="F1-SingleRail-77K-StdVt",
        temp_k=77.0,
        vdd_tensor=v_min,
        vdd_sram=v_min,
        retuned_vth=False,
        sram_assist=False,
        params=params,
    )


def falsified_f2_deep_subthreshold_overscale(params: CryoTechParams = CryoTechParams()) -> OperatingPoint:
    """F2: Pushing tensor-core Vdd to 0.145V (deep subthreshold) -> frequency collapse, parasitic wall."""
    v_sram = sram_vmin(77.0, assist=True, params=params)
    return evaluate_point(
        name="F2-SubThreshold-OverScale",
        temp_k=77.0,
        vdd_tensor=0.145,
        vdd_sram=v_sram,
        retuned_vth=True,
        sram_assist=True,
        params=params,
    )


def falsified_f3_naive_carnot_budgeting(params: CryoTechParams = CryoTechParams()) -> Dict[str, float]:
    """F3: Sizing 77K facility power using ideal Carnot COP instead of practical eta_cryo=0.28."""
    a1 = algo1_dual_rail_cryo_ntv(params)
    ideal_pt = evaluate_point(
        name="F3-IdealCarnot-Estimate",
        temp_k=77.0,
        vdd_tensor=a1.vdd_tensor,
        vdd_sram=a1.vdd_sram,
        retuned_vth=True,
        sram_assist=True,
        params=params,
        ideal_carnot=True,
    )
    underestimation_ratio = a1.p_wall_w / ideal_pt.p_wall_w
    return {
        "ideal_cop": ideal_pt.cop_used,
        "practical_cop": a1.cop_used,
        "ideal_wall_w": ideal_pt.p_wall_w,
        "actual_wall_w": a1.p_wall_w,
        "underestimation_factor": underestimation_ratio,
    }


def run_benchmark() -> Dict[str, object]:
    params = CryoTechParams()
    base = baseline_300k_cmos(params)
    a1 = algo1_dual_rail_cryo_ntv(params, min_tmac_s=40.0)
    frontier, cop_star = algo2_cop_pareto_frontier(params, min_tmac_s=35.0)
    f1 = falsified_f1_single_rail_std_vt(params)
    f2 = falsified_f2_deep_subthreshold_overscale(params)
    f3 = falsified_f3_naive_carnot_budgeting(params)
    return {
        "baseline_300k": base,
        "algo1": a1,
        "algo2_frontier": frontier,
        "cop_breakeven": cop_star,
        "f1": f1,
        "f2": f2,
        "f3": f3,
    }
