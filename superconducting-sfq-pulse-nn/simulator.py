"""
Single Flux Quantum (SFQ) / AQFP Superconducting Pulse-Stream Neural Inference
with Josephson-Junction Jitter Bounds vs 300K CMOS.

Deterministic FP64 physical simulator modeling:
- 4.2K liquid-Helium cryocooler Carnot & practical wall-plug multiplier (~450x)
- Josephson-junction (JJ) switching energy across logic families:
  - RSFQ: ~0.2 aJ/JJ dynamic + 20x static DC bias resistor dissipation
  - ERSFQ: ~0.25 aJ/JJ dynamic, zero static bias resistors
  - AQFP (Adiabatic Quantum Flux Parametron): ~10 zJ/JJ (0.01 aJ) adiabatic switching
- Josephson-junction timing jitter accumulation: sigma_tot(D) = sigma_JJ * sqrt(D)
  across unretimed pipeline depth D, timing-window BER = 0.5 * erfc(T_margin / (sqrt(2)*sigma_tot))
- Pulse-stream stochastic/temporal neural MAC energy vs 300K 3nm CMOS (~55 fJ/MAC wall-plug)
- Cryostat 300K->4.2K I/O thermal + electrical heat-leak amortization across reuse factor R
- Novel Algorithm 1: JitterBounded-AQFP-PulseMAC-Scheduler (co-optimizes clock f_clk,
  retiming depth D_stage, and hybrid pulse-stream length L under BER <= 1e-9)
- Novel Algorithm 2: CryoWallPlug-SFQ-vs-CMOS-Pareto-Router (exact wall-plug energy/throughput
  Pareto frontier and minimum weight-reuse I/O amortization threshold R* vs 300K CMOS)
- Falsified Baselines: F1 (Static-Biased RSFQ), F2 (Overclocked 50 GHz Unretimed SFQ Jitter Wall),
  F3 (Off-Chip 300K-DRAM Weight Streaming into 4.2K Cryostat)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class SfqTechParams:
    t_cold_k: float = 4.2               # Liquid Helium operating temperature (K)
    t_amb_k: float = 300.0              # Ambient heat rejection temperature (K)
    eta_4k_carnot: float = 0.157        # Practical 4.2K GM/pulse-tube fraction of Carnot (~450x wall mult)
    e_jj_rsfq_aj: float = 0.22          # RSFQ dynamic switching energy per JJ (aJ = 1e-18 J)
    rsfq_static_to_dyn_ratio: float = 22.0  # DC bias resistor static-to-dynamic power ratio
    e_jj_ersfq_aj: float = 0.26         # ERSFQ dynamic energy per JJ (aJ), zero static bias
    e_jj_aqfp_aj: float = 0.012         # AQFP adiabatic switching energy per JJ (12 zJ = 0.012 aJ)
    jjs_per_pulse_mac: int = 320        # JJs per 8-bit pulse-stream MAC unit
    sigma_jj_ps: float = 0.35           # Per-stage JJ thermal/quantum timing jitter (ps)
    skew_ps: float = 1.8                # Clock distribution skew per retiming stage (ps)
    ber_limit: float = 1e-9             # Hard timing bit-error-rate ceiling per MAC
    e_cmos_wall_fj_mac: float = 55.0    # Strong 300K 3nm CMOS tensor-core wall-plug baseline (fJ/MAC)
    e_io_4k_fj_per_bit: float = 8.0     # 4.2K stage heat load per off-chip weight bit (fJ/bit on 4K stage)
    weight_bits: int = 8                # INT8 neural weights


def carnot_cop_4k(params: SfqTechParams = SfqTechParams()) -> float:
    return params.t_cold_k / (params.t_amb_k - params.t_cold_k)


def wall_multiplier_4k(params: SfqTechParams = SfqTechParams()) -> float:
    cop_real = params.eta_4k_carnot * carnot_cop_4k(params)
    return 1.0 + 1.0 / cop_real


def timing_ber(freq_ghz: float, stage_depth: int, params: SfqTechParams = SfqTechParams()) -> float:
    """Timing-slip BER for an unretimed pipeline of `stage_depth` JJ stages at `freq_ghz`."""
    t_clk_ps = 1000.0 / max(freq_ghz, 1e-6)
    t_margin_ps = 0.5 * t_clk_ps - params.skew_ps
    if t_margin_ps <= 0.0:
        return 0.5
    sigma_tot = params.sigma_jj_ps * math.sqrt(max(stage_depth, 1))
    return 0.5 * math.erfc(t_margin_ps / (math.sqrt(2.0) * sigma_tot))


@dataclass(frozen=True)
class SfqEvalResult:
    name: str
    family: str
    freq_ghz: float
    stage_depth: int
    stream_cycles: int
    weight_reuse: int
    ber: float
    ber_ok: bool
    e_4k_compute_fj_mac: float
    e_4k_io_fj_mac: float
    e_wall_fj_mac: float
    speedup_vs_cmos_energy: float
    mac_throughput_gmac_s: float


def evaluate_sfq_design(
    name: str,
    family: str,
    freq_ghz: float,
    stage_depth: int,
    stream_cycles: int,
    weight_reuse: int,
    num_mac_units: int = 1024,
    params: SfqTechParams = SfqTechParams(),
) -> SfqEvalResult:
    ber = timing_ber(freq_ghz, stage_depth, params)
    ber_ok = ber <= params.ber_limit

    # Retiming overhead: inserting flip-flops/buffers every `stage_depth` stages adds ~20/D % JJs
    retime_overhead = 1.0 + 4.0 / max(stage_depth, 1)
    eff_jjs = params.jjs_per_pulse_mac * retime_overhead

    if family == "RSFQ":
        # Static bias resistors burn constantly every cycle regardless of switching activity
        e_dyn_aj = eff_jjs * params.e_jj_rsfq_aj * (0.35 * stream_cycles)
        e_stat_aj = eff_jjs * params.e_jj_rsfq_aj * params.rsfq_static_to_dyn_ratio * stream_cycles
        e_4k_comp_fj = (e_dyn_aj + e_stat_aj) * 1e-3
    elif family == "ERSFQ":
        e_4k_comp_fj = (eff_jjs * params.e_jj_ersfq_aj * (0.45 * stream_cycles)) * 1e-3
    elif family == "AQFP":
        # Adiabatic energy scales linearly with clock frequency above 5 GHz (quasi-adiabatic loss)
        adiabatic_scale = max(1.0, (freq_ghz / 5.0) ** 1.2)
        e_4k_comp_fj = (eff_jjs * params.e_jj_aqfp_aj * adiabatic_scale * (0.50 * stream_cycles)) * 1e-3
    else:
        raise ValueError(f"Unknown family: {family}")

    # Off-chip 300K->4.2K I/O heat load amortized by on-chip weight reuse R
    e_4k_io_fj = (params.weight_bits * params.e_io_4k_fj_per_bit) / max(weight_reuse, 1)

    mult = wall_multiplier_4k(params)
    e_wall_fj = (e_4k_comp_fj + e_4k_io_fj) * mult
    gmac_s = num_mac_units * freq_ghz / max(stream_cycles, 1)

    return SfqEvalResult(
        name=name,
        family=family,
        freq_ghz=freq_ghz,
        stage_depth=stage_depth,
        stream_cycles=stream_cycles,
        weight_reuse=weight_reuse,
        ber=ber,
        ber_ok=ber_ok,
        e_4k_compute_fj_mac=e_4k_comp_fj,
        e_4k_io_fj_mac=e_4k_io_fj,
        e_wall_fj_mac=e_wall_fj,
        speedup_vs_cmos_energy=params.e_cmos_wall_fj_mac / max(e_wall_fj, 1e-12),
        mac_throughput_gmac_s=gmac_s,
    )


def algo1_jitter_bounded_aqfp_scheduler(
    params: SfqTechParams = SfqTechParams(),
    weight_reuse: int = 2048,
    min_gmac_s: float = 300.0,
) -> SfqEvalResult:
    """
    Novel Algorithm 1: JitterBounded-AQFP-PulseMAC-Scheduler
    Jointly searches (freq_ghz, stage_depth, stream_cycles) for AQFP hybrid
    temporal/rate pulse-stream MACs (stream_cycles in {8, 12, 16}) subject to
    strict JJ jitter BER <= 1e-9 and throughput >= min_gmac_s, minimizing wall-plug fJ/MAC.
    """
    best: SfqEvalResult | None = None
    for f_ghz in (4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0):
        for depth in (4, 8, 12, 16, 24, 32):
            for l_cyc in (8, 12, 16):
                cand = evaluate_sfq_design(
                    name="Algo1-JitterBounded-AQFP",
                    family="AQFP",
                    freq_ghz=f_ghz,
                    stage_depth=depth,
                    stream_cycles=l_cyc,
                    weight_reuse=weight_reuse,
                    params=params,
                )
                if cand.ber_ok and cand.mac_throughput_gmac_s >= min_gmac_s:
                    if best is None or cand.e_wall_fj_mac < best.e_wall_fj_mac:
                        best = cand
    assert best is not None
    return best


def algo2_wall_plug_pareto_and_reuse_bound(
    params: SfqTechParams = SfqTechParams(),
) -> Tuple[List[SfqEvalResult], int]:
    """
    Novel Algorithm 2: CryoWallPlug-SFQ-vs-CMOS-Pareto-Router
    Builds the non-dominated (wall-plug fJ/MAC, GMAC/s) Pareto frontier across
    AQFP and ERSFQ at on-chip weight reuse R=2048, and computes the exact minimum
    weight-reuse I/O amortization threshold R* required for AQFP to beat 300K CMOS.
    """
    cands: List[SfqEvalResult] = []
    for fam in ("AQFP", "ERSFQ"):
        for f_ghz in (4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0):
            for depth in (4, 8, 16):
                for l_cyc in (8, 16):
                    c = evaluate_sfq_design(
                        name=f"Pareto-{fam}-{int(f_ghz)}GHz-D{depth}-L{l_cyc}",
                        family=fam,
                        freq_ghz=f_ghz,
                        stage_depth=depth,
                        stream_cycles=l_cyc,
                        weight_reuse=2048,
                        params=params,
                    )
                    if c.ber_ok:
                        cands.append(c)

    cands.sort(key=lambda r: (-r.mac_throughput_gmac_s, r.e_wall_fj_mac))
    frontier: List[SfqEvalResult] = []
    min_e = float("inf")
    for c in cands:
        if c.e_wall_fj_mac < min_e - 1e-9:
            frontier.append(c)
            min_e = c.e_wall_fj_mac
    frontier.sort(key=lambda r: r.e_wall_fj_mac)

    # Exact minimum weight-reuse R* where Algo 1 AQFP beats 300K CMOS (55 fJ/MAC):
    # (e_4k_comp + 64 / R*) * mult < e_cmos_wall
    a1 = algo1_jitter_bounded_aqfp_scheduler(params)
    mult = wall_multiplier_4k(params)
    max_4k_total = params.e_cmos_wall_fj_mac / mult
    avail_4k_io = max_4k_total - a1.e_4k_compute_fj_mac
    r_star = int(math.ceil((params.weight_bits * params.e_io_4k_fj_per_bit) / max(avail_4k_io, 1e-9)))
    return frontier, r_star


def run_benchmark() -> Dict[str, object]:
    params = SfqTechParams()
    a1 = algo1_jitter_bounded_aqfp_scheduler(params)
    frontier, r_star = algo2_wall_plug_pareto_and_reuse_bound(params)

    # F1: Classic static-biased RSFQ (22x static bias resistor penalty * 450x 4K cooling)
    f1 = evaluate_sfq_design(
        name="F1-StaticBiased-RSFQ-4K",
        family="RSFQ",
        freq_ghz=10.0,
        stage_depth=8,
        stream_cycles=16,
        weight_reuse=2048,
        params=params,
    )
    # F2: Overclocked 50 GHz SFQ across 64 unretimed JJ stages -> timing jitter collapse
    f2 = evaluate_sfq_design(
        name="F2-Overclocked-50GHz-D64-NoRetime",
        family="ERSFQ",
        freq_ghz=50.0,
        stage_depth=64,
        stream_cycles=8,
        weight_reuse=2048,
        params=params,
    )
    # F3: Off-chip weight streaming from 300K DRAM (reuse R=1) into 4.2K cryostat
    f3 = evaluate_sfq_design(
        name="F3-OffChip-WeightStream-R1",
        family="AQFP",
        freq_ghz=a1.freq_ghz,
        stage_depth=a1.stage_depth,
        stream_cycles=a1.stream_cycles,
        weight_reuse=1,
        params=params,
    )
    return {
        "wall_mult_4k": wall_multiplier_4k(params),
        "cmos_wall_fj_mac": params.e_cmos_wall_fj_mac,
        "algo1": a1,
        "algo2_frontier": frontier,
        "reuse_breakeven_r_star": r_star,
        "f1": f1,
        "f2": f2,
        "f3": f3,
    }
