"""Datacenter Rack-Level Dynamic Power Capping & Inference Throughput-per-Watt Simulator.

Models a 128-GPU disaggregated LLM inference rack (64 Prefill + 64 Decode GPUs)
under PDU power caps, utility/UPS derate events, and bursty request demand with
exact DVFS power-frequency physics, phase-asymmetric throughput elasticity, and
rack-local UPS/BESS transient peak shaving.

Algorithms compared:
  - Alg1: Workload-Aware-Marginal-TPW-Capper (phase-asymmetric KKT allocation)
  - Alg2: UPS-Battery-Shaved-Pareto-MPC (Alg1 + bounded UPS transient peak shaving)
  - D1:   Uniform-Equal-Rack-Cap (dead end: wastes watts on decode, starves prefill)
  - D2:   Uncapped-MaxTDP-Burst (dead end: trips PDU breaker & poor tokens/Watt)
  - D3:   Aggressive-MinFreq-EcoCap (dead end: severe TTFT & TPOT SLA collapse)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class RackConfig:
    name: str
    n_prefill_gpus: int = 64
    n_decode_gpus: int = 64
    p_idle_w: float = 140.0
    p_dyn_w: float = 560.0        # P(1.0) = 700 W per GPU
    dvfs_gamma: float = 2.5
    f_min: float = 0.45
    f_max: float = 1.00
    f_decode_knee: float = 0.68   # HBM memory-wall knee for decode GPUs
    pf_max_tok_s: float = 3200.0  # Max prefill tokens/s per GPU at f=1.0
    dec_max_tok_s: float = 1100.0 # Max decode tokens/s per GPU at f>=f_knee
    base_cap_kw: float = 56.0     # Nominal rack GPU power cap (kW)
    derate_cap_kw: float = 46.0   # Demand-response / UPS-derate cap (kW)
    ups_energy_kj: float = 480.0  # Usable rack UPS/BESS peak-shaving buffer (kJ)
    ups_max_dis_kw: float = 12.0  # Max UPS discharge power (kW)
    ups_max_chg_kw: float = 8.0   # Max UPS recharge power (kW)
    ups_eta: float = 0.94         # Round-trip charge efficiency
    dt_s: float = 10.0            # Control interval (seconds)
    ttft_sla_f_min: float = 0.72  # Minimum effective prefill frequency for TTFT SLA at peak demand
    tpot_sla_f_min: float = 0.62  # Minimum decode frequency for TPOT SLA


@dataclass(frozen=True)
class RackMetrics:
    policy: str
    scenario: str
    total_tokens: float
    total_energy_kj: float
    tokens_per_joule: float       # Equivalent to tokens/s per Watt
    breaker_trip_steps: int
    sla_violation_steps: int
    total_steps: int
    max_grid_power_kw: float
    min_ups_soc_pct: float


def gpu_power_w(cfg: RackConfig, f: float) -> float:
    f_clamped = max(cfg.f_min, min(cfg.f_max, f))
    return cfg.p_idle_w + cfg.p_dyn_w * (f_clamped ** cfg.dvfs_gamma)


def inv_gpu_power_f(cfg: RackConfig, p_w: float) -> float:
    """Exact inverse of gpu_power_w."""
    if p_w <= cfg.p_idle_w + cfg.p_dyn_w * (cfg.f_min ** cfg.dvfs_gamma):
        return cfg.f_min
    if p_w >= cfg.p_idle_w + cfg.p_dyn_w * (cfg.f_max ** cfg.dvfs_gamma):
        return cfg.f_max
    return ((p_w - cfg.p_idle_w) / cfg.p_dyn_w) ** (1.0 / cfg.dvfs_gamma)


def prefill_tok_s(cfg: RackConfig, f: float, demand_frac: float) -> float:
    return cfg.pf_max_tok_s * min(1.0, f) * demand_frac


def decode_tok_s(cfg: RackConfig, f: float, demand_frac: float) -> float:
    eff = 1.0 if f >= cfg.f_decode_knee else (f / cfg.f_decode_knee) ** 0.85
    return cfg.dec_max_tok_s * eff * demand_frac


def verify_dvfs_inverse_parity() -> Dict[str, float]:
    cfg = RackConfig(name="parity")
    max_err = 0.0
    for i in range(45, 101):
        f = i / 100.0
        p = gpu_power_w(cfg, f)
        f_rec = inv_gpu_power_f(cfg, p)
        max_err = max(max_err, abs(f - f_rec))
    return {"dvfs_inv_max_err": max_err}


def _build_trace(scenario_kind: str, n_steps: int = 60) -> List[Tuple[float, float, float]]:
    """Deterministic (prefill_demand, decode_demand, grid_cap_frac) trace."""
    trace: List[Tuple[float, float, float]] = []
    for t in range(n_steps):
        if scenario_kind == "bursty_api_serving":
            # Periodic prefill bursts every 15 steps; nominal grid cap
            burst = 1.0 if (t % 15) in (3, 4, 5, 6) else 0.72
            dec_d = 0.90 if (t % 15) in (4, 5, 6, 7, 8) else 0.78
            cap_frac = 1.0
        elif scenario_kind == "utility_dr_derate":
            # Demand-response event cuts grid cap to derate_cap_kw on steps 20..39
            burst = 0.95 if (t % 12) in (2, 3, 4) else 0.70
            dec_d = 0.85
            cap_frac = 0.0 if 20 <= t < 40 else 1.0
        elif scenario_kind == "long_context_prefill_wave":
            # Heavy prefill wave with sustained decode concurrency
            burst = 1.0 if (t % 10) in (1, 2, 3) else 0.76
            dec_d = 0.92
            cap_frac = 1.0 if t < 35 else 0.5
        else:
            raise ValueError(f"Unknown scenario_kind: {scenario_kind}")
        trace.append((burst, dec_d, cap_frac))
    return trace


def _allocate_phase_aware(
    cfg: RackConfig, budget_kw: float, pf_dem: float, dec_dem: float
) -> Tuple[float, float]:
    """Alg1 KKT allocator: clamp decode at memory-wall knee first, then maximize prefill."""
    budget_w = budget_kw * 1000.0
    # Target decode at memory-wall knee (zero throughput loss above f_decode_knee)
    f_dec = cfg.f_decode_knee
    p_dec_total = cfg.n_decode_gpus * gpu_power_w(cfg, f_dec)

    rem_w = budget_w - p_dec_total
    p_pf_sla_total = cfg.n_prefill_gpus * gpu_power_w(cfg, cfg.ttft_sla_f_min)

    if rem_w >= p_pf_sla_total:
        p_pf_each = rem_w / cfg.n_prefill_gpus
        f_pf = min(cfg.f_max, inv_gpu_power_f(cfg, p_pf_each))
        if pf_dem < 0.78:
            f_pf = min(f_pf, max(cfg.ttft_sla_f_min, pf_dem + 0.06))
    else:
        # Tight derate: shave decode gently toward tpot_sla_f_min to protect prefill TTFT SLA
        f_dec = cfg.tpot_sla_f_min
        p_dec_total = cfg.n_decode_gpus * gpu_power_w(cfg, f_dec)
        p_pf_each = max(0.0, (budget_w - p_dec_total) / cfg.n_prefill_gpus)
        f_pf = inv_gpu_power_f(cfg, p_pf_each)

    return f_pf, f_dec


def simulate_rack(cfg: RackConfig, scenario_kind: str, policy: str) -> RackMetrics:
    trace = _build_trace(scenario_kind)
    n_steps = len(trace)

    ups_e = cfg.ups_energy_kj * 0.85  # Start at 85% SoC
    ups_e_min = cfg.ups_energy_kj * 0.15
    min_ups_e = ups_e

    total_tokens = 0.0
    total_energy_kj = 0.0
    breaker_trips = 0
    sla_violations = 0
    max_grid_kw = 0.0

    for pf_dem, dec_dem, cap_frac in trace:
        grid_cap_kw = cfg.derate_cap_kw + cap_frac * (cfg.base_cap_kw - cfg.derate_cap_kw)
        ups_dis_kw = 0.0
        ups_chg_kw = 0.0

        if policy == "alg1_phase_aware_kkt":
            f_pf, f_dec = _allocate_phase_aware(cfg, grid_cap_kw, pf_dem, dec_dem)
        elif policy == "alg2_ups_shaved_mpc":
            # Check if peak prefill demand needs UPS transient peak shaving
            f_pf_base, f_dec_base = _allocate_phase_aware(cfg, grid_cap_kw, pf_dem, dec_dem)
            # Compute power needed to run prefill at high efficiency (f=0.96 during bursts)
            desired_f_pf = 0.98 if pf_dem >= 0.90 else f_pf_base
            desired_kw = (
                cfg.n_prefill_gpus * gpu_power_w(cfg, desired_f_pf)
                + cfg.n_decode_gpus * gpu_power_w(cfg, cfg.f_decode_knee)
            ) / 1000.0
            if desired_kw > grid_cap_kw and ups_e > ups_e_min:
                avail_dis_kw = min(cfg.ups_max_dis_kw, (ups_e - ups_e_min) / cfg.dt_s)
                ups_dis_kw = min(desired_kw - grid_cap_kw, avail_dis_kw)
                f_pf, f_dec = _allocate_phase_aware(cfg, grid_cap_kw + ups_dis_kw, pf_dem, dec_dem)
            else:
                f_pf, f_dec = f_pf_base, f_dec_base
                # Recharge UPS during valleys using spare grid headroom
                actual_gpu_kw = (
                    cfg.n_prefill_gpus * gpu_power_w(cfg, f_pf)
                    + cfg.n_decode_gpus * gpu_power_w(cfg, f_dec)
                ) / 1000.0
                headroom_kw = max(0.0, grid_cap_kw - actual_gpu_kw)
                if headroom_kw > 0.5 and ups_e < cfg.ups_energy_kj:
                    needed_chg_kw = (cfg.ups_energy_kj - ups_e) / (cfg.dt_s * cfg.ups_eta)
                    ups_chg_kw = min(cfg.ups_max_chg_kw, headroom_kw, needed_chg_kw)
        elif policy == "d1_uniform_equal_cap":
            p_each = (grid_cap_kw * 1000.0) / (cfg.n_prefill_gpus + cfg.n_decode_gpus)
            f_unif = inv_gpu_power_f(cfg, p_each)
            f_pf, f_dec = f_unif, f_unif
        elif policy == "d2_uncapped_max_tdp":
            f_pf, f_dec = cfg.f_max, cfg.f_max
        elif policy == "d3_aggressive_minfreq":
            f_pf, f_dec = 0.50, 0.50
        else:
            raise ValueError(f"Unknown policy: {policy}")

        gpu_kw = (
            cfg.n_prefill_gpus * gpu_power_w(cfg, f_pf)
            + cfg.n_decode_gpus * gpu_power_w(cfg, f_dec)
        ) / 1000.0
        grid_kw = gpu_kw - ups_dis_kw + ups_chg_kw
        max_grid_kw = max(max_grid_kw, grid_kw)

        # Update UPS energy state
        ups_e = ups_e + ups_chg_kw * cfg.dt_s * cfg.ups_eta - ups_dis_kw * cfg.dt_s
        min_ups_e = min(min_ups_e, ups_e)

        # Check PDU breaker trip (tolerance 1e-6 kW for float rounding)
        if grid_kw > grid_cap_kw + 1e-6:
            breaker_trips += 1

        # Check TTFT and TPOT SLAs
        # During high prefill demand (>=0.85), prefill must run >= ttft_sla_f_min to meet TTFT SLA
        pf_sla_req = cfg.ttft_sla_f_min if pf_dem >= 0.85 else cfg.ttft_sla_f_min * 0.82
        if f_pf + 1e-9 < pf_sla_req or f_dec + 1e-9 < cfg.tpot_sla_f_min:
            sla_violations += 1

        step_tok = (
            cfg.n_prefill_gpus * prefill_tok_s(cfg, f_pf, pf_dem)
            + cfg.n_decode_gpus * decode_tok_s(cfg, f_dec, dec_dem)
        ) * cfg.dt_s
        total_tokens += step_tok
        total_energy_kj += grid_kw * cfg.dt_s

    tpj = total_tokens / max(1e-9, total_energy_kj * 1000.0)
    return RackMetrics(
        policy=policy,
        scenario=scenario_kind,
        total_tokens=total_tokens,
        total_energy_kj=total_energy_kj,
        tokens_per_joule=tpj,
        breaker_trip_steps=breaker_trips,
        sla_violation_steps=sla_violations,
        total_steps=n_steps,
        max_grid_power_kw=max_grid_kw,
        min_ups_soc_pct=100.0 * min_ups_e / cfg.ups_energy_kj,
    )


def run_all_benchmarks() -> List[Dict[str, object]]:
    cfg = RackConfig(name="128GPU_Disagg_Rack")
    rows = []
    for kind in ("bursty_api_serving", "utility_dr_derate", "long_context_prefill_wave"):
        rows.append(
            {
                "scenario": kind,
                "alg1": simulate_rack(cfg, kind, "alg1_phase_aware_kkt"),
                "alg2": simulate_rack(cfg, kind, "alg2_ups_shaved_mpc"),
                "d1": simulate_rack(cfg, kind, "d1_uniform_equal_cap"),
                "d2": simulate_rack(cfg, kind, "d2_uncapped_max_tdp"),
                "d3": simulate_rack(cfg, kind, "d3_aggressive_minfreq"),
            }
        )
    return rows


if __name__ == "__main__":
    for row in run_all_benchmarks():
        print(f"=== {row['scenario']} ===")
        for key in ("alg1", "alg2", "d1", "d2", "d3"):
            m: RackMetrics = row[key]  # type: ignore[assignment]
            print(
                f"  {m.policy:24s} | tok={m.total_tokens/1e6:6.2f}M | "
                f"TPW={m.tokens_per_joule:5.2f} tok/J | trips={m.breaker_trip_steps:2d} | "
                f"sla_viol={m.sla_violation_steps:2d}/{m.total_steps}"
            )
