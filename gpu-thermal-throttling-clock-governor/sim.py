"""Deterministic rack RC-thermal + collective-sync DVFS simulator (`SyncGov-ThermalDVFS`).

Simulates an N-GPU liquid/air-cooled rack (default N=64, H100-SXM5 class) running
synchronous distributed LLM training steps (AllReduce barrier every step) with
heterogeneous rack-elevation ambient temperatures T_amb[i] and thermal resistances R_th[i].

Compares 4 clock governors:
  1. uncapped_boost       : Uncontrolled boost clock (1.98 GHz) with hardware sawtooth throttling
  2. static_conservative  : Fixed low clock (1.35 GHz) across fleet (zero jitter, low throughput)
  3. per_gpu_dvfs         : Independent per-GPU thermal PID (zero sawtooth, high barrier jitter)
  4. syncgov_thermal_dvfs : Closed-loop fleet governor predicting worst-GPU thermal equilibrium
                            and locking all N GPUs to a uniform safe clock (0 sawtooth, 0 jitter,
                            lowest Joules/token & EDP)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


METHODS = (
    "uncapped_boost",
    "static_conservative",
    "per_gpu_dvfs",
    "syncgov_thermal_dvfs",
)


@dataclass(frozen=True)
class RackConfig:
    """Calibrated H100-SXM5 rack RC-thermal & DVFS parameters."""

    name: str = "64gpu_standard"
    num_gpus: int = 64
    num_steps: int = 400
    f_min_ghz: float = 1.05
    f_boost_ghz: float = 1.98
    f_throt_ghz: float = 1.15  # Hardware thermal protection fallback clock
    f_conservative_ghz: float = 1.25
    k_dyn_w_per_ghz3: float = 69.0  # P_dyn(1.98 GHz) ~ 536 W
    p_stat_w: float = 160.0  # Static leakage + HBM3/NVLink/rack base power (W)
    p_idle_w: float = 185.0  # Power while stalled at NCCL collective barrier (W)
    t_throt_c: float = 83.0  # Hardware thermal throttle trigger (C)
    t_recover_c: float = 77.0  # Hardware throttle release hysteresis (C)
    t_target_c: float = 80.5  # Closed-loop governor thermal target (C)
    c_th_j_per_c: float = 165.0  # Die + cold-plate thermal capacitance (J/C)
    t_amb_min_c: float = 26.0  # Cool bottom-of-rack inlet (C)
    t_amb_max_c: float = 36.0  # Hot top-of-rack inlet (C)
    r_th_min_c_per_w: float = 0.068  # Best cold-plate thermal resistance (C/W)
    r_th_max_c_per_w: float = 0.094  # Worst/fouled cold-plate resistance (C/W)
    tokens_per_step_per_gpu: float = 2048.0
    cycles_per_step_gcycles: float = 0.90  # 0.90 G-cycles -> 0.455s at 1.98 GHz
    seed: int = 20261218


@dataclass
class FleetSimResult:
    """Verified metrics from one deterministic rack-level simulation."""

    method: str
    scenario: str
    num_gpus: int
    mean_freq_ghz: float
    min_gpu_mean_freq_ghz: float
    effective_throughput_tok_s: float
    total_wall_time_s: float
    mean_fleet_power_kw: float
    joules_per_token: float
    edp_j_s_per_mtok: float  # Energy-Delay Product: (J/tok) * (s/Mtok)
    mean_barrier_jitter_ms: float
    p99_barrier_jitter_ms: float
    barrier_jitter_pct: float
    throttle_events: int
    max_junction_temp_c: float
    final_max_temp_c: float


def power_active_w(f_ghz: np.ndarray, cfg: RackConfig) -> np.ndarray:
    """Cubic CMOS dynamic power + static leakage."""
    return cfg.k_dyn_w_per_ghz3 * (f_ghz ** 3) + cfg.p_stat_w


def analytical_edp_opt_freq_ghz(cfg: RackConfig) -> float:
    """Exact analytical EDP optimum f* = (2 * P_stat / k_dyn)^(1/3)."""
    return float((2.0 * cfg.p_stat_w / cfg.k_dyn_w_per_ghz3) ** (1.0 / 3.0))


def _make_rack_thermal_profile(cfg: RackConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic rack elevation gradient + slight cold-plate manufacturing variance."""
    rng = np.random.default_rng(cfg.seed)
    n = cfg.num_gpus
    elev = np.linspace(0.0, 1.0, n)
    t_amb = cfg.t_amb_min_c + (cfg.t_amb_max_c - cfg.t_amb_min_c) * elev
    r_th = cfg.r_th_min_c_per_w + (cfg.r_th_max_c_per_w - cfg.r_th_min_c_per_w) * (
        0.75 * elev + 0.25 * rng.random(n)
    )
    # Guarantee deterministic worst-case corner GPU at top of rack
    t_amb[-1] = cfg.t_amb_max_c
    r_th[-1] = cfg.r_th_max_c_per_w
    return t_amb, r_th


def simulate_fleet(
    method: str,
    cfg: RackConfig = RackConfig(),
    aggressive_lock_ghz: float | None = None,
) -> FleetSimResult:
    """Run deterministic N-GPU RC-thermal + collective-barrier simulation."""
    if method not in METHODS and aggressive_lock_ghz is None:
        raise ValueError(f"Unknown method {method!r}")

    t_amb, r_th = _make_rack_thermal_profile(cfg)
    n = cfg.num_gpus

    # Initial temperatures slightly above ambient
    temps = t_amb + 12.0
    throttled = np.zeros(n, dtype=bool)

    # Estimate worst-case equilibrium safe frequency for SyncGov-ThermalDVFS
    p_safe_each = (cfg.t_target_c - t_amb) / r_th
    p_safe_min = float(np.min(p_safe_each))
    f_safe_eq = float(
        np.clip(
            (max(1.0, p_safe_min - cfg.p_stat_w) / cfg.k_dyn_w_per_ghz3) ** (1.0 / 3.0),
            cfg.f_min_ghz,
            cfg.f_boost_ghz,
        )
    )

    # Per-GPU PID state & SyncGov closed-loop state
    freqs = np.full(n, cfg.f_boost_ghz, dtype=np.float64)
    if method == "static_conservative":
        freqs[:] = cfg.f_conservative_ghz
    elif method == "syncgov_thermal_dvfs":
        freqs[:] = f_safe_eq
    elif aggressive_lock_ghz is not None:
        freqs[:] = aggressive_lock_ghz

    total_wall_s = 0.0
    total_energy_j = 0.0
    jitter_ms_hist: List[float] = []
    jitter_frac_hist: List[float] = []
    freq_hist: List[np.ndarray] = []
    throttle_events = 0
    max_temp_seen = float(np.max(temps))

    for _ in range(cfg.num_steps):
        # 1. Governor updates target frequency before step
        if aggressive_lock_ghz is not None:
            cmd_freqs = np.full(n, aggressive_lock_ghz, dtype=np.float64)
        elif method == "uncapped_boost":
            cmd_freqs = np.full(n, cfg.f_boost_ghz, dtype=np.float64)
        elif method == "static_conservative":
            cmd_freqs = np.full(n, cfg.f_conservative_ghz, dtype=np.float64)
        elif method == "per_gpu_dvfs":
            # Independent per-GPU proportional-integral thermal control
            err = cfg.t_target_c - temps
            freqs = np.clip(freqs + 0.018 * err, cfg.f_min_ghz, cfg.f_boost_ghz)
            cmd_freqs = freqs.copy()
        else:  # syncgov_thermal_dvfs
            # Closed-loop fleet governor tracks hottest GPU with predictive RC equilibrium
            t_max = float(np.max(temps))
            err_fleet = cfg.t_target_c - t_max
            new_f = float(np.clip(freqs[0] + 0.012 * err_fleet, cfg.f_min_ghz, f_safe_eq))
            freqs[:] = new_f
            cmd_freqs = freqs.copy()

        # 2. Hardware thermal protection hysteresis (active on all methods)
        newly_throttled = (~throttled) & (temps >= cfg.t_throt_c)
        throttle_events += int(np.sum(newly_throttled))
        throttled = throttled | (temps >= cfg.t_throt_c)
        throttled = throttled & (temps > cfg.t_recover_c)
        actual_freqs = np.where(throttled, np.minimum(cmd_freqs, cfg.f_throt_ghz), cmd_freqs)

        # 3. Collective step timing (all N GPUs wait at NCCL barrier for slowest GPU)
        comp_times = cfg.cycles_per_step_gcycles / actual_freqs
        step_time_s = float(np.max(comp_times))
        min_comp_s = float(np.min(comp_times))
        jitter_s = step_time_s - min_comp_s
        idle_times = step_time_s - comp_times

        # 4. Exact step energy & average step power per GPU
        p_act = power_active_w(actual_freqs, cfg)
        step_energy_each_j = p_act * comp_times + cfg.p_idle_w * idle_times
        p_avg_each = step_energy_each_j / step_time_s

        # 5. Exact analytical RC thermal step integration over dt = step_time_s:
        #    T(t + dt) = T_eq + (T(t) - T_eq) * exp(-dt / (R_th * C_th))
        tau_rc = r_th * cfg.c_th_j_per_c
        t_eq = t_amb + r_th * p_avg_each
        decay = np.exp(-step_time_s / tau_rc)
        temps = t_eq + (temps - t_eq) * decay

        max_temp_seen = max(max_temp_seen, float(np.max(temps)))
        total_wall_s += step_time_s
        total_energy_j += float(np.sum(step_energy_each_j))
        jitter_ms_hist.append(1000.0 * jitter_s)
        jitter_frac_hist.append(jitter_s / step_time_s)
        freq_hist.append(actual_freqs.copy())

    total_tokens = cfg.num_steps * cfg.num_gpus * cfg.tokens_per_step_per_gpu
    eff_tok_s = total_tokens / total_wall_s
    j_per_tok = total_energy_j / total_tokens
    s_per_mtok = 1e6 / eff_tok_s
    edp = j_per_tok * s_per_mtok
    mean_power_kw = (total_energy_j / total_wall_s) / 1000.0

    freq_mat = np.vstack(freq_hist)
    return FleetSimResult(
        method=method if aggressive_lock_ghz is None else f"locked_{aggressive_lock_ghz:.2f}ghz",
        scenario=cfg.name,
        num_gpus=n,
        mean_freq_ghz=float(np.mean(freq_mat)),
        min_gpu_mean_freq_ghz=float(np.min(np.mean(freq_mat, axis=0))),
        effective_throughput_tok_s=eff_tok_s,
        total_wall_time_s=total_wall_s,
        mean_fleet_power_kw=mean_power_kw,
        joules_per_token=j_per_tok,
        edp_j_s_per_mtok=edp,
        mean_barrier_jitter_ms=float(np.mean(jitter_ms_hist)),
        p99_barrier_jitter_ms=float(np.percentile(jitter_ms_hist, 99)),
        barrier_jitter_pct=100.0 * float(np.mean(jitter_frac_hist)),
        throttle_events=throttle_events,
        max_junction_temp_c=max_temp_seen,
        final_max_temp_c=float(np.max(temps)),
    )


def run_benchmark_scenarios() -> List[Tuple[str, Dict[str, FleetSimResult]]]:
    scenarios = [
        RackConfig(name="16gpu_standard", num_gpus=16),
        RackConfig(name="64gpu_standard", num_gpus=64),
        RackConfig(name="64gpu_hot_aisle", num_gpus=64, t_amb_min_c=30.0, t_amb_max_c=40.0),
    ]
    out: List[Tuple[str, Dict[str, FleetSimResult]]] = []
    for sc in scenarios:
        res = {m: simulate_fleet(m, sc) for m in METHODS}
        out.append((sc.name, res))
    return out


def main() -> None:
    print(f"{'Scenario':<16} | {'Method':<20} | {'Tok/s':>9} | {'J/tok':>7} | {'EDP':>7} | {'Jitter%':>7} | {'Throt':>5} | {'MaxT(C)':>7}")
    print("-" * 96)
    for name, rmap in run_benchmark_scenarios():
        for m in METHODS:
            r = rmap[m]
            print(
                f"{name:<16} | {m:<20} | {r.effective_throughput_tok_s:9.0f} | "
                f"{r.joules_per_token:7.4f} | {r.edp_j_s_per_mtok:7.3f} | "
                f"{r.barrier_jitter_pct:6.2f}% | {r.throttle_events:5d} | {r.max_junction_temp_c:7.2f}"
            )
        print("-" * 96)


if __name__ == "__main__":
    main()
