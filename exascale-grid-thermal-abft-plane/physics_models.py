"""Coupled physical, stochastic, and numerical models for the Exascale Grid-Thermal-ABFT Control Plane.

Unifies four interacting 2028+ datacenter physics layers:
1. Rack-level 2-node Cauer/Foster RC direct-to-chip liquid cooling (120 kW NVL72, 72 GPUs/rack)
   with CDU pipe transport delay, exponential silicon leakage, PROCHOT hysteresis, and
   sub-ms electrical bus power-ramp (dP/dt) slew modeling.
2. Thermal & voltage-droop coupled Arrhenius Silent Data Corruption (SDC) hazard model plus
   real NumPy FP32/FP8/FP4 RandProj-FP32-ABFT (Rademacher-Continuous sketch + Higham-RMS gate).
3. Multi-region geo-temporal grid model (carbon intensity, electricity price, grid frequency
   deviations, demand-response power caps & ancillary credits).
4. Correlated Hawkes spot-eviction wave intensity filter & 30s-notice Multi-AZ peer-drain model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import math
import numpy as np


# =============================================================================
# 1. Rack-Level 2-Node RC Liquid-Cooling & Electrical Slew Physics (NVL72)
# =============================================================================

@dataclass(frozen=True)
class RackThermalConfig:
    """120 kW NVL72 direct-to-chip liquid-cooled rack parameters."""
    n_gpus: int = 72
    p_breaker_kw: float = 120.0
    p_base_gpu_w: float = 195.0          # Base uncore + HBM + NVLink idle/static per GPU
    p_dyn_nom_w: float = 1360.0          # Dynamic compute power at f_clk = 1.0 (uncapped rack ~126 kW > 120 kW)
    p_leak_ref_w: float = 95.0           # Silicon leakage at T_ref = 65 C
    t_ref_c: float = 65.0
    beta_leak: float = 0.032             # Exponential leakage coeff (1/K)
    c_j_j_per_k: float = 18.0            # Die thermal capacitance (J/K)
    c_c_j_per_k: float = 140.0           # Cold-plate thermal capacitance (J/K)
    r_jc_nom: float = 0.0145             # Nominal junction-to-coldplate R (K/W)
    r_cf_nom: float = 0.0115             # Nominal coldplate-to-coolant R (K/W)
    t_prochot_c: float = 85.0            # Hardware PROCHOT trip temperature (C)
    t_prochot_release_c: float = 79.0    # Hardware PROCHOT hysteresis release (C)
    prochot_clk_clamp: float = 0.40      # Clock clamp during PROCHOT (2.50x slowdown)
    t_nom_c: float = 72.0                # Nominal junction temperature for SDC baseline
    tau_coolant_s: float = 45.0          # CDU loop thermal time constant (s)
    tau_delay_s: float = 8.0             # Pipe transport delay CDU -> rack manifold (s)
    t_inlet_base_c: float = 34.0         # Baseline CDU supply temperature (C)
    cdu_gain_k_per_kw: float = 0.085     # Steady-state coolant rise per rack kW
    s_crit_kw_per_ms: float = 6.0        # VRM voltage-droop critical slew threshold (kW/ms)
    tflops_nom_per_gpu: float = 1850.0   # FP8/FP4 dense TFLOPS per GPU at f_clk = 1.0


def build_gpu_thermal_resistances(cfg: RackThermalConfig, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic per-GPU (R_jc, R_cf) with top-of-manifold TIM/flow tail."""
    rng = np.random.default_rng(seed)
    r_jc = cfg.r_jc_nom * (1.0 + rng.normal(0.0, 0.04, size=cfg.n_gpus))
    r_cf = cfg.r_cf_nom * (1.0 + rng.normal(0.0, 0.05, size=cfg.n_gpus))
    # Top 4 manifold GPUs exhibit TIM/flow degradation tail (R_tot ~ 0.031 - 0.034 K/W)
    r_jc[-4:] = np.array([0.0172, 0.0178, 0.0184, 0.0190])
    r_cf[-4:] = np.array([0.0138, 0.0142, 0.0146, 0.0150])
    return np.clip(r_jc, 0.011, 0.022), np.clip(r_cf, 0.009, 0.018)


def gpu_power_w(f_clk: np.ndarray, t_j: np.ndarray, cfg: RackThermalConfig, active_frac: float = 1.0) -> np.ndarray:
    """Compute per-GPU power (W): P_base + active_frac * P_dyn * f^2.35 + P_leak(T_j)."""
    f = np.clip(f_clk, 0.15, 1.05)
    p_dyn = active_frac * cfg.p_dyn_nom_w * (f ** 2.35)
    p_leak = cfg.p_leak_ref_w * np.exp(cfg.beta_leak * np.clip(t_j - cfg.t_ref_c, -40.0, 45.0))
    return cfg.p_base_gpu_w + p_dyn + p_leak


def invert_uniform_clock_for_rack_cap(
    p_cap_kw: float,
    t_j: np.ndarray,
    cfg: RackThermalConfig,
    active_frac: float = 1.0,
) -> float:
    """Exact O(N) closed-form uniform clock solving sum_i P_i(f, T_j) <= p_cap_kw * 1000."""
    p_leak = cfg.p_leak_ref_w * np.exp(cfg.beta_leak * np.clip(t_j - cfg.t_ref_c, -40.0, 45.0))
    p_fixed = float(np.sum(cfg.p_base_gpu_w + p_leak))
    budget_dyn = max(0.0, p_cap_kw * 1000.0 - p_fixed)
    denom = cfg.n_gpus * max(active_frac, 1e-6) * cfg.p_dyn_nom_w
    if budget_dyn <= 0.0:
        return 0.15
    f_max = (budget_dyn / denom) ** (1.0 / 2.35)
    return float(np.clip(f_max, 0.15, 1.0))


def rc_thermal_rhs(
    t_j: np.ndarray,
    t_c: np.ndarray,
    p_gpu_w: np.ndarray,
    t_cool_in_c: float,
    r_jc: np.ndarray,
    r_cf: np.ndarray,
    cfg: RackThermalConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """2-node Cauer/Foster RC ODE right-hand side (dT_j/dt, dT_c/dt)."""
    dt_j = (p_gpu_w - (t_j - t_c) / r_jc) / cfg.c_j_j_per_k
    dt_c = ((t_j - t_c) / r_jc - (t_c - t_cool_in_c) / r_cf) / cfg.c_c_j_per_k
    return dt_j, dt_c


def rk4_thermal_step(
    t_j: np.ndarray,
    t_c: np.ndarray,
    f_clk: np.ndarray,
    t_cool_in_c: float,
    r_jc: np.ndarray,
    r_cf: np.ndarray,
    cfg: RackThermalConfig,
    dt_s: float,
    active_frac: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4th-order Runge-Kutta step for coupled 2-node RC + exponential silicon leakage."""
    p1 = gpu_power_w(f_clk, t_j, cfg, active_frac)
    k1_j, k1_c = rc_thermal_rhs(t_j, t_c, p1, t_cool_in_c, r_jc, r_cf, cfg)

    tj2 = t_j + 0.5 * dt_s * k1_j
    tc2 = t_c + 0.5 * dt_s * k1_c
    p2 = gpu_power_w(f_clk, tj2, cfg, active_frac)
    k2_j, k2_c = rc_thermal_rhs(tj2, tc2, p2, t_cool_in_c, r_jc, r_cf, cfg)

    tj3 = t_j + 0.5 * dt_s * k2_j
    tc3 = t_c + 0.5 * dt_s * k2_c
    p3 = gpu_power_w(f_clk, tj3, cfg, active_frac)
    k3_j, k3_c = rc_thermal_rhs(tj3, tc3, p3, t_cool_in_c, r_jc, r_cf, cfg)

    tj4 = t_j + dt_s * k3_j
    tc4 = t_c + dt_s * k3_c
    p4 = gpu_power_w(f_clk, tj4, cfg, active_frac)
    k4_j, k4_c = rc_thermal_rhs(tj4, tc4, p4, t_cool_in_c, r_jc, r_cf, cfg)

    t_j_next = t_j + (dt_s / 6.0) * (k1_j + 2.0 * k2_j + 2.0 * k3_j + k4_j)
    t_c_next = t_c + (dt_s / 6.0) * (k1_c + 2.0 * k2_c + 2.0 * k3_c + k4_c)
    p_next = gpu_power_w(f_clk, t_j_next, cfg, active_frac)
    return t_j_next, t_c_next, p_next


def compute_electrical_slew_kw_per_ms(
    delta_p_kw: float,
    n_stagger_groups: int = 1,
    bus_rise_ms: float = 3.8,
) -> float:
    """Peak rack electrical bus power ramp dP/dt (kW/ms) under G-group PhaseStagger."""
    g = max(1, int(n_stagger_groups))
    return abs(delta_p_kw) / (g * bus_rise_ms)


# =============================================================================
# 2. Thermal-Droop Coupled SDC Hazard & RandProj-FP32-ABFT Numerical Engine
# =============================================================================

def sdc_rate_per_gpu_hr(
    max_t_j_c: float,
    peak_slew_kw_per_ms: float,
    cfg: RackThermalConfig,
    lambda0: float = 2.0e-5,
    alpha_t: float = 0.14,
    gamma_slew: float = 0.45,
) -> float:
    """Coupled thermal (Arrhenius Vmin erosion) + VRM voltage-droop SDC hazard rate."""
    thermal_mult = math.exp(alpha_t * max(0.0, max_t_j_c - cfg.t_nom_c))
    slew_excess = max(0.0, peak_slew_kw_per_ms / cfg.s_crit_kw_per_ms - 1.0)
    droop_mult = 1.0 + gamma_slew * (slew_excess ** 2)
    return lambda0 * thermal_mult * droop_mult


def abft_flop_overhead_frac(n_dim: int, rank_r: int) -> float:
    """Exact FLOP overhead fraction of RandProj-FP32-ABFT: 3r / N for N x N GEMM."""
    return (3.0 * rank_r) / float(n_dim)


class RandProjFP32ABFT:
    """Rademacher-Continuous FP32 ABFT checksum verifier with Adaptive Higham-RMS gate."""

    def __init__(self, rank_r: int = 2, z_alpha: float = 6.0, seed: int = 42):
        self.rank_r = rank_r
        self.z_alpha = z_alpha
        self.rng = np.random.default_rng(seed)

    def draw_sketch(self, m: int, rank_r: int | None = None) -> np.ndarray:
        """Draw U in R^{r x m} with |U_{p,i}| in [1.0, 1.5] (zero dead rows, zero nullspace)."""
        r = self.rank_r if rank_r is None else rank_r
        signs = self.rng.choice([-1.0, 1.0], size=(r, m))
        eta = self.rng.uniform(0.0, 0.5, size=(r, m))
        return (signs * (1.0 + eta)).astype(np.float64)

    def compute_threshold(
        self,
        a: np.ndarray,
        b: np.ndarray,
        u: np.ndarray,
        u_acc: float = 2.0 ** -24,
        u_out: float = 0.0,
        c_approx: np.ndarray | None = None,
    ) -> np.ndarray:
        """Adaptive per-column Higham-RMS threshold tau_{p,j}."""
        k_dim = a.shape[1]
        u_norm = np.linalg.norm(u, axis=1, keepdims=True)
        a_rms = math.sqrt(float(np.mean(a ** 2))) + 1e-12
        b_col_norm = np.linalg.norm(b, axis=0, keepdims=True)
        sigma_acc = u_acc * math.sqrt(k_dim) * u_norm * a_rms * b_col_norm * 2.0
        if u_out > 0.0 and c_approx is not None:
            c_col_rms = np.sqrt(np.mean(c_approx ** 2, axis=0, keepdims=True)) + 1e-12
            sigma_out = u_out * u_norm * c_col_rms / math.sqrt(3.0)
        else:
            sigma_out = 0.0
        return self.z_alpha * np.sqrt(sigma_acc ** 2 + sigma_out ** 2) + 1e-11

    def verify_gemm(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c_obs: np.ndarray,
        rank_r: int | None = None,
        u_acc: float = 2.0 ** -24,
        u_out: float = 0.0,
    ) -> Tuple[bool, float, float]:
        """Return (detected_sdc, max_residual, max_ratio)."""
        u = self.draw_sketch(a.shape[0], rank_r=rank_r)
        lhs = (u @ a) @ b
        rhs = u @ c_obs
        resid = np.abs(rhs - lhs)
        tau = self.compute_threshold(a, b, u, u_acc=u_acc, u_out=u_out, c_approx=c_obs)
        ratio = resid / tau
        max_ratio = float(np.max(ratio))
        return bool(max_ratio > 1.0), float(np.max(resid)), max_ratio


def inject_fp_bit_flip(val: float, flip_type: str = "sign") -> float:
    """Inject IEEE-754 FP32 sign or upper-exponent bit-flip into a scalar."""
    arr = np.array([val], dtype=np.float32)
    bits = arr.view(np.uint32)[0]
    if flip_type == "sign":
        bits ^= np.uint32(1 << 31)
    elif flip_type == "exp_msb":
        bits ^= np.uint32(1 << 30)
    elif flip_type == "exp_mid":
        bits ^= np.uint32(1 << 27)
    else:
        bits ^= np.uint32(1 << 28)
    out = np.array([bits], dtype=np.uint32).view(np.float32)[0]
    if not np.isfinite(out):
        return float(val * 16.0 + 1.0)
    return float(out)


# =============================================================================
# 3. Multi-Region Grid-Frequency, Carbon, Price & Correlated Hawkes Spot Model
# =============================================================================

@dataclass(frozen=True)
class RegionProfile:
    name: str
    base_ci_g_per_kwh: float
    ci_amp_g_per_kwh: float
    solar_phase_hr: float
    base_elec_usd_per_kwh: float
    elec_amp_usd_per_kwh: float
    t_inlet_c: float                     # Regional chilled-water supply temp (C)
    hawkes_mu0_per_hr: float             # Baseline spot eviction rate
    hawkes_wave_prob: float              # Correlated AZ wave probability during peak
    dr_credit_usd_per_kwh: float         # Grid frequency regulation DR payment ($/kWh shed)


# Four inter-continental / intra-continental regions with complementary diurnal solar/wind troughs
DEFAULT_REGIONS: List[RegionProfile] = [
    RegionProfile(
        name="us-west",
        base_ci_g_per_kwh=205.0, ci_amp_g_per_kwh=135.0, solar_phase_hr=13.0,  # Daytime CAISO solar trough ~70 g
        base_elec_usd_per_kwh=0.070, elec_amp_usd_per_kwh=0.042,
        t_inlet_c=33.5, hawkes_mu0_per_hr=0.18, hawkes_wave_prob=0.12,
        dr_credit_usd_per_kwh=0.24,
    ),
    RegionProfile(
        name="us-east",
        base_ci_g_per_kwh=340.0, ci_amp_g_per_kwh=70.0, solar_phase_hr=14.0,   # Higher-carbon gas/PJM home
        base_elec_usd_per_kwh=0.088, elec_amp_usd_per_kwh=0.032,
        t_inlet_c=35.0, hawkes_mu0_per_hr=0.20, hawkes_wave_prob=0.13,
        dr_credit_usd_per_kwh=0.18,
    ),
    RegionProfile(
        name="eu-central",
        base_ci_g_per_kwh=195.0, ci_amp_g_per_kwh=130.0, solar_phase_hr=7.0,   # EU morning solar/wind trough ~65 g
        base_elec_usd_per_kwh=0.072, elec_amp_usd_per_kwh=0.038,
        t_inlet_c=31.0, hawkes_mu0_per_hr=0.22, hawkes_wave_prob=0.15,
        dr_credit_usd_per_kwh=0.22,
    ),
    RegionProfile(
        name="us-south",
        base_ci_g_per_kwh=210.0, ci_amp_g_per_kwh=145.0, solar_phase_hr=1.5,   # ERCOT night wind trough ~65 g
        base_elec_usd_per_kwh=0.058, elec_amp_usd_per_kwh=0.038,
        t_inlet_c=36.0, hawkes_mu0_per_hr=0.17, hawkes_wave_prob=0.12,
        dr_credit_usd_per_kwh=0.28,
    ),
]


@dataclass
class FleetTrace:
    """7-day (672 x 15-min slots) coupled multi-region grid, carbon, DR, and Hawkes spot trace."""
    n_slots: int
    dt_hr: float
    regions: List[RegionProfile]
    ci_g_per_kwh: np.ndarray          # (T, R)
    elec_usd_per_kwh: np.ndarray      # (T, R)
    grid_freq_hz: np.ndarray          # (T, R)
    dr_cap_frac: np.ndarray           # (T, R) in [0.72, 1.00]: fraction of 120 kW rack cap allowed
    hawkes_intensity: np.ndarray      # (T, R) live self-exciting spot eviction hazard
    spot_wave_active: np.ndarray      # (T, R) bool: correlated 80% single-AZ eviction wave occurring
    spot_price_mult: np.ndarray       # (T, R) spot price fraction of OD ($3.50/GPU-hr)


def generate_coupled_fleet_trace(
    n_days: int = 7,
    dt_hr: float = 0.25,
    seed: int = 42,
    regions: List[RegionProfile] | None = None,
) -> FleetTrace:
    """Generate deterministic coupled 7-day carbon, price, grid-frequency DR, and Hawkes spot trace."""
    regs = DEFAULT_REGIONS if regions is None else regions
    n_slots = int(round(n_days * 24.0 / dt_hr))
    n_reg = len(regs)
    rng = np.random.default_rng(seed)

    ci = np.zeros((n_slots, n_reg), dtype=np.float64)
    elec = np.zeros((n_slots, n_reg), dtype=np.float64)
    freq = np.full((n_slots, n_reg), 60.0, dtype=np.float64)
    dr_cap = np.ones((n_slots, n_reg), dtype=np.float64)
    hawkes = np.zeros((n_slots, n_reg), dtype=np.float64)
    wave_active = np.zeros((n_slots, n_reg), dtype=bool)
    spot_mult = np.full((n_slots, n_reg), 0.30, dtype=np.float64)

    eta_hawkes = 0.72
    gamma_hawkes = 2.4

    for r_idx, reg in enumerate(regs):
        r_state = 0.0
        for t in range(n_slots):
            hr = (t * dt_hr) % 24.0
            day = (t * dt_hr) / 24.0
            diurnal = -math.cos(2.0 * math.pi * (hr - reg.solar_phase_hr) / 24.0)
            synoptic = 0.18 * math.sin(2.0 * math.pi * (day + 0.35 * r_idx) / 3.5)
            ci_val = (
                reg.base_ci_g_per_kwh
                + reg.ci_amp_g_per_kwh * (diurnal + synoptic)
                + rng.normal(0.0, 18.0)
            )
            ci[t, r_idx] = max(25.0, ci_val)

            eve_peak = math.exp(-0.5 * ((hr - ((reg.solar_phase_hr + 6.0) % 24.0)) / 2.4) ** 2)
            elec_val = (
                reg.base_elec_usd_per_kwh
                + reg.elec_amp_usd_per_kwh * (0.65 * diurnal + 0.85 * eve_peak)
                + rng.normal(0.0, 0.005)
            )
            elec[t, r_idx] = max(0.018, elec_val)

            f_noise = rng.normal(0.0, 0.035)
            df = -0.14 * eve_peak + f_noise
            if rng.random() < (0.045 + 0.08 * eve_peak):
                df -= rng.uniform(0.10, 0.20)
            freq[t, r_idx] = 60.0 + df
            if freq[t, r_idx] < 59.90:
                frac = 1.0 - min(0.28, max(0.06, (59.92 - freq[t, r_idx]) * 1.45))
                dr_cap[t, r_idx] = frac
            else:
                dr_cap[t, r_idx] = 1.0

            congestion_boost = 1.0 + 1.5 * eve_peak + (0.7 if ci[t, r_idx] < 85.0 else 0.0)
            r_state = r_state * math.exp(-gamma_hawkes * dt_hr)
            lam = reg.hawkes_mu0_per_hr * congestion_boost + eta_hawkes * gamma_hawkes * r_state
            p_wave = min(0.42, reg.hawkes_wave_prob * dt_hr * (1.0 + 1.4 * eve_peak + 0.6 * r_state))
            if rng.random() < p_wave:
                wave_active[t, r_idx] = True
                r_state += 1.0
                lam = reg.hawkes_mu0_per_hr * congestion_boost + eta_hawkes * gamma_hawkes * r_state
            hawkes[t, r_idx] = lam
            spot_mult[t, r_idx] = np.clip(0.27 + 0.05 * eve_peak + 0.025 * min(r_state, 2.0), 0.25, 0.44)

    return FleetTrace(
        n_slots=n_slots,
        dt_hr=dt_hr,
        regions=regs,
        ci_g_per_kwh=ci,
        elec_usd_per_kwh=elec,
        grid_freq_hz=freq,
        dr_cap_frac=dr_cap,
        hawkes_intensity=hawkes,
        spot_wave_active=wave_active,
        spot_price_mult=spot_mult,
    )


def async_peer_drain_time_s(
    n_evict: int,
    n_surv: int,
    s_node_gb: float = 160.0,
    b_d2h_gbps: float = 32.0,
    b_rdma_gbps: float = 25.0,
    t_commit_s: float = 2.8,
) -> float:
    """30s-notice receiver fan-in peer-drain law from spot-preemptible-training-mdp."""
    if n_evict <= 0:
        return 0.0
    if n_surv <= 0:
        return 999.0
    t_d2h = s_node_gb / b_d2h_gbps
    fan_in = max(1.0, float(n_evict) / float(n_surv))
    t_rdma = (s_node_gb / b_rdma_gbps) * fan_in
    return max(t_d2h, t_rdma) + 0.60 * min(t_d2h, t_rdma) + t_commit_s


def pfs_emergency_flush_time_s(
    n_evict: int,
    s_node_gb: float = 160.0,
    b_pfs_gbps: float = 50.0,
) -> float:
    """Synchronous shared-PFS emergency flush time under log2 metadata contention."""
    if n_evict <= 0:
        return 0.0
    contention = 1.0 + 0.17 * math.log2(max(1, n_evict))
    return (n_evict * s_node_gb / b_pfs_gbps) * contention
