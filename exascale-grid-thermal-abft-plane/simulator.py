"""End-to-end simulation driver for the Unified Exascale Grid-Thermal-ABFT Control Plane.

Runs three coupled verification & benchmark suites:
1. High-resolution 180s (dt = 0.1s) RK4 rack-level thermal-RC + grid-DR + electrical slew + SDC/ABFT suite.
2. Exact numerical RandProj-FP32-ABFT bit-flip injection suite (clean FPR, sign/exp flips, anti-symmetric dual flips).
3. Multi-seed 7-day (672 x 15-min slots) exascale fleet carbon + grid-frequency DR + Hawkes spot + thermal + ABFT suite.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List
import numpy as np

from physics_models import (
    RackThermalConfig,
    RandProjFP32ABFT,
    build_gpu_thermal_resistances,
    generate_coupled_fleet_trace,
    inject_fp_bit_flip,
    rk4_thermal_step,
)
from controllers import (
    FleetConfig,
    FleetSimMetrics,
    RackSimMetrics,
    simulate_fleet_policy,
    simulate_rack_thermal_grid_abft,
    solve_oracle_dp_exagrid,
    solve_spot_bellman_policy,
)


RACK_CONTROLLERS = [
    "Unified-ExaGrid-ThermalABFT-MPC",
    "Siloed-Greedy-ThermalCarbonSpot",
    "Naive-DMR-StaticGridBlindCap",
    "DelayBlind-PID-CarbonOnly-NoABFT",
]

FLEET_POLICIES = [
    "GridFreq-SpotCarbon-CoDispatch",
    "Unified-NoGridDR-NoCoDispatch",
    "Siloed-Greedy-ThermalCarbonSpot",
    "Naive-DMR-StaticGridBlindCap",
    "DelayBlind-PID-CarbonOnly-NoABFT",
]


def run_rk4_convergence_check(cfg: RackThermalConfig) -> float:
    """Compare dt=0.1s vs dt=0.01s RK4 integration over 10s to verify <1e-5 K numerical parity."""
    r_jc, r_cf = build_gpu_thermal_resistances(cfg, seed=42)
    f_clk = np.full(cfg.n_gpus, 0.94, dtype=np.float64)
    t_j_coarse = np.full(cfg.n_gpus, 62.0, dtype=np.float64)
    t_c_coarse = np.full(cfg.n_gpus, 46.0, dtype=np.float64)
    for _ in range(100):
        t_j_coarse, t_c_coarse, _ = rk4_thermal_step(t_j_coarse, t_c_coarse, f_clk, 38.0, r_jc, r_cf, cfg, 0.1)

    t_j_fine = np.full(cfg.n_gpus, 62.0, dtype=np.float64)
    t_c_fine = np.full(cfg.n_gpus, 46.0, dtype=np.float64)
    for _ in range(1000):
        t_j_fine, t_c_fine, _ = rk4_thermal_step(t_j_fine, t_c_fine, f_clk, 38.0, r_jc, r_cf, cfg, 0.01)

    return float(np.max(np.abs(t_j_coarse - t_j_fine)))


def run_abft_numerical_suite(seed: int = 42) -> Dict[str, float]:
    """Verify RandProj-FP32-ABFT clean FPR, sign/exp detection, and anti-symmetric dual-flip detection vs all-ones."""
    rng = np.random.default_rng(seed)
    abft = RandProjFP32ABFT(rank_r=2, z_alpha=6.0, seed=seed + 1)

    m, k, n = 128, 256, 128
    clean_fp = 0
    clean_trials = 60
    max_clean_fp64_resid = 0.0
    scales = [0.05, 0.5, 2.0, 20.0]

    for i in range(clean_trials):
        s = scales[i % len(scales)]
        a = rng.normal(0.0, s, size=(m, k)).astype(np.float32).astype(np.float64)
        b = rng.normal(0.0, s, size=(k, n)).astype(np.float32).astype(np.float64)
        c_fp32 = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float64)
        det, _, _ = abft.verify_gemm(a, b, c_fp32, rank_r=2)
        if det:
            clean_fp += 1
        # Exact FP64 algebraic linearity check
        u = abft.draw_sketch(m, rank_r=2)
        c_fp64 = a @ b
        rel_err = float(np.max(np.abs((u @ a) @ b - u @ c_fp64))) / (float(np.max(np.abs(u @ c_fp64))) + 1e-12)
        max_clean_fp64_resid = max(max_clean_fp64_resid, rel_err)

    # Single sign/exp bit-flips
    single_det = 0
    single_trials = 120
    flip_types = ["sign", "exp_msb", "exp_mid"]
    for i in range(single_trials):
        s = scales[i % len(scales)]
        a = rng.normal(0.0, s, size=(m, k)).astype(np.float32).astype(np.float64)
        b = rng.normal(0.0, s, size=(k, n)).astype(np.float32).astype(np.float64)
        c_corrupt = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float64)
        ri, cj = int(rng.integers(0, m)), int(rng.integers(0, n))
        # Ensure non-tiny target entry so sign flip is above noise floor
        if abs(c_corrupt[ri, cj]) < 0.25 * s * np.sqrt(k):
            c_corrupt[ri, cj] = 1.2 * s * np.sqrt(k)
        c_corrupt[ri, cj] = inject_fp_bit_flip(c_corrupt[ri, cj], flip_types[i % len(flip_types)])
        det, _, _ = abft.verify_gemm(a, b, c_corrupt, rank_r=2)
        if det:
            single_det += 1

    # Anti-symmetric opposite-sign dual bit-flips (+delta, -delta in same column)
    dual_det_randproj = 0
    dual_det_allones = 0
    dual_trials = 80
    ones_u = np.ones((1, m), dtype=np.float64)
    for i in range(dual_trials):
        a = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float32).astype(np.float64)
        b = rng.normal(0.0, 1.0, size=(k, n)).astype(np.float32).astype(np.float64)
        c_exact = a @ b
        c_corrupt = c_exact.copy()
        r1, r2 = 0, 1
        cj = int(rng.integers(0, n))
        delta = 12.0
        c_corrupt[r1, cj] += delta
        c_corrupt[r2, cj] -= delta
        det_rp, _, _ = abft.verify_gemm(a, b, c_corrupt, rank_r=2)
        if det_rp:
            dual_det_randproj += 1
        # All-ones residual
        resid_ones = float(np.max(np.abs(ones_u @ c_corrupt - (ones_u @ a) @ b)))
        if resid_ones > 1e-6:
            dual_det_allones += 1

    return {
        "clean_fpr_pct": 100.0 * clean_fp / clean_trials,
        "single_flip_det_pct": 100.0 * single_det / single_trials,
        "dual_antisym_randproj_det_pct": 100.0 * dual_det_randproj / dual_trials,
        "dual_antisym_allones_det_pct": 100.0 * dual_det_allones / dual_trials,
        "max_fp64_rel_linearity_err": max_clean_fp64_resid,
    }


def run_all_benchmarks(seeds: List[int] | None = None) -> Dict[str, object]:
    """Run full rack + ABFT + multi-seed fleet simulation suite."""
    seed_list = [42, 101, 202] if seeds is None else seeds
    rack_cfg = RackThermalConfig()
    fcfg = FleetConfig()
    r_jc, r_cf = build_gpu_thermal_resistances(rack_cfg, seed=42)

    rk4_parity_k = run_rk4_convergence_check(rack_cfg)
    rack_results: Dict[str, RackSimMetrics] = {}
    for ctrl in RACK_CONTROLLERS:
        rack_results[ctrl] = simulate_rack_thermal_grid_abft(ctrl, rack_cfg, r_jc, r_cf)

    abft_results = run_abft_numerical_suite(seed=42)
    _, bellman_residual = solve_spot_bellman_policy(672)

    fleet_by_seed: Dict[int, Dict[str, FleetSimMetrics]] = {}
    oracle_by_seed: Dict[int, Dict[str, float]] = {}
    for s in seed_list:
        trace = generate_coupled_fleet_trace(n_days=7, dt_hr=0.25, seed=s)
        oracle_obj, oracle_co2, oracle_migs = solve_oracle_dp_exagrid(trace, fcfg)
        oracle_by_seed[s] = {
            "oracle_shadow_obj": oracle_obj,
            "oracle_op_co2_kg": oracle_co2,
            "oracle_migrations": oracle_migs,
        }
        fleet_by_seed[s] = {}
        for pol in FLEET_POLICIES:
            fleet_by_seed[s][pol] = simulate_fleet_policy(pol, trace, fcfg, rack_cfg, seed=s)

    return {
        "rk4_parity_k": rk4_parity_k,
        "bellman_max_residual": bellman_residual,
        "rack_results": rack_results,
        "abft_results": abft_results,
        "fleet_by_seed": fleet_by_seed,
        "oracle_by_seed": oracle_by_seed,
    }


if __name__ == "__main__":
    res = run_all_benchmarks()
    print(f"RK4 parity (dt=0.1s vs 0.01s): {res['rk4_parity_k']:.3e} K")
    print(f"Bellman DP max residual: {res['bellman_max_residual']:.3e}")
    print("\n=== RACK-LEVEL COUPLED THERMAL-GRID-ABFT (180s, 120 kW NVL72) ===")
    for name, m in res["rack_results"].items():
        print(
            f"{name:36s} | maxTj={m.max_t_j_c:5.2f}C | PROCHOT={m.prochot_events:3d} "
            f"| BrkViol={m.breaker_violations:4d} | DRViol={m.dr_cap_violations:4d} "
            f"| Slew={m.peak_slew_kw_per_ms:5.2f}kW/ms | SDCx={m.sdc_rate_mult_mean:5.2f} "
            f"| Useful={m.effective_useful_pflops:6.2f}PF | Eff={m.goodput_per_kw_tflops:6.1f}TF/kW"
        )
    print("\n=== ABFT NUMERICAL SUITE ===")
    print(res["abft_results"])
    print("\n=== FLEET-LEVEL 7-DAY COUPLED CO-DISPATCH (seed=42) ===")
    f42 = res["fleet_by_seed"][42]
    o42 = res["oracle_by_seed"][42]
    print(f"OracleDP-ExaGrid: shadow_obj=${o42['oracle_shadow_obj']:,.1f}, op_co2={o42['oracle_op_co2_kg']:,.1f} kg, migs={o42['oracle_migrations']}")
    for name, m in f42.items():
        print(
            f"{name:36s} | $/PFh={m.usd_per_useful_pflop_hr:6.3f} | CO2/PFh={m.co2_kg_per_useful_pflop_hr:6.3f} "
            f"| GP={m.effective_goodput_frac*100:5.1f}% | SLA={str(m.sla_met):5s} | Migs={m.migrations:3d} "
            f"| SIGKILL={m.sigkill_events:2d} | PROCHOT_slots={m.prochot_slot_events:3d} "
            f"| SDC_rb={m.sdc_rollbacks:3d} | DR_rev=${m.dr_revenue_usd:6.1f}"
        )
