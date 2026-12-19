"""Unit and numerical-parity tests for `exascale-grid-thermal-abft-plane/`."""

from __future__ import annotations

import os
import sys
import numpy as np

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from physics_models import (
    RackThermalConfig,
    abft_flop_overhead_frac,
    async_peer_drain_time_s,
    build_gpu_thermal_resistances,
    compute_electrical_slew_kw_per_ms,
    generate_coupled_fleet_trace,
    gpu_power_w,
    invert_uniform_clock_for_rack_cap,
    pfs_emergency_flush_time_s,
    sdc_rate_per_gpu_hr,
)
from controllers import (
    FleetConfig,
    simulate_fleet_policy,
    simulate_rack_thermal_grid_abft,
    solve_oracle_dp_exagrid,
    solve_spot_bellman_policy,
)
from simulator import run_abft_numerical_suite, run_rk4_convergence_check


def test_rk4_thermal_parity_and_exact_power_cap_inversion() -> None:
    cfg = RackThermalConfig()
    err_k = run_rk4_convergence_check(cfg)
    assert err_k < 1e-6, f"RK4 error {err_k} >= 1e-6 K"

    t_j = np.full(cfg.n_gpus, 78.0, dtype=np.float64)
    for cap_kw in (88.0, 105.0, 119.5):
        f_cap = invert_uniform_clock_for_rack_cap(cap_kw, t_j, cfg, active_frac=1.0)
        p_tot_kw = float(np.sum(gpu_power_w(np.full(cfg.n_gpus, f_cap), t_j, cfg, 1.0))) / 1000.0
        assert p_tot_kw <= cap_kw + 1e-6


def test_phase_stagger_slew_and_coupled_sdc_hazard() -> None:
    cfg = RackThermalConfig()
    slew_g1 = compute_electrical_slew_kw_per_ms(88.0, n_stagger_groups=1)
    slew_g6 = compute_electrical_slew_kw_per_ms(88.0, n_stagger_groups=6)
    assert abs(slew_g1 / slew_g6 - 6.0) < 1e-12
    assert slew_g6 < cfg.s_crit_kw_per_ms < slew_g1

    rate_nom = sdc_rate_per_gpu_hr(72.0, slew_g6, cfg)
    rate_prochot_droop = sdc_rate_per_gpu_hr(86.5, slew_g1, cfg)
    assert rate_prochot_droop > 10.0 * rate_nom


def test_randproj_abft_overhead_and_antisymmetric_detection() -> None:
    assert abs(abft_flop_overhead_frac(4096, 2) - 6.0 / 4096.0) < 1e-12
    assert abft_flop_overhead_frac(4096, 3) < 0.0025

    abft_res = run_abft_numerical_suite(seed=42)
    assert abft_res["clean_fpr_pct"] == 0.0
    assert abft_res["single_flip_det_pct"] == 100.0
    assert abft_res["dual_antisym_randproj_det_pct"] == 100.0
    assert abft_res["dual_antisym_allones_det_pct"] == 0.0
    assert abft_res["max_fp64_rel_linearity_err"] < 1e-13


def test_peer_drain_multi_az_vs_single_az_and_pfs() -> None:
    t_m2 = async_peer_drain_time_s(25, 39)
    assert t_m2 < 15.0 < 30.0
    t_m1 = async_peer_drain_time_s(51, 13)
    assert t_m1 > 30.0
    assert pfs_emergency_flush_time_s(51) > 200.0


def test_rack_unified_mpc_eliminates_prochot_and_dr_violations() -> None:
    cfg = RackThermalConfig()
    r_jc, r_cf = build_gpu_thermal_resistances(cfg, seed=42)
    uni = simulate_rack_thermal_grid_abft("Unified-ExaGrid-ThermalABFT-MPC", cfg, r_jc, r_cf)
    silo = simulate_rack_thermal_grid_abft("Siloed-Greedy-ThermalCarbonSpot", cfg, r_jc, r_cf)
    dmr = simulate_rack_thermal_grid_abft("Naive-DMR-StaticGridBlindCap", cfg, r_jc, r_cf)

    assert uni.prochot_events == 0
    assert uni.breaker_violations == 0
    assert uni.dr_cap_violations == 0
    assert uni.max_t_j_c < 82.0
    assert silo.prochot_events > 100
    assert silo.breaker_violations > 100
    assert silo.dr_cap_violations > 400
    assert uni.effective_useful_pflops > 2.0 * dmr.effective_useful_pflops


def test_bellman_dp_and_fleet_codispatch_dominates_baselines() -> None:
    _, max_res = solve_spot_bellman_policy(672)
    assert max_res < 1e-12

    rack_cfg = RackThermalConfig()
    fcfg = FleetConfig()
    trace = generate_coupled_fleet_trace(n_days=7, dt_hr=0.25, seed=42)
    oracle_obj, oracle_co2, oracle_migs = solve_oracle_dp_exagrid(trace, fcfg)
    assert oracle_obj > 0.0 and oracle_co2 > 0.0 and oracle_migs >= 1

    codisp = simulate_fleet_policy("GridFreq-SpotCarbon-CoDispatch", trace, fcfg, rack_cfg, seed=42)
    silo = simulate_fleet_policy("Siloed-Greedy-ThermalCarbonSpot", trace, fcfg, rack_cfg, seed=42)
    dmr = simulate_fleet_policy("Naive-DMR-StaticGridBlindCap", trace, fcfg, rack_cfg, seed=42)
    pid = simulate_fleet_policy("DelayBlind-PID-CarbonOnly-NoABFT", trace, fcfg, rack_cfg, seed=42)

    assert codisp.sla_met and codisp.sigkill_events == 0 and codisp.prochot_slot_events == 0
    assert codisp.usd_per_useful_pflop_hr < silo.usd_per_useful_pflop_hr
    assert codisp.usd_per_useful_pflop_hr < pid.usd_per_useful_pflop_hr
    assert codisp.usd_per_useful_pflop_hr * 8.0 < dmr.usd_per_useful_pflop_hr
    assert codisp.co2_kg_per_useful_pflop_hr < silo.co2_kg_per_useful_pflop_hr
    assert codisp.co2_kg_per_useful_pflop_hr < pid.co2_kg_per_useful_pflop_hr
    assert codisp.co2_kg_per_useful_pflop_hr * 3.5 < dmr.co2_kg_per_useful_pflop_hr
