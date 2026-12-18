"""Unit, numerical parity, and falsification tests for `cooling-liquid-thermal-throttling/`."""

from __future__ import annotations

import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from controllers import (
    DelayBlindPIDController,
    ReactivePROCHOTController,
    StaticConservativeCapController,
    ThermoMPCNVL72Controller,
    ThermoMPCPhaseStaggerController,
    solve_uniform_rack_cap_clock,
)
from rack_physics import (
    NVL72RackSpec,
    analyze_air_vs_liquid_cooling_wall,
    exact_linear_2node_step,
    gpu_power_w,
    invert_clock_for_power,
    rk4_step_2node_gpu,
    simulate_electrical_ramp_transient,
    steady_state_rc_temp_with_leakage,
)
from simulator import run_rack_simulation


def test_rk4_exact_matrix_exponential_parity() -> None:
    """RK4 2-node thermal RC integrator must match exact matrix-exponential to < 1e-6 K."""
    spec = NVL72RackSpec(p_leak_ref_w=0.0, p_dyn_gemm_max_w=1080.0, p_static_w=120.0)
    t_j, t_cp = 50.0, 40.0
    t_cool = 35.0
    r_jc, r_cf = 0.0185, 0.0090
    dt = 0.02
    max_err_j = 0.0
    max_err_cp = 0.0
    for k in range(1, 501):
        t_j, t_cp, _ = rk4_step_2node_gpu(
            t_j, t_cp, t_cool, spec.f_max_mhz, r_jc, r_cf, dt, spec, is_gemm=True
        )
        tj_ex, tcp_ex = exact_linear_2node_step(
            50.0, 40.0, t_cool, 1200.0, r_jc, r_cf, spec.c_j_j_per_k, spec.c_cp_j_per_k, k * dt
        )
        max_err_j = max(max_err_j, abs(t_j - tj_ex))
        max_err_cp = max(max_err_cp, abs(t_cp - tcp_ex))
    assert max_err_j < 1e-6
    assert max_err_cp < 1e-6


def test_invert_clock_and_rack_cap_conservation() -> None:
    """Exact clock inversion and O(N) rack breaker cap solver must strictly conserve 120 kW."""
    spec = NVL72RackSpec()
    f = invert_clock_for_power(950.0, 72.0, spec, is_gemm=True)
    assert abs(gpu_power_w(f, 72.0, spec, is_gemm=True) - 950.0) < 1e-6

    t_j = [75.0] * spec.num_gpus
    f_cap = solve_uniform_rack_cap_clock(t_j, spec, cap_margin_w=250.0)
    p_rack = spec.p_aux_w + sum(gpu_power_w(f_cap, tj, spec, is_gemm=True) for tj in t_j)
    assert p_rack <= spec.p_rack_cap_w - 250.0 + 1e-4


def test_phase_stagger_cuts_peak_ramp_over_3x() -> None:
    """PhaseStagger-SlewGuard (G=6) must cut 40 kW -> 130 kW peak dP/dt by > 5x."""
    spec = NVL72RackSpec()
    r1 = simulate_electrical_ramp_transient(spec, 320.0, 1570.0, num_stagger_groups=1, group_stagger_ms=0.0)
    r6 = simulate_electrical_ramp_transient(spec, 320.0, 1570.0, num_stagger_groups=6, group_stagger_ms=3.5)
    assert r1["p_initial_kw"] < 41.0 and r1["p_peak_kw"] > 129.0
    reduction = r1["peak_dp_dt_kw_per_ms"] / r6["peak_dp_dt_kw_per_ms"]
    assert reduction > 5.0


def test_air_cooling_fails_past_70kw_while_liquid_survives_120kw() -> None:
    """Air cooling must breach 85 C below 70 kW and enter thermal runaway < 80 kW; liquid stays stable at 120 kW."""
    spec = NVL72RackSpec()
    wall = analyze_air_vs_liquid_cooling_wall(spec)
    assert wall["air_prochot_breach_kw"] < 70.0
    assert wall["air_saddle_node_runaway_kw"] < 80.0
    row_120 = [r for r in wall["sweep"] if r["rack_power_kw"] == 120.0][0]
    assert row_120["air_stable"] is False
    assert row_120["liquid_stable"] is True
    assert row_120["liquid_t_j_hot_c"] < 100.0


def test_leakage_equilibrium_bifurcation_monotonicity() -> None:
    """Higher thermal resistance must raise equilibrium temperature and eventually lose stability."""
    spec = NVL72RackSpec()
    ok_liq, t_liq = steady_state_rc_temp_with_leakage(1100.0, 38.0, 0.034, spec)
    ok_air, t_air = steady_state_rc_temp_with_leakage(1100.0, 48.0, 0.062, spec)
    assert ok_liq is True and t_liq < 85.0
    assert ok_air is False and t_air == float("inf")


def test_falsification_reactive_prochot_straggler_and_breaker_trips() -> None:
    """Reactive PROCHOT must trigger 2.5x barrier straggler cascades and >120 kW breaker trips."""
    spec = NVL72RackSpec()
    res = run_rack_simulation(ReactivePROCHOTController(), spec=spec, duration_s=120.0, dt_s=0.1, seed=42)
    assert res.prochot_events > 50
    assert res.max_barrier_straggler_ratio >= 2.49
    assert res.breaker_cap_violations > 100
    assert res.peak_rack_power_kw > 125.0


def test_falsification_delay_blind_pid_limit_cycle_oscillation() -> None:
    """Delay-blind PID under 8 s coolant delay must exhibit severe limit-cycle swings vs ThermoMPC."""
    spec = NVL72RackSpec()
    pid = run_rack_simulation(DelayBlindPIDController(), spec=spec, duration_s=180.0, dt_s=0.1, seed=42)
    mpc = run_rack_simulation(ThermoMPCPhaseStaggerController(), spec=spec, duration_s=180.0, dt_s=0.1, seed=42)
    assert pid.step_peak_temp_p2p_c > 15.0
    assert pid.prochot_events > 0
    assert mpc.step_peak_temp_p2p_c < 2.0
    assert mpc.prochot_events == 0


def test_thermomp_phase_stagger_beats_reactive_and_static_cap() -> None:
    """ThermoMPC-NVL72 + PhaseStagger must achieve 0 PROCHOT, 0 cap violations, >5x ramp cut, and >25% TFLOPS over static cap."""
    spec = NVL72RackSpec()
    rp = run_rack_simulation(ReactivePROCHOTController(), spec=spec, duration_s=180.0, dt_s=0.1, seed=42)
    sc = run_rack_simulation(StaticConservativeCapController(680.0), spec=spec, duration_s=180.0, dt_s=0.1, seed=42)
    mpc = run_rack_simulation(ThermoMPCNVL72Controller(), spec=spec, duration_s=180.0, dt_s=0.1, seed=42)
    mpc_ps = run_rack_simulation(ThermoMPCPhaseStaggerController(), spec=spec, duration_s=180.0, dt_s=0.1, seed=42)

    assert mpc.prochot_events == 0 and mpc.breaker_cap_violations == 0
    assert mpc_ps.prochot_events == 0 and mpc_ps.breaker_cap_violations == 0
    assert mpc_ps.max_junction_temp_c < spec.t_prochot_c
    assert mpc_ps.peak_rack_power_kw <= spec.p_rack_cap_w / 1000.0
    assert rp.peak_dp_dt_kw_per_ms / mpc_ps.peak_dp_dt_kw_per_ms > 5.0
    assert mpc_ps.goodput_tflops_per_kw > rp.goodput_tflops_per_kw * 1.15
    assert mpc_ps.effective_goodput_pflops > rp.effective_goodput_pflops * 1.05
    static_waste_pct = 100.0 * (1.0 - sc.effective_goodput_pflops / mpc.effective_goodput_pflops)
    assert 25.0 <= static_waste_pct <= 35.0
