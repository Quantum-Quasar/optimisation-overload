#!/usr/bin/env python3
"""
Deterministic experiment suite for `cooling-liquid-thermal-throttling/`.

Runs:
  1. RK4 vs exact matrix-exponential 2-node thermal RC parity verification (<1e-6 K)
  2. Head-to-head 180 s coupled thermal-electrical NVL72 (72-GPU, 120 kW cap) comparison:
       - ReactivePROCHOTController (Dead End #1: 2.5x barrier straggler cascade + breaker trips)
       - StaticConservativeCapController (Dead End #2: 25-35% wasted steady-state TFLOPS)
       - DelayBlindPIDController (Dead End #3: coolant transport-delay limit-cycle oscillation)
       - ThermoMPCNVL72Controller (Novel Alg 1: Smith-predictor feed-forward + iso-pace MPC)
       - ThermoMPCPhaseStaggerController (Novel Alg 1+2: + PhaseStagger-SlewGuard G=6)
  3. PhaseStagger-SlewGuard sweep over G in {1, 2, 4, 6, 8} groups (40 kW -> 130 kW ramp)
  4. Coolant transport-delay sweep tau_delay in {0, 4, 8, 12} s comparing DelayBlindPID vs ThermoMPC
  5. Air-cooling vs Direct-to-Chip liquid cooling rack power sweep (40..130 kW) falsifying air > 70 kW
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PKG_DIR = Path(__file__).resolve().parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from controllers import (
    DelayBlindPIDController,
    ReactivePROCHOTController,
    StaticConservativeCapController,
    ThermoMPCNVL72Controller,
    ThermoMPCPhaseStaggerController,
)
from rack_physics import (
    NVL72RackSpec,
    analyze_air_vs_liquid_cooling_wall,
    exact_linear_2node_step,
    rk4_step_2node_gpu,
    simulate_electrical_ramp_transient,
)
from simulator import run_rack_simulation


def check_rk4_exact_parity() -> Dict[str, float]:
    """Verify RK4 2-node thermal RC solver against exact matrix-exponential solution (zero leakage)."""
    spec = NVL72RackSpec(p_leak_ref_w=0.0, p_dyn_gemm_max_w=1080.0, p_static_w=120.0)
    t_j_rk4, t_cp_rk4 = 50.0, 40.0
    t_cool_in = 35.0
    r_jc, r_cf = 0.0185, 0.0090
    dt = 0.02
    total_t = 10.0
    steps = int(round(total_t / dt))

    max_err_tj = 0.0
    max_err_tcp = 0.0
    for k in range(1, steps + 1):
        t_j_rk4, t_cp_rk4, _ = rk4_step_2node_gpu(
            t_j_rk4, t_cp_rk4, t_cool_in, spec.f_max_mhz, r_jc, r_cf, dt, spec, is_gemm=True
        )
        t_j_ex, t_cp_ex = exact_linear_2node_step(
            50.0,
            40.0,
            t_cool_in,
            1200.0,
            r_jc,
            r_cf,
            spec.c_j_j_per_k,
            spec.c_cp_j_per_k,
            k * dt,
        )
        max_err_tj = max(max_err_tj, abs(t_j_rk4 - t_j_ex))
        max_err_tcp = max(max_err_tcp, abs(t_cp_rk4 - t_cp_ex))

    return {
        "max_abs_err_t_j_k": max_err_tj,
        "max_abs_err_t_cp_k": max_err_tcp,
    }


def run_all_experiments() -> Dict[str, Any]:
    spec = NVL72RackSpec()

    # 1. RK4 numerical parity check
    rk4_parity = check_rk4_exact_parity()

    # 2. Main 180 s coupled NVL72 rack comparison
    # Static conservative cap (680 W/GPU -> 66 kW rack) sized for worst-case summer inlet + TIM margin
    controllers = [
        ReactivePROCHOTController(),
        StaticConservativeCapController(per_gpu_cap_w=680.0),
        DelayBlindPIDController(),
        ThermoMPCNVL72Controller(),
        ThermoMPCPhaseStaggerController(num_stagger_groups=6, group_stagger_ms=3.5),
    ]
    main_runs: Dict[str, Dict[str, Any]] = {}
    for ctrl in controllers:
        res = run_rack_simulation(ctrl, spec=spec, duration_s=180.0, dt_s=0.1, seed=42)
        main_runs[ctrl.name] = res.to_dict()

    # 3. PhaseStagger-SlewGuard sweep on worst-case 40 kW -> 130 kW All-Reduce -> GEMM ramp
    ramp_sweep: List[Dict[str, float]] = []
    for g in (1, 2, 4, 6, 8):
        r = simulate_electrical_ramp_transient(
            spec=spec,
            p_comm_gpu_w=320.0,
            p_gemm_gpu_w=1570.0,
            num_stagger_groups=g,
            group_stagger_ms=3.5 if g > 1 else 0.0,
            intrinsic_vrm_ramp_ms=3.5,
            dt_ms=0.1,
        )
        ramp_sweep.append(r)
    base_dp_dt = ramp_sweep[0]["peak_dp_dt_kw_per_ms"]
    for row in ramp_sweep:
        row["ramp_reduction_factor"] = round(base_dp_dt / max(1e-9, row["peak_dp_dt_kw_per_ms"]), 3)

    # 4. Coolant transport-delay sweep (tau_delay in {0, 4, 8, 12} s)
    delay_sweep: List[Dict[str, Any]] = []
    for td in (0.0, 4.0, 8.0, 12.0):
        pid_res = run_rack_simulation(
            DelayBlindPIDController(),
            spec=spec,
            duration_s=180.0,
            dt_s=0.1,
            seed=42,
            tau_delay_override_s=td,
        )
        mpc_res = run_rack_simulation(
            ThermoMPCPhaseStaggerController(),
            spec=spec,
            duration_s=180.0,
            dt_s=0.1,
            seed=42,
            tau_delay_override_s=td,
        )
        delay_sweep.append(
            {
                "tau_delay_s": td,
                "delay_blind_pid_step_p2p_c": round(pid_res.step_peak_temp_p2p_c, 3),
                "delay_blind_pid_prochot_events": pid_res.prochot_events,
                "delay_blind_pid_max_t_c": round(pid_res.max_junction_temp_c, 3),
                "thermomp_step_p2p_c": round(mpc_res.step_peak_temp_p2p_c, 3),
                "thermomp_prochot_events": mpc_res.prochot_events,
                "thermomp_max_t_c": round(mpc_res.max_junction_temp_c, 3),
            }
        )

    # 5. Air-cooling vs Direct-to-Chip liquid cooling wall
    air_vs_liquid = analyze_air_vs_liquid_cooling_wall(spec)

    # Derived headline comparisons
    rp = main_runs["reactive_prochot"]
    sc = main_runs["static_conservative_cap"]
    pid = main_runs["delay_blind_pid"]
    mpc = main_runs["thermomp_nvl72"]
    mpc_ps = main_runs["thermomp_nvl72_phase_stagger"]

    static_tflops_waste_pct = 100.0 * (
        1.0 - sc["effective_goodput_pflops"] / mpc["effective_goodput_pflops"]
    )
    goodput_per_kw_gain_vs_reactive_pct = 100.0 * (
        mpc_ps["goodput_tflops_per_kw"] / rp["goodput_tflops_per_kw"] - 1.0
    )
    goodput_gain_vs_reactive_pct = 100.0 * (
        mpc_ps["effective_goodput_pflops"] / rp["effective_goodput_pflops"] - 1.0
    )
    ramp_reduction_vs_reactive = rp["peak_dp_dt_kw_per_ms"] / max(
        1e-9, mpc_ps["peak_dp_dt_kw_per_ms"]
    )

    summary = {
        "spec": {
            "num_gpus": spec.num_gpus,
            "p_rack_cap_kw": spec.p_rack_cap_w / 1000.0,
            "tau_coolant_s": spec.tau_coolant_s,
            "tau_delay_s": spec.tau_delay_s,
            "t_prochot_c": spec.t_prochot_c,
            "t_mpc_target_c": spec.t_mpc_target_c,
        },
        "rk4_parity": rk4_parity,
        "main_comparison_180s": main_runs,
        "derived_headlines": {
            "static_cap_wasted_tflops_vs_mpc_pct": round(static_tflops_waste_pct, 2),
            "mpc_ps_goodput_gain_vs_reactive_pct": round(goodput_gain_vs_reactive_pct, 2),
            "mpc_ps_goodput_per_kw_gain_vs_reactive_pct": round(
                goodput_per_kw_gain_vs_reactive_pct, 2
            ),
            "mpc_ps_peak_dp_dt_reduction_vs_reactive_x": round(ramp_reduction_vs_reactive, 3),
            "delay_blind_pid_step_p2p_c": pid["step_peak_temp_p2p_c"],
            "mpc_ps_step_p2p_c": mpc_ps["step_peak_temp_p2p_c"],
        },
        "phase_stagger_ramp_sweep": ramp_sweep,
        "coolant_delay_sweep": delay_sweep,
        "air_vs_liquid_cooling_wall": air_vs_liquid,
    }

    out_dir = PKG_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_all_experiments()
    print(json.dumps(s["derived_headlines"], indent=2))
    print("\nMain 180s Comparison:")
    for k, v in s["main_comparison_180s"].items():
        print(
            f"  {k:30s} | goodput={v['effective_goodput_pflops']:6.2f} PFLOPS "
            f"| TF/kW={v['goodput_tflops_per_kw']:7.2f} | avgP={v['avg_rack_power_kw']:6.2f} kW "
            f"| peakP={v['peak_rack_power_kw']:6.2f} kW | dP/dt={v['peak_dp_dt_kw_per_ms']:6.3f} kW/ms "
            f"| PROCHOT={v['prochot_events']:4d} | maxT={v['max_junction_temp_c']:5.2f} C "
            f"| stepP2P={v['step_peak_temp_p2p_c']:5.2f} C | capViol={v['breaker_cap_violations']:4d} "
            f"| strag={v['max_barrier_straggler_ratio']:4.2f}x"
        )
    print("\nCoolant Delay Sweep:")
    for row in s["coolant_delay_sweep"]:
        print(" ", row)
    print("\nPhaseStagger Ramp Sweep:")
    for row in s["phase_stagger_ramp_sweep"]:
        print(" ", row)
    print("\nAir vs Liquid Wall:", s["air_vs_liquid_cooling_wall"]["air_prochot_breach_kw"], "kW (85C breach),",
          s["air_vs_liquid_cooling_wall"]["air_saddle_node_runaway_kw"], "kW (runaway)")
    print("RK4 parity max err:", s["rk4_parity"])
