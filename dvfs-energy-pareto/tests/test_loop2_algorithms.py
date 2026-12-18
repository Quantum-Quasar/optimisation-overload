"""
Deterministic unit, KKT-optimality, thermal-RC stability, adversarial-falsification,
and disaggregated rack PD power-shifting + MPC tests for `dvfs-energy-pareto/` Loop 2.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

PKG_DIR = Path(__file__).resolve().parent.parent


def _load_loop2():
    pkg_name = "dvfs_energy_pareto"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PKG_DIR)]
        sys.modules[pkg_name] = pkg
    out = {}
    for name in ("gpu_power_model", "thermal_rc_model", "op_kkt_dvfs", "rack_pd_mpc"):
        full = f"{pkg_name}.{name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, PKG_DIR / f"{name}.py")
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
        out[name] = sys.modules[full]
    return out["gpu_power_model"], out["thermal_rc_model"], out["op_kkt_dvfs"], out["rack_pd_mpc"]


gpm, trc, kkt, rpm = _load_loop2()


# ----------------------------------------------------------------------
# 1. Coupled Thermal-RC Physics & Leakage-Feedback Invariants
# ----------------------------------------------------------------------
def test_thermal_power_matches_loop1_at_tref_and_increases_with_temp():
    p1 = gpm.H100_SXM.total_power(1980.0, u_sm=1.0, u_mem=0.65)
    p2_ref = trc.thermal_power_breakdown(
        gpm.H100_SXM, trc.H100_THERMAL, 1980.0, u_sm=1.0, u_mem=0.65, temp_c=trc.H100_THERMAL.t_ref_c
    )[0]
    p2_hot = trc.thermal_power_breakdown(
        gpm.H100_SXM, trc.H100_THERMAL, 1980.0, u_sm=1.0, u_mem=0.65, temp_c=83.0
    )[0]
    assert math.isclose(p1, p2_ref, rel_tol=1e-9)
    assert p2_hot > p2_ref + 35.0  # Substantial exponential leakage rise from 65 C -> 83 C


def test_thermal_rc_rk4_matches_exact_linear_exponential_solution():
    # When include_temp_leakage=False, C_th dT/dt = P - (T - T_amb)/R_th has exact closed form
    gpu = gpm.H100_SXM
    th = trc.H100_THERMAL
    t0 = 55.0
    dt = 2.0
    p_const = trc.thermal_power_breakdown(gpu, th, 1500.0, 0.8, 0.5, t0, include_temp_leakage=False)[0]
    t_ss = th.t_amb_c + th.r_th_k_per_w * p_const
    t_exact = t_ss + (t0 - t_ss) * math.exp(-dt / th.tau_th_s)
    t_rk4, p_rk4 = trc.step_thermal_rc_rk4(gpu, th, t0, 1500.0, 0.8, 0.5, dt, include_temp_leakage=False, n_substeps=4)
    assert abs(t_rk4 - t_exact) < 1e-6
    assert abs(p_rk4 - p_const) < 1e-6


def test_thermal_stability_and_saddle_node_runaway_bifurcation():
    stab = trc.thermal_stability_metrics(gpm.H100_SXM, trc.H100_THERMAL, 1980.0, 83.0)
    assert 0.0 < stab["stability_rho"] < 1.0
    assert stab["feedback_amplification"] > 1.15

    bif = trc.thermal_runaway_bifurcation_rth(gpm.H100_SXM, trc.H100_THERMAL)
    assert 0.08 < bif["r_th_saddle_node_k_per_w"] < 0.11

    # Adversarial check: above saddle-node R_th, unthrottled GPU diverges past 150 C
    degraded = trc.ThermalSpec(
        name="Degraded-Air",
        r_th_k_per_w=bif["r_th_saddle_node_k_per_w"] + 0.02,
        c_th_j_per_k=trc.H100_THERMAL.c_th_j_per_k,
        t_amb_c=trc.H100_THERMAL.t_amb_c,
        t_ref_c=trc.H100_THERMAL.t_ref_c,
        t_max_c=83.0,
        t_release_c=79.0,
        beta_leak_per_k=trc.H100_THERMAL.beta_leak_per_k,
        f_throttle_mhz=900.0,
    )
    t_run = 80.0
    for _ in range(120):
        t_run, _ = trc.step_thermal_rc_rk4(gpm.H100_SXM, degraded, t_run, 1980.0, 1.0, 0.65, 0.5, include_temp_leakage=True)
    assert t_run > 150.0


def test_adversarial_leakage_ignorance_triggers_prochot_while_mpc_avoids():
    res = trc.simulate_leakage_ignorance_adversarial(gpm.H100_SXM, trc.H100_THERMAL)
    assert res["leakage_ignorant_max_temp_c"] >= 83.0
    assert res["leakage_ignorant_prochot_events"] >= 1
    assert res["leakage_ignorant_prochot_time_s"] >= 2.0
    assert res["leakage_ignorant_max_model_error_c"] >= 2.0
    # Coupled MPC-Thermal-DVFS stays strictly below 83 C with zero PROCHOT cliffs and higher throughput
    assert res["coupled_mpc_max_temp_c"] < 83.0
    assert res["coupled_mpc_prochot_events"] == 0
    assert res["prefill_throughput_gain_pct"] > 2.0


# ----------------------------------------------------------------------
# 2. Novel Method 1: Op-KKT-DVFS Water-Filling & Switching Crossover
# ----------------------------------------------------------------------
def test_op_kkt_dvfs_exact_stationarity_and_optimality():
    ops = kkt.build_transformer_layer_operators(gpm.LLAMA3_70B_FP8, batch_size=1, tokens_per_seq=512, avg_kv_len=1024, phase="prefill")
    max_t = sum(kkt.eval_operator_at_freq(gpm.H100_SXM, op, 1980.0)[0] for op in ops) * 80
    deadline = max_t * 1.12

    res_kkt = kkt.solve_op_kkt_dvfs(gpm.H100_SXM, ops, deadline, n_layers=80, n_tokens=512, switch_latency_us=0.0)
    res_unif = kkt.solve_op_kkt_dvfs(
        gpm.H100_SXM, ops, deadline, n_layers=80, n_tokens=512, switch_latency_us=0.0,
        fusion_blocks=(("QKV", "Attn", "FFN", "Norm/Comm"),),
    )
    assert res_kkt.feasible and res_unif.feasible
    assert res_kkt.total_time_ms <= deadline + 1e-6
    assert res_kkt.dual_lambda_w > 0.0
    # KKT stationarity residual < 1e-7 W across all interior operators
    assert res_kkt.max_kkt_residual_w < 1e-7
    # Norm/Comm is purely memory-bound -> pinned to f_min (345 MHz) while compute ops run > 1500 MHz
    assert math.isclose(res_kkt.freqs_mhz["Norm/Comm"], 345.0, abs_tol=0.1)
    assert res_kkt.freqs_mhz["FFN"] > 1500.0
    # Op-KKT strictly beats uniform step DVFS at zero switching latency
    assert res_kkt.total_energy_j < res_unif.total_energy_j


def test_switching_latency_crossover_kills_naive_per_layer_dvfs():
    sw = kkt.sweep_switching_latency_crossover(
        gpu=gpm.H100_SXM, model=gpm.LLAMA3_70B_FP8, batch_size=64, tokens_per_seq=1, avg_kv_len=2048, phase="decode"
    )
    assert 0.2 < sw["crossover_switch_latency_us"] < 10.0
    by_us = {row["switch_latency_us"]: row for row in sw["sweep"]}
    # At 0 us, naive per-layer beats uniform; at >= 20 us, naive per-layer breaks (infeasible / worse energy)
    assert by_us[0.0]["naive_vs_uniform_pct"] < 0.0
    assert not by_us[20.0]["naive_feasible"]
    assert not by_us[100.0]["naive_feasible"]
    # Fused Block-Level Op-KKT-DVFS stays feasible and <= uniform energy across ALL switching latencies
    for row in sw["sweep"]:
        assert row["fused_feasible"]
        assert row["fused_vs_uniform_savings_pct"] >= -1e-6


# ----------------------------------------------------------------------
# 3. Novel Method 2: Rack-PD-PowerShift + MPC-Thermal-DVFS
# ----------------------------------------------------------------------
def test_h100_10kw_rack_pd_powershift_mpc_dominates_static_and_unguarded():
    cfg = rpm.default_h100_10kw_rack()
    r_stat = rpm.simulate_disaggregated_rack(cfg, "static_50_50_partition")
    r_unif = rpm.simulate_disaggregated_rack(cfg, "uniform_power_cap")
    r_shift = rpm.simulate_disaggregated_rack(cfg, "rack_pd_powershift")
    r_mpc = rpm.simulate_disaggregated_rack(cfg, "rack_pd_powershift_mpc")

    # Zero rack power cap violations across all policies
    assert r_mpc.rack_cap_violations == 0
    assert r_mpc.max_rack_gpu_power_w <= cfg.gpu_rack_cap_w + 15.0

    # Dead End: Static 50/50 partitioning collapses Prefill SLO (< 40%)
    assert r_stat.prefill_slo_attainment_pct < 40.0
    assert r_stat.p99_prefill_ttft_ms > 1000.0

    # Dead End: Unguarded Rack-PD-PowerShift hits 83 C PROCHOT cliffs (> 20 events) & degrades SLO
    assert r_shift.prochot_cliff_events >= 20
    assert r_shift.max_junction_temp_c >= 83.0
    assert r_shift.prefill_slo_attainment_pct < 80.0

    # Unified Rack-PD-PowerShift + MPC-Thermal-DVFS:
    # shifts > 2.5 kW, 0 PROCHOT cliffs, maxT < 83 C, 100% Prefill & Decode SLO, lower power than uniform!
    assert r_mpc.avg_shifted_power_w > 2500.0
    assert r_mpc.prochot_cliff_events == 0
    assert r_mpc.max_junction_temp_c < 83.0
    assert r_mpc.prefill_slo_attainment_pct == 100.0
    assert r_mpc.decode_slo_attainment_pct == 100.0
    assert r_mpc.p99_prefill_ttft_ms < 20.0
    assert r_mpc.avg_rack_gpu_power_w < r_unif.avg_rack_gpu_power_w


def test_b200_10kw_rack_pd_powershift_mpc_recovers_slo_and_cuts_energy():
    cfg = rpm.default_b200_10kw_rack()
    r_stat = rpm.simulate_disaggregated_rack(cfg, "static_50_50_partition")
    r_mpc = rpm.simulate_disaggregated_rack(cfg, "rack_pd_powershift_mpc")

    assert r_stat.prefill_slo_attainment_pct < 25.0
    assert r_mpc.prefill_slo_attainment_pct == 100.0
    assert r_mpc.decode_slo_attainment_pct == 100.0
    assert r_mpc.prochot_cliff_events == 0
    assert r_mpc.max_junction_temp_c < 83.0
    assert r_mpc.joules_per_output_token < r_stat.joules_per_output_token
