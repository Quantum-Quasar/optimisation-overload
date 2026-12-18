#!/usr/bin/env python3
"""
Deterministic Loop-2 Research Sweeps for `dvfs-energy-pareto/`:
  1. Novel Method 1 (`Op-KKT-DVFS`):
     - Exact KKT water-filling per-operator frequency vector (QKV, Attn, FFN, Norm/Comm)
       for both decode (B=64, L=2048) and prefill (chunk=512).
     - Switching-latency sweep & exact crossover delta_t_switch* showing where naive
       per-layer DVFS breaks down vs. Fused Block-Level Op-KKT-DVFS.
  2. Coupled Thermal-RC Physics & Adversarial Leakage-Ignorance Falsification:
     - Linearized stability parameter rho = beta_T * R_th * P_leak(V, T) & saddle-node runaway R_th.
     - Leakage-ignorant planner vs. Coupled MPC-Thermal-DVFS under bursty prefill.
  3. Novel Method 2 (`Rack-PD-PowerShift` + `MPC-Thermal-DVFS`):
     - 16x H100 SXM5 10.0 kW rack (8P + 8D) & 16x B200 SXM 10.0 kW GPU cap rack (6P + 10D):
       head-to-head comparison of Static 50/50, Uniform Power Cap, Rack-PD-PowerShift,
       and Rack-PD-PowerShift + MPC-Thermal-DVFS.

Writes structured JSON to `dvfs-energy-pareto/results/loop2_summary.json`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

PKG_DIR = Path(__file__).resolve().parent


def _load_loop2_modules():
    pkg_name = "dvfs_energy_pareto"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PKG_DIR)]
        sys.modules[pkg_name] = pkg

    mods = {}
    for mod_name in ("gpu_power_model", "thermal_rc_model", "op_kkt_dvfs", "rack_pd_mpc"):
        full = f"{pkg_name}.{mod_name}"
        if full not in sys.modules:
            spec = importlib.util.spec_from_file_location(full, PKG_DIR / f"{mod_name}.py")
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
        mods[mod_name] = sys.modules[full]
    return mods["gpu_power_model"], mods["thermal_rc_model"], mods["op_kkt_dvfs"], mods["rack_pd_mpc"]


gpm, trc, kkt, rpm = _load_loop2_modules()


def run_loop2_experiments() -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. Op-KKT-DVFS Decode (B=64, KV=2048) & Prefill (chunk=512) switching-latency sweeps
    out["op_kkt_decode_b64_h100"] = kkt.sweep_switching_latency_crossover(
        gpu=gpm.H100_SXM,
        model=gpm.LLAMA3_70B_FP8,
        batch_size=64,
        tokens_per_seq=1,
        avg_kv_len=2048,
        phase="decode",
        deadline_slack_factor=1.08,
    )
    out["op_kkt_prefill_512_h100"] = kkt.sweep_switching_latency_crossover(
        gpu=gpm.H100_SXM,
        model=gpm.LLAMA3_70B_FP8,
        batch_size=1,
        tokens_per_seq=512,
        avg_kv_len=1024,
        phase="prefill",
        deadline_slack_factor=1.12,
        switch_latencies_us=(0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 250.0, 500.0),
    )

    # 2. Thermal-RC stability & adversarial leakage-ignorance falsification
    out["thermal_stability_h100_83c"] = trc.thermal_stability_metrics(
        gpm.H100_SXM, trc.H100_THERMAL, gpm.H100_SXM.f_max_mhz, 83.0
    )
    out["thermal_runaway_bifurcation_h100"] = trc.thermal_runaway_bifurcation_rth(
        gpm.H100_SXM, trc.H100_THERMAL
    )
    out["leakage_ignorance_adversarial_h100"] = trc.simulate_leakage_ignorance_adversarial(
        gpm.H100_SXM, trc.H100_THERMAL
    )

    # 3. Disaggregated PD Rack Power-Budget Shifting + MPC-Thermal-DVFS
    policies = (
        "static_50_50_partition",
        "uniform_power_cap",
        "rack_pd_powershift",
        "rack_pd_powershift_mpc",
    )

    h100_rack = rpm.default_h100_10kw_rack()
    out["rack_h100_10kw"] = [
        asdict(rpm.simulate_disaggregated_rack(h100_rack, pol)) for pol in policies
    ]

    b200_rack = rpm.default_b200_10kw_rack()
    out["rack_b200_10kw"] = [
        asdict(rpm.simulate_disaggregated_rack(b200_rack, pol)) for pol in policies
    ]

    res_dir = PKG_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "loop2_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def print_summary(out: Dict[str, Any]) -> None:
    print("=== 1. Op-KKT-DVFS (Decode B=64, KV=2048, H100) ===")
    d = out["op_kkt_decode_b64_h100"]
    print(f"  f* (0 us switch): {d['op_kkt_zero_switch_freqs_mhz']} | lambda={d['op_kkt_zero_switch_lambda_w']} W | max_res={d['op_kkt_zero_switch_max_residual_w']:.2e} W")
    print(f"  Gain vs max-clock: {d['op_kkt_gain_over_max_clock_pct']}% | Gain vs uniform DVFS: {d['op_kkt_gain_over_uniform_pct']}% | Crossover dt_sw*: {d['crossover_switch_latency_us']} us")

    print("\n=== 2. Op-KKT-DVFS (Prefill chunk=512, KV=1024, H100) ===")
    p = out["op_kkt_prefill_512_h100"]
    print(f"  f* (0 us switch): {p['op_kkt_zero_switch_freqs_mhz']} | lambda={p['op_kkt_zero_switch_lambda_w']} W | max_res={p['op_kkt_zero_switch_max_residual_w']:.2e} W")
    print(f"  Gain vs max-clock: {p['op_kkt_gain_over_max_clock_pct']}% | Gain vs uniform DVFS: {p['op_kkt_gain_over_uniform_pct']}% | Crossover dt_sw*: {p['crossover_switch_latency_us']} us")

    print("\n=== 3. Thermal-RC Leakage-Ignorance Falsification (H100) ===")
    li = out["leakage_ignorance_adversarial_h100"]
    tb = out["thermal_runaway_bifurcation_h100"]
    print(f"  Saddle-node runaway R_th: {tb['r_th_saddle_node_k_per_w']} K/W (T*={tb['t_saddle_node_c']} C)")
    print(f"  Leakage-ignorant: max_T={li['leakage_ignorant_max_temp_c']} C, PROCHOT={li['leakage_ignorant_prochot_time_s']}s, model_err={li['leakage_ignorant_max_model_error_c']} C")
    print(f"  Coupled MPC:      max_T={li['coupled_mpc_max_temp_c']} C, PROCHOT={li['coupled_mpc_prochot_time_s']}s, prefill_gain=+{li['prefill_throughput_gain_pct']}%")

    print("\n=== 4. Disaggregated Rack PD PowerShift + MPC-Thermal-DVFS (H100 10kW Rack) ===")
    for r in out["rack_h100_10kw"]:
        print(
            f"  {r['policy']:24s} | avgP={r['avg_rack_gpu_power_w']:6.1f}W | shift={r['avg_shifted_power_w']:6.1f}W | "
            f"p99_TTFT={r['p99_prefill_ttft_ms']:7.1f}ms | preSLO={r['prefill_slo_attainment_pct']:5.1f}% | "
            f"maxT={r['max_junction_temp_c']:5.2f}C | PROCHOT={r['prochot_cliff_events']:2d} ({r['prochot_gpu_seconds']:4.1f} gpu-s) | "
            f"J/tok={r['joules_per_output_token']:.4f}"
        )

    print("\n=== 5. Disaggregated Rack PD PowerShift + MPC-Thermal-DVFS (B200 10kW GPU Rack) ===")
    for r in out["rack_b200_10kw"]:
        print(
            f"  {r['policy']:24s} | avgP={r['avg_rack_gpu_power_w']:6.1f}W | shift={r['avg_shifted_power_w']:6.1f}W | "
            f"p99_TTFT={r['p99_prefill_ttft_ms']:7.1f}ms | preSLO={r['prefill_slo_attainment_pct']:5.1f}% | "
            f"maxT={r['max_junction_temp_c']:5.2f}C | PROCHOT={r['prochot_cliff_events']:2d} ({r['prochot_gpu_seconds']:4.1f} gpu-s) | "
            f"J/tok={r['joules_per_output_token']:.4f}"
        )


if __name__ == "__main__":
    data = run_loop2_experiments()
    print_summary(data)
