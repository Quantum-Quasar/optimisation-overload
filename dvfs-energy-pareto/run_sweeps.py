#!/usr/bin/env python3
"""
Run comprehensive deterministic experiments for `dvfs-energy-pareto/`:
  1. Physics-grounded GPU V-f / Power & Roofline calibration check (H100 SXM5 700W & B200 SXM 1000W)
  2. Dead-end stress test: Underclocking SM past the roofline ridge point into compute-bound decode
  3. SLO-Aware DVFS & Queueing Simulator Pareto sweep across:
     (a) Max-Clock baseline
     (b) Static power caps (`nvidia-smi -pl`)
     (c) Phase-aware SM DVFS
     (d) Token-level / batch-adaptive SLO-aware DVFS
     (e) Fixed-frequency underclocking
  4. Speculative-Decoding "Only Accepted Tokens Count" Energy Accounting:
     - Exact analytical alpha*(B, K) vs. alpha*_lat(B, K) across B in {1..64}, K in {1..8}
     - Speedup-without-energy-savings dead zone
     - High-B, high-K unconditional energy inversion
     - Pairing DVFS with SpecDec: comparison vs. Max-Clock AR and vs. DVFS-optimized AR
     - Draft/target power ratio sensitivity

Outputs structured JSON to `dvfs-energy-pareto/results/summary.json` and prints concise tables.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

# Allow running both as `python3 dvfs-energy-pareto/run_sweeps.py` and as a module
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import importlib.util

# Import package cleanly despite hyphen in directory name
PKG_DIR = Path(__file__).resolve().parent


def _load_local_modules():
    import types

    pkg_name = "dvfs_energy_pareto"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PKG_DIR)]
        sys.modules[pkg_name] = pkg

    mods = {}
    for mod_file in ("gpu_power_model", "dvfs_simulator", "specdec_energy"):
        full_name = f"{pkg_name}.{mod_file}"
        spec = importlib.util.spec_from_file_location(full_name, PKG_DIR / f"{mod_file}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        mods[mod_file] = mod
    return mods["gpu_power_model"], mods["dvfs_simulator"], mods["specdec_energy"]


gpm, sim, sd = _load_local_modules()


def run_all_experiments() -> Dict[str, Any]:
    results: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. GPU Calibration & Roofline Ridge Verification (H100 & B200)
    # ------------------------------------------------------------------
    calib: Dict[str, Any] = {}
    for gpu in (gpm.H100_SXM, gpm.B200_SXM):
        p_tdp, p_dyn, p_stat, p_hbm = gpu.power_breakdown(gpu.f_max_mhz, u_sm=1.0, u_mem=0.65)
        p_dec_max = gpm.evaluate_llm_step(gpu, gpm.LLAMA3_70B_FP8, gpu.f_max_mhz, batch_size=8, avg_kv_len=1024, phase="decode")
        p_dec_opt = gpm.find_energy_optimal_frequency(gpu, gpm.LLAMA3_70B_FP8, batch_size=8, avg_kv_len=1024, phase="decode")
        p_pre_max = gpm.evaluate_llm_step(gpu, gpm.LLAMA3_70B_FP8, gpu.f_max_mhz, batch_size=1, tokens_per_seq=512, avg_kv_len=0, phase="prefill")
        calib[gpu.name] = {
            "tdp_w": gpu.tdp_w,
            "calibrated_tdp_w": round(p_tdp, 2),
            "v_min_v": round(gpu.voltage(gpu.f_min_mhz), 3),
            "v_knee_v": round(gpu.voltage(gpu.f_knee_mhz), 3),
            "v_max_v": round(gpu.voltage(gpu.f_max_mhz), 3),
            "ridge_point_fp8_flop_per_byte": round(gpu.effective_ridge_point("fp8"), 2),
            "ridge_point_bf16_flop_per_byte": round(gpu.effective_ridge_point("bf16"), 2),
            "decode_b8_max_clock_w": round(p_dec_max.p_total_w, 2),
            "decode_b8_max_clock_ms": round(p_dec_max.t_step_ms, 2),
            "decode_b8_max_clock_j_per_tok": round(p_dec_max.energy_per_token_j, 4),
            "decode_b8_opt_freq_mhz": round(p_dec_opt.f_mhz, 1),
            "decode_b8_opt_w": round(p_dec_opt.p_total_w, 2),
            "decode_b8_opt_ms": round(p_dec_opt.t_step_ms, 2),
            "decode_b8_opt_j_per_tok": round(p_dec_opt.energy_per_token_j, 4),
            "decode_b8_energy_savings_pct": round(100.0 * (1.0 - p_dec_opt.energy_per_token_j / p_dec_max.energy_per_token_j), 2),
            "decode_b8_latency_overhead_pct": round(100.0 * (p_dec_opt.t_step_ms / p_dec_max.t_step_ms - 1.0), 2),
            "prefill_512_max_clock_w": round(p_pre_max.p_total_w, 2),
            "prefill_512_regime": p_pre_max.regime,
        }
    results["gpu_calibration"] = calib

    # ------------------------------------------------------------------
    # 2. Dead-End Stress Test: Underclocking SM Past Roofline Ridge
    # ------------------------------------------------------------------
    # Llama-3-70B-FP8 on H100, decode batch B=64 (higher AI -> ridge around ~680 MHz)
    underclock_sweep: List[Dict[str, Any]] = []
    b_cliff = 64
    base_b64 = gpm.evaluate_llm_step(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, gpm.H100_SXM.f_max_mhz, batch_size=b_cliff, avg_kv_len=1024, phase="decode")
    for f in [1980, 1600, 1200, 900, 750, 600, 500, 400, 345]:
        m = gpm.evaluate_llm_step(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, float(f), batch_size=b_cliff, avg_kv_len=1024, phase="decode")
        underclock_sweep.append(
            {
                "f_mhz": f,
                "ridge_freq_mhz": round(m.ridge_freq_mhz, 1),
                "regime": m.regime,
                "t_step_ms": round(m.t_step_ms, 2),
                "p_total_w": round(m.p_total_w, 2),
                "j_per_tok": round(m.energy_per_token_j, 5),
                "slowdown_vs_max": round(m.t_step_ms / base_b64.t_step_ms, 3),
                "energy_vs_max": round(m.energy_per_token_j / base_b64.energy_per_token_j, 3),
            }
        )
    results["roofline_underclock_cliff_b64_h100"] = underclock_sweep

    # ------------------------------------------------------------------
    # 3. SLO-Aware DVFS & Queueing Simulator Pareto Sweep (H100 & B200)
    # ------------------------------------------------------------------
    h100_workload = sim.WorkloadConfig(
        n_requests=180,
        base_arrival_rps=2.0,
        burst_arrival_rps=6.5,
        burst_prob=0.25,
        prompt_mean_tokens=640,
        prompt_max_tokens=2048,
        output_mean_tokens=64,
        output_max_tokens=192,
        prefill_chunk_tokens=256,
        max_batch_size=32,
        slo_ttft_ms=420.0,
        slo_tpot_ms=65.0,
        seed=42,
    )
    h100_controllers = [
        sim.ControllerConfig(policy="max_clock", label="max_clock_1980MHz"),
        sim.ControllerConfig(policy="static_power_cap", label="static_pl_550W", power_cap_w=550.0),
        sim.ControllerConfig(policy="static_power_cap", label="static_pl_450W", power_cap_w=450.0),
        sim.ControllerConfig(policy="static_power_cap", label="static_pl_350W", power_cap_w=350.0),
        sim.ControllerConfig(policy="static_power_cap", label="static_pl_300W", power_cap_w=300.0),
        sim.ControllerConfig(policy="fixed_freq", label="fixed_1200MHz", fixed_freq_mhz=1200.0),
        sim.ControllerConfig(policy="fixed_freq", label="fixed_800MHz", fixed_freq_mhz=800.0),
        sim.ControllerConfig(policy="phase_aware_dvfs", label="phase_aware_dvfs", decode_freq_margin=1.05, switch_latency_ms=0.75),
        sim.ControllerConfig(policy="phase_aware_dvfs", label="phase_aware_kernel_dvfs", decode_freq_margin=1.05, switch_latency_ms=0.05),
        sim.ControllerConfig(policy="slo_aware_dvfs", label="slo_aware_dvfs", decode_freq_margin=1.05, switch_latency_ms=0.75),
        sim.ControllerConfig(policy="slo_aware_dvfs", label="slo_aware_kernel_dvfs", decode_freq_margin=1.05, switch_latency_ms=0.05),
    ]

    h100_runs = [sim.run_simulation(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, h100_workload, c) for c in h100_controllers]
    h100_pareto_ttft = [s.label for s in sim.compute_pareto_frontier(h100_runs, "p99_ttft_ms")]
    h100_pareto_tpot = [s.label for s in sim.compute_pareto_frontier(h100_runs, "p99_tpot_ms")]

    results["h100_queueing_sweep"] = {
        "runs": [
            {
                "label": r.label,
                "policy": r.policy,
                "j_per_out_tok": round(r.joules_per_output_token, 4),
                "avg_power_w": round(r.avg_power_w, 1),
                "p99_ttft_ms": round(r.p99_ttft_ms, 1),
                "p99_tpot_ms": round(r.p99_tpot_ms, 2),
                "joint_slo_pct": round(r.joint_slo_attainment_pct, 2),
                "ttft_slo_pct": round(r.ttft_slo_attainment_pct, 2),
                "tpot_slo_pct": round(r.tpot_slo_attainment_pct, 2),
                "avg_prefill_mhz": round(r.avg_prefill_freq_mhz, 1),
                "avg_decode_mhz": round(r.avg_decode_freq_mhz, 1),
                "n_switches": r.n_freq_switches,
                "switch_energy_j": round(r.switch_energy_j, 2),
            }
            for r in h100_runs
        ],
        "pareto_frontier_ttft": h100_pareto_ttft,
        "pareto_frontier_tpot": h100_pareto_tpot,
    }

    # B200 SXM (1000 W TDP) running Llama-3-70B-FP8 at higher arrival rate (2.4x faster GPU)
    b200_workload = sim.WorkloadConfig(
        n_requests=180,
        base_arrival_rps=4.8,
        burst_arrival_rps=15.0,
        burst_prob=0.25,
        prompt_mean_tokens=640,
        prompt_max_tokens=2048,
        output_mean_tokens=64,
        output_max_tokens=192,
        prefill_chunk_tokens=512,
        max_batch_size=32,
        slo_ttft_ms=220.0,
        slo_tpot_ms=40.0,
        seed=42,
    )
    b200_controllers = [
        sim.ControllerConfig(policy="max_clock", label="max_clock_1965MHz"),
        sim.ControllerConfig(policy="static_power_cap", label="static_pl_650W", power_cap_w=650.0),
        sim.ControllerConfig(policy="static_power_cap", label="static_pl_500W", power_cap_w=500.0),
        sim.ControllerConfig(policy="phase_aware_dvfs", label="phase_aware_dvfs", decode_freq_margin=1.05, switch_latency_ms=0.75),
        sim.ControllerConfig(policy="slo_aware_dvfs", label="slo_aware_dvfs", decode_freq_margin=1.05, switch_latency_ms=0.75),
    ]
    b200_runs = [sim.run_simulation(gpm.B200_SXM, gpm.LLAMA3_70B_FP8, b200_workload, c) for c in b200_controllers]
    results["b200_queueing_sweep"] = {
        "runs": [
            {
                "label": r.label,
                "policy": r.policy,
                "j_per_out_tok": round(r.joules_per_output_token, 4),
                "avg_power_w": round(r.avg_power_w, 1),
                "p99_ttft_ms": round(r.p99_ttft_ms, 1),
                "p99_tpot_ms": round(r.p99_tpot_ms, 2),
                "joint_slo_pct": round(r.joint_slo_attainment_pct, 2),
                "avg_prefill_mhz": round(r.avg_prefill_freq_mhz, 1),
                "avg_decode_mhz": round(r.avg_decode_freq_mhz, 1),
            }
            for r in b200_runs
        ],
        "pareto_frontier_ttft": [s.label for s in sim.compute_pareto_frontier(b200_runs, "p99_ttft_ms")],
    }

    # ------------------------------------------------------------------
    # 4. Speculative Decoding "Only Accepted Tokens Count" Energy Sweep
    # ------------------------------------------------------------------
    # Target: Llama-3-70B-FP8, Draft: Llama-3-8B-FP8 (and Llama-3-1B-FP8) on H100 SXM5
    batch_grid = [1, 4, 8, 16, 32, 64]
    k_grid = [1, 2, 4, 6, 8]

    spec_8b_none = sd.sweep_specdec_thresholds(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, gpm.LLAMA3_8B_FP8, batch_grid, k_grid, dvfs_mode="none")
    spec_8b_sd_dvfs = sd.sweep_specdec_thresholds(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, gpm.LLAMA3_8B_FP8, batch_grid, k_grid, dvfs_mode="sd_only_dvfs")
    spec_8b_both_dvfs = sd.sweep_specdec_thresholds(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, gpm.LLAMA3_8B_FP8, batch_grid, k_grid, dvfs_mode="both_dvfs")
    spec_1b_none = sd.sweep_specdec_thresholds(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, gpm.LLAMA3_1B_FP8, batch_grid, k_grid, dvfs_mode="none")
    spec_1b_both_dvfs = sd.sweep_specdec_thresholds(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, gpm.LLAMA3_1B_FP8, batch_grid, k_grid, dvfs_mode="both_dvfs")

    # Alpha sweep at B=32, K=5 (showing the Speedup-Without-Energy-Savings dead zone)
    dead_zone_sweep = []
    for alpha in [0.30, 0.45, 0.55, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        ev = sd.evaluate_specdec_point(gpm.H100_SXM, gpm.LLAMA3_70B_FP8, gpm.LLAMA3_8B_FP8, batch_size=32, k=5, alpha=alpha, dvfs_mode="none")
        dead_zone_sweep.append(
            {
                "alpha": alpha,
                "expected_tau": round(ev.expected_tau, 3),
                "speedup": round(ev.speedup, 3),
                "energy_savings_pct": round(ev.energy_savings_pct, 2),
                "in_dead_zone": ev.in_speedup_without_energy_zone,
                "alpha_star_latency": None if ev.alpha_star_latency is None else round(ev.alpha_star_latency, 4),
                "alpha_star_energy": None if ev.alpha_star_energy is None else round(ev.alpha_star_energy, 4),
            }
        )

    # Draft/target power ratio sensitivity at B=8, K=4
    power_ratio_sensitivity = []
    for scale in [0.5, 1.0, 1.5, 2.0]:
        ev = sd.evaluate_specdec_point(
            gpm.H100_SXM, gpm.LLAMA3_70B_FP8, gpm.LLAMA3_8B_FP8, batch_size=8, k=4, alpha=0.75, dvfs_mode="none", draft_power_scale=scale
        )
        power_ratio_sensitivity.append(
            {
                "draft_power_scale": scale,
                "r_e": round(ev.energy_inflation_ratio, 4),
                "alpha_star_energy": None if ev.alpha_star_energy is None else round(ev.alpha_star_energy, 4),
                "energy_savings_pct_at_0p75": round(ev.energy_savings_pct, 2),
            }
        )

    # High-B BF16 check on B200 (192 GB HBM3e fits 70B-BF16 on 1 GPU; lower ridge point I*_BF16=253)
    spec_b200_bf16_none = sd.sweep_specdec_thresholds(gpm.B200_SXM, gpm.LLAMA3_70B_BF16, gpm.LLAMA3_8B_FP8, [1, 8, 32, 64], [2, 4, 8], dvfs_mode="none")
    spec_b200_bf16_both = sd.sweep_specdec_thresholds(gpm.B200_SXM, gpm.LLAMA3_70B_BF16, gpm.LLAMA3_8B_FP8, [1, 8, 32, 64], [2, 4, 8], dvfs_mode="both_dvfs")

    results["specdec_energy"] = {
        "target_70b_draft_8b_max_clock": spec_8b_none,
        "target_70b_draft_8b_sd_only_dvfs": spec_8b_sd_dvfs,
        "target_70b_draft_8b_both_dvfs": spec_8b_both_dvfs,
        "target_70b_draft_1b_max_clock": spec_1b_none,
        "target_70b_draft_1b_both_dvfs": spec_1b_both_dvfs,
        "dead_zone_b32_k5_draft8b": dead_zone_sweep,
        "draft_power_ratio_sensitivity_b8_k4": power_ratio_sensitivity,
        "b200_70b_bf16_max_clock": spec_b200_bf16_none,
        "b200_70b_bf16_both_dvfs": spec_b200_bf16_both,
    }

    return results


def main() -> None:
    res = run_all_experiments()
    out_dir = PKG_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print("=== 1. GPU CALIBRATION ===")
    for name, d in res["gpu_calibration"].items():
        print(
            f"{name}: TDP={d['calibrated_tdp_w']}W | I*_FP8={d['ridge_point_fp8_flop_per_byte']} | "
            f"Dec(B=8) max={d['decode_b8_max_clock_w']}W ({d['decode_b8_max_clock_ms']}ms) -> "
            f"opt@{d['decode_b8_opt_freq_mhz']}MHz={d['decode_b8_opt_w']}W ({d['decode_b8_opt_ms']}ms), "
            f"energy={d['decode_b8_energy_savings_pct']:+.2f}%, lat={d['decode_b8_latency_overhead_pct']:+.2f}%"
        )

    print("\n=== 2. ROOFLINE UNDERCLOCK CLIFF (H100, 70B-FP8, Decode B=64) ===")
    for row in res["roofline_underclock_cliff_b64_h100"]:
        print(
            f"  f={row['f_mhz']:4d}MHz (ridge={row['ridge_freq_mhz']}MHz, {row['regime']:13s}) | "
            f"t={row['t_step_ms']:6.2f}ms ({row['slowdown_vs_max']:.2f}x) | "
            f"P={row['p_total_w']:5.1f}W | J/tok={row['j_per_tok']:.5f} ({row['energy_vs_max']:.3f}x)"
        )

    print("\n=== 3. H100 QUEUEING SIMULATOR PARETO SWEEP ===")
    for r in res["h100_queueing_sweep"]["runs"]:
        print(
            f"  {r['label']:24s} | J/out={r['j_per_out_tok']:.4f} | P={r['avg_power_w']:5.1f}W | "
            f"p99TTFT={r['p99_ttft_ms']:6.1f}ms | p99TPOT={r['p99_tpot_ms']:5.2f}ms | "
            f"SLO={r['joint_slo_pct']:5.1f}% | f_pre={r['avg_prefill_mhz']:6.1f} f_dec={r['avg_decode_mhz']:6.1f} | sw={r['n_switches']}"
        )
    print("  Pareto (TTFT):", res["h100_queueing_sweep"]["pareto_frontier_ttft"])
    print("  Pareto (TPOT):", res["h100_queueing_sweep"]["pareto_frontier_tpot"])

    print("\n=== 4. B200 QUEUEING SIMULATOR PARETO SWEEP ===")
    for r in res["b200_queueing_sweep"]["runs"]:
        print(
            f"  {r['label']:24s} | J/out={r['j_per_out_tok']:.4f} | P={r['avg_power_w']:5.1f}W | "
            f"p99TTFT={r['p99_ttft_ms']:6.1f}ms | p99TPOT={r['p99_tpot_ms']:5.2f}ms | "
            f"SLO={r['joint_slo_pct']:5.1f}%"
        )

    print("\n=== 5. SPECDEC ENERGY INVERSION (70B-FP8 target / 8B-FP8 draft, H100) ===")
    print("  (B, K) | MaxClock a*_lat / a*_E | SD-only DVFS a*_E | Both DVFS a*_E")
    for r_none, r_sd, r_both in zip(
        res["specdec_energy"]["target_70b_draft_8b_max_clock"],
        res["specdec_energy"]["target_70b_draft_8b_sd_only_dvfs"],
        res["specdec_energy"]["target_70b_draft_8b_both_dvfs"],
    ):
        if r_none["k"] in (2, 4, 8):
            a_t = "INF" if r_none["alpha_star_latency"] is None else f"{r_none['alpha_star_latency']:.3f}"
            a_e = "INF" if r_none["alpha_star_energy"] is None else f"{r_none['alpha_star_energy']:.3f}"
            a_sd = "INF" if r_sd["alpha_star_energy"] is None else f"{r_sd['alpha_star_energy']:.3f}"
            a_bo = "INF" if r_both["alpha_star_energy"] is None else f"{r_both['alpha_star_energy']:.3f}"
            print(f"  B={r_none['batch_size']:2d}, K={r_none['k']} | {a_t:>6s} / {a_e:>6s} (R_E={r_none['r_e']:.2f}) | {a_sd:>6s} | {a_bo:>6s}")

    print("\n=== 6. SPEEDUP-WITHOUT-ENERGY-SAVINGS DEAD ZONE (B=32, K=5, 8B draft) ===")
    for row in res["specdec_energy"]["dead_zone_b32_k5_draft8b"]:
        flag = " <-- DEAD ZONE" if row["in_dead_zone"] else ""
        print(
            f"  alpha={row['alpha']:.2f} | E[tau]={row['expected_tau']:.2f} | "
            f"speedup={row['speedup']:.3f}x | E_sav={row['energy_savings_pct']:+6.2f}%{flag}"
        )

    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
