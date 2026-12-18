"""
Full-Stack Benchmark Runner for `e2e-inference-stack-sim` (Wave 13, Loop 9/10).
Runs:
  1. Incremental Stacking (S0..S5) & Destructive Collisions (X1..X5) across:
     - 8x H100-SXM5 & 8x B200-SXM
     - Llama-3.1-70B & DeepSeek-V3-671B-MoE
     - 3 Production Workloads (short_chat, long_rag, diurnal_shift)
  2. Bottleneck-Migration Amdahl Sub-Additive Composition Audit
  3. Exact SpecDec-vs-DVFS Energy Crossover Shift Audit
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Dict, List

from controller import analyze_stack_composition, compute_exact_specdec_dvfs_alpha_star
from hardware_models import B200_SXM_8X, DEEPSEEK_671B_MOE, H100_SXM5_8X, LLAMA_70B
from simulator import SimulationResult, build_standard_stack_configs, simulate_rack_serving


def run_all_benchmarks(seed: int = 42) -> Dict[str, object]:
    racks = [H100_SXM5_8X, B200_SXM_8X]
    models = [LLAMA_70B, DEEPSEEK_671B_MOE]
    workloads = ["short_chat", "long_rag", "diurnal_shift"]

    sim_results: List[Dict[str, object]] = []
    for hw in racks:
        for model in models:
            configs = build_standard_stack_configs(model, hw)
            for wl in workloads:
                for cfg in configs:
                    res = simulate_rack_serving(hw, model, wl, cfg, seed=seed)
                    sim_results.append(asdict(res))

    # Amdahl sub-additive composition audits (64K RAG context, B=8)
    amdahl_audits = [
        analyze_stack_composition(H100_SXM5_8X, LLAMA_70B, tp_gpus=2, batch_size=8, avg_seq_len=65536),
        analyze_stack_composition(B200_SXM_8X, LLAMA_70B, tp_gpus=1, batch_size=8, avg_seq_len=65536),
        analyze_stack_composition(B200_SXM_8X, DEEPSEEK_671B_MOE, tp_gpus=8, batch_size=8, avg_seq_len=65536),
    ]

    # Exact SpecDec + DVFS energy-inversion threshold shift audit
    specdec_dvfs_shifts = []
    for hw, tp in ((H100_SXM5_8X, 2), (B200_SXM_8X, 1)):
        for b, n_tree in ((16, 16), (32, 32), (64, 16)):
            a_max = compute_exact_specdec_dvfs_alpha_star(
                hw, LLAMA_70B, tp, b, 4096, "fp8", "kivi3b_quest", n_tree,
                fused_sampling=True, compare_against_dvfs_ar=False,
            )
            a_dvfs = compute_exact_specdec_dvfs_alpha_star(
                hw, LLAMA_70B, tp, b, 4096, "fp8", "kivi3b_quest", n_tree,
                fused_sampling=True, compare_against_dvfs_ar=True,
            )
            specdec_dvfs_shifts.append({
                "hardware": hw.name,
                "batch_size": b,
                "tree_nodes": n_tree,
                "alpha_star_max_clock": round(a_max, 4),
                "alpha_star_vs_dvfs_ar": round(a_dvfs, 4),
                "delta_alpha_star": round(a_dvfs - a_max, 4),
            })

    return {
        "simulations": sim_results,
        "amdahl_audits": amdahl_audits,
        "specdec_dvfs_shifts": specdec_dvfs_shifts,
    }


def _print_table(rows: List[Dict[str, object]], title: str) -> None:
    print(f"\n=== {title} ===")
    hdr = f"{'Config':<28} {'TTFT p99':>9} {'TPOT p99':>9} {'SLO%':>6} {'Goodput':>9} {'J/tok':>8} {'$/1M':>7} {'GP/W':>7} {'NVMeGB':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['config_name']:<28} "
            f"{r['ttft_p99_ms']:>8.1f}m "
            f"{r['tpot_p99_ms']:>8.2f}m "
            f"{r['joint_slo_pct']:>6.1f} "
            f"{r['goodput_tok_s']:>9.1f} "
            f"{r['energy_j_per_out_tok']:>8.4f} "
            f"{r['cost_usd_per_1m_out_tok']:>7.3f} "
            f"{r['goodput_per_watt']:>7.3f} "
            f"{r['nvme_writes_gb']:>7.1f}"
        )


if __name__ == "__main__":
    out = run_all_benchmarks(seed=42)
    sims = out["simulations"]
    for hw_name in ("8x_H100_SXM5", "8x_B200_SXM"):
        for model_name in ("Llama-3.1-70B", "DeepSeek-V3-671B-MoE"):
            for wl in ("short_chat", "long_rag", "diurnal_shift"):
                sub = [r for r in sims if r["hardware"] == hw_name and r["model"] == model_name and r["workload"] == wl]
                _print_table(sub, f"{hw_name} | {model_name} | {wl}")

    print("\n=== Amdahl Sub-Additive Composition & Bottleneck Migration (64K, B=8) ===")
    for aud in out["amdahl_audits"]:
        print(
            f"{aud['hardware']} | {aud['model']}: "
            f"Naive Mult={aud['naive_multiplicative_speedup']}x vs True={aud['true_composed_speedup']}x "
            f"(ratio={aud['amdahl_subadditive_ratio']}), "
            f"Migration={' -> '.join(aud['bottleneck_migration_path'])}"
        )

    print("\n=== SpecDec + DVFS Energy Crossover Shift ===")
    print(json.dumps(out["specdec_dvfs_shifts"], indent=2))
