"""Master benchmark and experiment runner for Problem 9 (MPK & Piecewise CUDA Graphs).

Executes Pathways A, B, C, and D across H100 SXM5 and B200 SXM, Llama-3-8B (TP=1)
and Llama-3-70B (TP=8), decode and prefill regimes, and saves structured outputs to
`results.json`.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from bucket_dp import run_bucketization_benchmark
from hardware_models import B200_SXM, H100_SXM5, LLAMA3_8B_TP1, LLAMA3_70B_TP8
from hybrid_partition import evaluate_hybrid_strategies
from sim_gpu import simulate_layer
from spill_analysis import run_maxrregcount_tradeoff, run_phase_transition_sweep


def run_pathway_a() -> List[Dict[str, Any]]:
    """Pathway A: SM-Level DES comparing Eager, Monolithic CG, Piecewise CG, and MPK."""
    configs = [
        ("Llama-3-70B TP=8 | Decode B=1, KV=2048 | H100", H100_SXM5, LLAMA3_70B_TP8, 1, 2048, False, 5.0, 1),
        ("Llama-3-70B TP=8 | Decode B=1, KV=2048 | H100 (S=8us)", H100_SXM5, LLAMA3_70B_TP8, 1, 2048, False, 8.0, 1),
        ("Llama-3-70B TP=8 | Decode B=8, KV=2048 | H100", H100_SXM5, LLAMA3_70B_TP8, 8, 2048, False, 5.0, 8),
        ("Llama-3-70B TP=8 | Decode B=1, KV=2048 | B200", B200_SXM, LLAMA3_70B_TP8, 1, 2048, False, 5.0, 1),
        ("Llama-3-8B TP=1  | Decode B=1, KV=2048 | H100", H100_SXM5, LLAMA3_8B_TP1, 1, 2048, False, 5.0, 1),
        ("Llama-3-8B TP=1  | Prefill T=512 (pad 640) | H100", H100_SXM5, LLAMA3_8B_TP1, 512, 512, True, 5.0, 640),
        ("Llama-3-70B TP=8 | Prefill T=1024 (pad 1280) | H100", H100_SXM5, LLAMA3_70B_TP8, 1024, 1024, True, 5.0, 1280),
    ]

    rows: List[Dict[str, Any]] = []
    for label, gpu, model, t, kv, is_pf, s_us, t_pad in configs:
        res_eager = simulate_layer("eager", gpu, model, t, kv, is_pf, s_us)
        res_mono = simulate_layer("monolithic_cg", gpu, model, t, kv, is_pf, s_us, padded_tokens=t_pad)
        res_pw = simulate_layer("piecewise_cg", gpu, model, t, kv, is_pf, s_us, padded_tokens=t_pad)
        # Idealized / well-tuned MPK (160 regs, 164 KB SMEM — no spill)
        res_mpk_opt = simulate_layer("mpk", gpu, model, t, kv, is_pf, s_us, mpk_regs_demand=160, mpk_smem_kb=164.0)
        # High-pressure monolithic MPK (240 regs, 212 KB SMEM — occupancy collapse / near-spill)
        res_mpk_hi = simulate_layer("mpk", gpu, model, t, kv, is_pf, s_us, mpk_regs_demand=240, mpk_smem_kb=212.0)

        rows.append(
            {
                "scenario": label,
                "gpu": gpu.name,
                "model": model.name,
                "num_tokens": t,
                "padded_tokens": t_pad,
                "is_prefill": is_pf,
                "launch_overhead_us": s_us,
                "eager_us": round(res_eager.total_time_us, 2),
                "monolithic_cg_us": round(res_mono.total_time_us, 2),
                "piecewise_cg_us": round(res_pw.total_time_us, 2),
                "mpk_tuned_us": round(res_mpk_opt.total_time_us, 2),
                "mpk_high_reg_us": round(res_mpk_hi.total_time_us, 2),
                "mpk_tuned_speedup_vs_eager": round(res_eager.total_time_us / res_mpk_opt.total_time_us, 3),
                "mpk_tuned_speedup_vs_piecewise": round(res_pw.total_time_us / res_mpk_opt.total_time_us, 3),
                "mpk_high_reg_speedup_vs_piecewise": round(res_pw.total_time_us / res_mpk_hi.total_time_us, 3),
                "mpk_hbm_saved_kb": round(res_mpk_opt.hbm_bytes_saved_sram / 1024.0, 2),
                "eager_launch_pct": round(100.0 * res_eager.launch_overhead_us / res_eager.total_time_us, 1),
            }
        )
    return rows


def run_pathway_b() -> Dict[str, Any]:
    """Pathway B: Register-spill & SMEM-contention phase transitions."""
    return {
        "h100_decode_b1_70b": run_phase_transition_sweep(
            gpu=H100_SXM5, model=LLAMA3_70B_TP8, num_tokens=1, kv_len=2048, is_prefill=False, launch_overhead_us=5.0
        ),
        "b200_decode_b1_70b": run_phase_transition_sweep(
            gpu=B200_SXM, model=LLAMA3_70B_TP8, num_tokens=1, kv_len=2048, is_prefill=False, launch_overhead_us=5.0
        ),
        "h100_decode_b8_70b": run_phase_transition_sweep(
            gpu=H100_SXM5, model=LLAMA3_70B_TP8, num_tokens=8, kv_len=2048, is_prefill=False, launch_overhead_us=5.0
        ),
        "h100_prefill_t512_8b": run_phase_transition_sweep(
            gpu=H100_SXM5, model=LLAMA3_8B_TP1, num_tokens=512, kv_len=512, is_prefill=True, launch_overhead_us=5.0
        ),
        "maxrregcount_tradeoff_h100_224r_196kb": run_maxrregcount_tradeoff(H100_SXM5, regs_demand=224, smem_kb=196.0),
    }


def run_pathway_c() -> Dict[str, Any]:
    """Pathway C: Optimal DP Piecewise CUDA Graph bucketization across distributions."""
    return {
        "mixed_serving": run_bucketization_benchmark("mixed_serving", max_tokens=8192, k_values=[8, 14, 16, 24, 32, 48]),
        "decode_heavy": run_bucketization_benchmark("decode_heavy", max_tokens=8192, k_values=[8, 14, 16, 24, 32]),
        "prefill_bursty": run_bucketization_benchmark("prefill_bursty", max_tokens=8192, k_values=[8, 14, 16, 24, 32]),
    }


def run_pathway_d() -> Dict[str, Any]:
    """Pathway D: Hybrid sub-megakernel partitioning vs monolithic MPK & Piecewise CG."""
    return {
        "h100_decode_b1_70b": evaluate_hybrid_strategies(
            gpu=H100_SXM5, model=LLAMA3_70B_TP8, num_tokens=1, kv_len=2048, is_prefill=False, launch_overhead_us=5.0
        ),
        "h100_decode_b8_70b": evaluate_hybrid_strategies(
            gpu=H100_SXM5, model=LLAMA3_70B_TP8, num_tokens=8, kv_len=2048, is_prefill=False, launch_overhead_us=5.0
        ),
        "h100_decode_b1_8b": evaluate_hybrid_strategies(
            gpu=H100_SXM5, model=LLAMA3_8B_TP1, num_tokens=1, kv_len=2048, is_prefill=False, launch_overhead_us=5.0
        ),
        "b200_decode_b1_70b": evaluate_hybrid_strategies(
            gpu=B200_SXM, model=LLAMA3_70B_TP8, num_tokens=1, kv_len=2048, is_prefill=False, launch_overhead_us=5.0
        ),
        "h100_prefill_t512_8b": evaluate_hybrid_strategies(
            gpu=H100_SXM5, model=LLAMA3_8B_TP1, num_tokens=512, kv_len=512, is_prefill=True, launch_overhead_us=5.0
        ),
    }


def main() -> None:
    results = {
        "pathway_a": run_pathway_a(),
        "pathway_b": run_pathway_b(),
        "pathway_c": run_pathway_c(),
        "pathway_d": run_pathway_d(),
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=== PATHWAY A: SM-Level DES Summary ===")
    for r in results["pathway_a"]:
        print(
            f"{r['scenario']:52s} | Eager={r['eager_us']:7.1f}us | PW-CG={r['piecewise_cg_us']:7.1f}us | "
            f"MPK(160r)={r['mpk_tuned_us']:7.1f}us ({r['mpk_tuned_speedup_vs_eager']:.2f}x vs Eager) | "
            f"MPK(240r)={r['mpk_high_reg_us']:7.1f}us ({r['mpk_high_reg_speedup_vs_piecewise']:.2f}x vs PW-CG)"
        )

    print("\n=== PATHWAY B: Register-Spill Crossover (MPK loses to Piecewise CG) ===")
    for k in ["h100_decode_b1_70b", "b200_decode_b1_70b", "h100_decode_b8_70b", "h100_prefill_t512_8b"]:
        pb = results["pathway_b"][k]
        print(f"  {k:24s} (PW-CG={pb['piecewise_cg_time_us']:.1f}us): crossover regs by SMEM KB = {pb['crossover_reg_by_smem_kb']}")

    print("\n=== PATHWAY C: DP-Optimal vs Baselines (mixed_serving, max_tokens=8192) ===")
    for row in results["pathway_c"]["mixed_serving"]["results"]:
        if row["K"] in (14, 16, 24, 32):
            print(
                f"  K={row['K']:2d} | {row['strategy']:16s} | Waste={row['padding_waste_pct']:6.2f}% | "
                f"MeanRel={row['mean_relative_waste_pct']:6.2f}% | P95Rel={row['p95_relative_waste_pct']:6.2f}% | "
                f"VRAM={row['vram_overhead_gb']:.3f} GB"
            )

    print("\n=== PATHWAY D: Hybrid Sub-Megakernel Partitioning ===")
    for k, pd in results["pathway_d"].items():
        b = pd["baselines"]
        h3 = pd["named_hybrids"][0]
        opt = pd["best_dynamic_attn_safe_partition"]
        print(
            f"  {k:22s} | Eager={b['eager_us']:6.1f}us | PW-CG={b['piecewise_cg_us']:6.1f}us | "
            f"MPK-Ideal={b['mpk_ideal_us']:6.1f}us | MPK-Real({b['mpk_realistic_regs']}r)={b['mpk_realistic_us']:6.1f}us | "
            f"Hybrid-3={h3['time_us']:6.1f}us (captures {h3['ideal_mpk_gain_captured_pct']:.1f}% of ideal gain, "
            f"{h3['speedup_vs_realistic_mpk']:.2f}x vs MPK-Real) | BestSafe={opt['time_us']:6.1f}us"
        )
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
