"""Run all RandNLA sketching & SVD AI-compression benchmarks and print structured tables."""

from __future__ import annotations

import time
from typing import Any, Dict

from workloads import (
    run_attention_leverage_workload,
    run_galore_gradient_workload,
    run_kv_cache_spectral_decay,
    run_kv_needle_outlier_stress,
    run_speedup_and_crossover_benchmark,
)


def run_all() -> Dict[str, Any]:
    t0 = time.perf_counter()
    kv_decay = run_kv_cache_spectral_decay()
    kv_needle = run_kv_needle_outlier_stress()
    galore = run_galore_gradient_workload()
    attn = run_attention_leverage_workload()
    speedup = run_speedup_and_crossover_benchmark()
    total_s = time.perf_counter() - t0
    return {
        "total_runtime_s": total_s,
        "kv_decay": kv_decay,
        "kv_needle": kv_needle,
        "galore": galore,
        "attention": attn,
        "speedup": speedup,
    }


def print_report(res: Dict[str, Any]) -> None:
    print(f"=== RandNLA Sketching & SVD Benchmark Suite (total {res['total_runtime_s']:.2f}s) ===\n")

    print("--- 1A. KV-Cache Low-Rank Sketching: Spectral Decay (512x256, k=16) ---")
    for alpha_str, entry in res["kv_decay"]["by_alpha"].items():
        print(f"  alpha={alpha_str} | Exact EY opt_rel_frob={entry['opt_rel_frob']:.4f}, opt_spec={entry['opt_spec']:.4f}")
        print("    q  p | FrobExcess (HMT q0 Bnd) | SpecExcess (HMT Cor10.10 Bnd)")
        for row in entry["hmt_grid"]:
            fb = f"{row['theo_frob_factor_q0']:.2f}x" if row["theo_frob_factor_q0"] < 1e9 else "inf"
            sb = f"{row['theo_spec_factor']:.2f}x" if row["theo_spec_factor"] < 1e9 else "inf"
            print(
                f"    {row['q']} {row['p']:2d} |   {row['frob_excess']:.4f}x  ({fb:>6s})     |"
                f"   {row['spec_excess']:.4f}x  ({sb:>6s})"
            )
        print("    Sketch Comparison (p=16):")
        for row in entry["sketch_comparison"]:
            print(
                f"      {row['sketch']:12s} q={row['q']} | FrobExcess={row['frob_excess']:.4f}x"
                f" | SpecExcess={row['spec_excess']:.4f}x"
            )
        print()

    print("--- 1B. KV-Cache Needle/Outlier Stress Test (512x128, k=16, 8 needles, s=24) ---")
    kn = res["kv_needle"]
    print(
        f"  Exact SVD needle_err={kn['exact_needle_rel_err']:.4f} | "
        f"Birthday collision prob={kn['theo_birthday_collision_prob']*100:.1f}%"
    )
    for m, st in kn["methods"].items():
        print(
            f"  {m:22s} | mean_needle_err={st['mean_needle_rel_err']:.4f} "
            f"| max={st['max_needle_rel_err']:.4f} | fail(>10%)={st['failure_rate_gt_10pct']*100:5.1f}% "
            f"| total_err={st['mean_total_rel_err']:.4f}"
        )
    print()

    print("--- 2. Gradient / GaLore Subspace Projection (512x256, k=16, 60 steps, upd=10) ---")
    for strat, st in res["galore"]["strategies"].items():
        print(
            f"  {strat:16s} | mean_align={st['mean_alignment']:.4f} "
            f"| final_align={st['final_alignment']:.4f} "
            f"| sig_cap={st['mean_sig_capture']:.4f} "
            f"| proj_err={st['mean_rel_proj_err']:.4f} "
            f"| {st['total_time_ms']:6.1f}ms ({st['speedup_vs_exact']:.2f}x)"
        )
    print()

    print("--- 3. Attention-Score Matrix Sketching & Leverage-Score Sampling (512x512 @ 512x64) ---")
    for reg_name, reg in res["attention"]["regimes"].items():
        print(
            f"  Regime: {reg_name} | coherence mu={reg['coherence_mu']:.2f} "
            f"| top4_lev_mass={reg['top4_lev_mass']*100:.1f}% | approx_lev_TVD={reg['approx_lev_tvd']:.4f} "
            f"| EY_r16_sub_err={reg['ey_rank16_subspace_err']:.4f}"
        )
        for s_str, methods in reg["by_s"].items():
            sub_line = f"    s={int(s_str):2d} [Subspace ||P-QQ^TP||]: " + " | ".join(
                f"{m}={st['subspace_mean_err']:.3f} (max {st['subspace_max_err']:.3f})"
                for m, st in methods.items()
            )
            mm_line = f"    s={int(s_str):2d} [MatMul   ||PV-Ohat||]: " + " | ".join(
                f"{m}={st['matmul_mean_err']:.3f} (max {st['matmul_max_err']:.3f})"
                for m, st in methods.items()
            )
            print(sub_line)
            print(mm_line)
    print()

    print("--- 4. Wall-Clock Speedup & BLAS GEMM vs SRHT / CountSketch Crossover (k=16, p=8) ---")
    print("  Dense matrices (median ms):")
    print("    Shape     | ExactSVD | HMT-G q0 (spd) | HMT-G q1 (spd) | Sk-Gauss | Sk-SRHT (SRHT/G) | Sk-CS")
    for row in res["speedup"]["dense"]:
        print(
            f"    {row['shape']:9s} | {row['exact_svd_ms']:7.2f}  | "
            f"{row['hmt_gauss_q0_ms']:6.2f} ({row['speedup_hmt_gauss_q0']:5.1f}x) | "
            f"{row['hmt_gauss_q1_ms']:6.2f} ({row['speedup_hmt_gauss_q1']:5.1f}x) | "
            f"{row['sketch_only_gauss_ms']:7.2f}  | "
            f"{row['sketch_only_srht_ms']:6.2f} ({row['srht_over_gauss_ratio']:5.1f}x)  | "
            f"{row['sketch_only_cs_ms']:5.2f}"
        )
    sp = res["speedup"]["sparse_2048_0p5pct"]
    print(
        f"  Sparse 2048x2048 (nnz={sp['nnz']}, 0.5%): "
        f"CountSketch={sp['countsketch_ms']:.2f}ms | Gaussian={sp['gaussian_ms']:.2f}ms "
        f"({sp['cs_speedup_vs_gauss']:.1f}x) | SRHT={sp['srht_ms']:.2f}ms ({sp['cs_speedup_vs_srht']:.1f}x)"
    )


if __name__ == "__main__":
    results = run_all()
    print_report(results)
