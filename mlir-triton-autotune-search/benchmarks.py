"""
Deterministic 12-workload benchmark suite for `mlir-triton-autotune-search/`.

Evaluates H100-SXM5 (SM90) and B200-SXM (SM100) across:
  - Square, Prefill Rectangular, and Skinny Decode GEMM
  - FlashAttention-3 (FA3) Causal Prefill & Decode-Adjacent
  - Ragged MoE Grouped GEMM (Zipfian skewed per-expert token counts)

Compares:
  - True Exhaustive Oracle (all 70,000 configs)
  - Novel: `HardwareCliff-ParetoPruner` + `FeasibleRoofline-BO` (14 evals < 15)
  - Dead End D1: Unconstrained Random & Black-Box BO (15 evals)
  - Dead End D2: Pure Analytical FLOPs-Only Ranking
  - Dead End D3: Static Single-Tile Default `(128, 128, 64, 8, 3, 1, 1)`
  - Dead End D4: Exhaustive Grid Search Dynamic-Shape Cost Blowup
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from algorithms import (
    hardware_cliff_pareto_pruner,
    run_exhaustive_oracle,
    run_feasible_roofline_bo,
    run_flops_only_analytical,
    run_static_default,
    run_unconstrained_blackbox_bo,
    run_unconstrained_random_search,
)
from hw_sim import (
    B200_SXM,
    H100_SXM5,
    WorkloadSpec,
    build_schedule_space,
    evaluate_ground_truth_space,
)


def build_workloads() -> List[WorkloadSpec]:
    return [
        # --- Hopper H100-SXM5 (6 workloads) ---
        WorkloadSpec(
            name="H100_GEMM_Square_8192_FP16",
            kernel_type="gemm",
            gpu=H100_SXM5,
            dtype="fp16",
            M=8192,
            N=8192,
            K=8192,
            residual_seed=101,
        ),
        WorkloadSpec(
            name="H100_GEMM_Prefill_2048x12288_FP16",
            kernel_type="gemm",
            gpu=H100_SXM5,
            dtype="fp16",
            M=2048,
            N=12288,
            K=4096,
            residual_seed=102,
        ),
        WorkloadSpec(
            name="H100_GEMM_SkinnyDecode_32x8192_FP16",
            kernel_type="gemm",
            gpu=H100_SXM5,
            dtype="fp16",
            M=32,
            N=8192,
            K=8192,
            residual_seed=103,
        ),
        WorkloadSpec(
            name="H100_FA3_CausalPrefill_8K_FP8",
            kernel_type="fa3",
            gpu=H100_SXM5,
            dtype="fp8",
            B=4,
            H=32,
            seq_q=8192,
            seq_kv=8192,
            head_dim=128,
            causal=True,
            residual_seed=104,
        ),
        WorkloadSpec(
            name="H100_FA3_DecodeAdj_Q64_KV8K_FP16",
            kernel_type="fa3",
            gpu=H100_SXM5,
            dtype="fp16",
            B=16,
            H=32,
            seq_q=64,
            seq_kv=8192,
            head_dim=128,
            causal=False,
            residual_seed=105,
        ),
        WorkloadSpec(
            name="H100_MoE_Ragged8E_Zipf_FP16",
            kernel_type="moe",
            gpu=H100_SXM5,
            dtype="fp16",
            N=4096,
            K=4096,
            expert_tokens=(18, 25, 31, 47, 89, 142, 310, 618),
            residual_seed=106,
        ),
        # --- Blackwell B200-SXM (6 workloads) ---
        WorkloadSpec(
            name="B200_GEMM_Square_8192_FP16",
            kernel_type="gemm",
            gpu=B200_SXM,
            dtype="fp16",
            M=8192,
            N=8192,
            K=8192,
            residual_seed=201,
        ),
        WorkloadSpec(
            name="B200_GEMM_Prefill_4096x16384_FP8",
            kernel_type="gemm",
            gpu=B200_SXM,
            dtype="fp8",
            M=4096,
            N=16384,
            K=8192,
            residual_seed=202,
        ),
        WorkloadSpec(
            name="B200_GEMM_SkinnyDecode_16x8192_FP16",
            kernel_type="gemm",
            gpu=B200_SXM,
            dtype="fp16",
            M=16,
            N=8192,
            K=8192,
            residual_seed=203,
        ),
        WorkloadSpec(
            name="B200_FA3_CausalPrefill_8K_FP8",
            kernel_type="fa3",
            gpu=B200_SXM,
            dtype="fp8",
            B=4,
            H=32,
            seq_q=8192,
            seq_kv=8192,
            head_dim=128,
            causal=True,
            residual_seed=204,
        ),
        WorkloadSpec(
            name="B200_FA3_DecodeAdj_Q64_KV16K_FP16",
            kernel_type="fa3",
            gpu=B200_SXM,
            dtype="fp16",
            B=16,
            H=32,
            seq_q=64,
            seq_kv=16384,
            head_dim=128,
            causal=False,
            residual_seed=205,
        ),
        WorkloadSpec(
            name="B200_MoE_Ragged16E_Zipf_FP8",
            kernel_type="moe",
            gpu=B200_SXM,
            dtype="fp8",
            N=4096,
            K=4096,
            expert_tokens=(12, 14, 19, 22, 28, 35, 44, 58, 72, 95, 130, 185, 240, 360, 510, 820),
            residual_seed=206,
        ),
    ]


def run_all_benchmarks(budget: int = 14) -> Dict[str, Any]:
    space = build_schedule_space()
    workloads = build_workloads()

    rows: List[Dict[str, Any]] = []
    for idx, wl in enumerate(workloads):
        gt = evaluate_ground_truth_space(space, wl)
        oracle = run_exhaustive_oracle(space, gt)
        prune = hardware_cliff_pareto_pruner(space, wl)
        frbo = run_feasible_roofline_bo(space, wl, gt, budget=budget)
        rand15 = run_unconstrained_random_search(space, gt, budget=15, seed=1000 + idx)
        bb_bo15 = run_unconstrained_blackbox_bo(space, gt, budget=15, seed=2000 + idx)
        flops_only = run_flops_only_analytical(space, gt)
        static_def = run_static_default(space, gt)

        oracle_idx = int(np.argmax(gt["true_tflops"]))
        oracle_in_frontier = bool(np.any(prune.frontier_indices == oracle_idx))
        frontier_best_ratio = float(np.max(gt["true_tflops"][prune.frontier_indices])) / max(
            oracle.best_tflops, 1e-9
        )
        static_loss_x = (
            oracle.best_tflops / static_def.best_tflops if static_def.best_tflops > 0.0 else None
        )

        rows.append(
            {
                "workload": wl.name,
                "gpu": wl.gpu.name,
                "kernel_type": wl.kernel_type,
                "space_size": space.size,
                "space_invalid_or_cliff_pct": oracle.invalid_or_cliff_rate * 100.0,
                "oracle_tflops": oracle.best_tflops,
                "oracle_config": oracle.best_config,
                "prune_pct": prune.pruned_fraction * 100.0,
                "prune_ms": prune.prune_ms,
                "frontier_size": int(prune.frontier_indices.size),
                "oracle_in_frontier": oracle_in_frontier,
                "frontier_best_pct": frontier_best_ratio * 100.0,
                "frbo_tflops": frbo.best_tflops,
                "frbo_oracle_pct": frbo.oracle_ratio * 100.0,
                "frbo_evals": frbo.evaluations,
                "frbo_invalid_pct": frbo.invalid_or_cliff_rate * 100.0,
                "frbo_config": frbo.best_config,
                "rand15_oracle_pct": rand15.oracle_ratio * 100.0,
                "rand15_invalid_pct": rand15.invalid_or_cliff_rate * 100.0,
                "bb_bo15_oracle_pct": bb_bo15.oracle_ratio * 100.0,
                "bb_bo15_invalid_pct": bb_bo15.invalid_or_cliff_rate * 100.0,
                "flops_only_tflops": flops_only.best_tflops,
                "flops_only_oracle_pct": flops_only.oracle_ratio * 100.0,
                "static_def_tflops": static_def.best_tflops,
                "static_def_oracle_pct": static_def.oracle_ratio * 100.0,
                "static_def_loss_x": static_loss_x,
            }
        )

    frbo_pcts = [r["frbo_oracle_pct"] for r in rows]
    prune_pcts = [r["prune_pct"] for r in rows]
    prune_mss = [r["prune_ms"] for r in rows]
    space_invalids = [r["space_invalid_or_cliff_pct"] for r in rows]
    rand_invalids = [r["rand15_invalid_pct"] for r in rows]
    bb_invalids = [r["bb_bo15_invalid_pct"] for r in rows]
    flops_pcts = [r["flops_only_oracle_pct"] for r in rows]
    skinny_losses = [
        r["static_def_loss_x"]
        for r in rows
        if ("SkinnyDecode" in r["workload"] and r["static_def_loss_x"] is not None)
    ]
    static_crashes = sum(1 for r in rows if r["static_def_loss_x"] is None)

    n_dynamic_shapes = 100
    ms_per_trial = 15.0
    exhaustive_total_evals = space.size * n_dynamic_shapes
    frbo_total_evals = budget * n_dynamic_shapes
    exhaustive_gpu_hours = (exhaustive_total_evals * ms_per_trial / 1000.0) / 3600.0
    frbo_gpu_seconds = frbo_total_evals * ms_per_trial / 1000.0

    summary = {
        "num_workloads": len(rows),
        "space_size": space.size,
        "budget": budget,
        "mean_space_invalid_pct": float(np.mean(space_invalids)),
        "min_prune_pct": float(min(prune_pcts)),
        "mean_prune_pct": float(np.mean(prune_pcts)),
        "max_prune_ms": float(max(prune_mss)),
        "mean_prune_ms": float(np.mean(prune_mss)),
        "all_oracles_in_frontier": all(r["oracle_in_frontier"] for r in rows),
        "min_frontier_best_pct": float(min(r["frontier_best_pct"] for r in rows)),
        "min_frbo_oracle_pct": float(min(frbo_pcts)),
        "mean_frbo_oracle_pct": float(np.mean(frbo_pcts)),
        "max_frbo_invalid_pct": float(max(r["frbo_invalid_pct"] for r in rows)),
        "mean_rand15_oracle_pct": float(np.mean([r["rand15_oracle_pct"] for r in rows])),
        "mean_rand15_invalid_pct": float(np.mean(rand_invalids)),
        "mean_bb_bo15_oracle_pct": float(np.mean([r["bb_bo15_oracle_pct"] for r in rows])),
        "mean_bb_bo15_invalid_pct": float(np.mean(bb_invalids)),
        "mean_flops_only_oracle_pct": float(np.mean(flops_pcts)),
        "min_flops_only_oracle_pct": float(min(flops_pcts)),
        "mean_static_def_oracle_pct": float(np.mean([r["static_def_oracle_pct"] for r in rows])),
        "min_skinny_static_loss_x": float(min(skinny_losses)),
        "max_skinny_static_loss_x": float(max(skinny_losses)),
        "static_smem_crashes": static_crashes,
        "dynamic_shapes": n_dynamic_shapes,
        "exhaustive_evals_100_shapes": exhaustive_total_evals,
        "frbo_evals_100_shapes": frbo_total_evals,
        "search_cost_reduction_x": float(exhaustive_total_evals) / float(frbo_total_evals),
        "exhaustive_gpu_hours_100_shapes": exhaustive_gpu_hours,
        "frbo_gpu_seconds_100_shapes": frbo_gpu_seconds,
    }
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    out = run_all_benchmarks(budget=14)
    s = out["summary"]
    print(
        f"Space size: {s['space_size']:,} (mean invalid/cliff: {s['mean_space_invalid_pct']:.1f}%) | "
        f"Workloads: {s['num_workloads']} | Budget: {s['budget']} evals"
    )
    print(
        f"Pruner: min={s['min_prune_pct']:.2f}%, mean={s['mean_prune_pct']:.2f}%, "
        f"mean_cpu={s['mean_prune_ms']:.2f} ms (max={s['max_prune_ms']:.2f} ms), "
        f"all_oracles_in_frontier={s['all_oracles_in_frontier']} (min_frontier_best={s['min_frontier_best_pct']:.2f}%)"
    )
    print(
        f"FeasibleRoofline-BO: min={s['min_frbo_oracle_pct']:.2f}%, mean={s['mean_frbo_oracle_pct']:.2f}% oracle, "
        f"invalid={s['max_frbo_invalid_pct']:.1f}%"
    )
    print(
        f"D1 Random(15): mean={s['mean_rand15_oracle_pct']:.2f}% oracle, invalid/cliff={s['mean_rand15_invalid_pct']:.1f}% | "
        f"BlackBox-BO(15): mean={s['mean_bb_bo15_oracle_pct']:.2f}% oracle, invalid/cliff={s['mean_bb_bo15_invalid_pct']:.1f}%"
    )
    print(
        f"D2 FLOPs-Only: mean={s['mean_flops_only_oracle_pct']:.2f}% oracle (worst={s['min_flops_only_oracle_pct']:.2f}%)"
    )
    print(
        f"D3 Static(128,128,64): mean={s['mean_static_def_oracle_pct']:.2f}% oracle, "
        f"skinny decode loss={s['min_skinny_static_loss_x']:.2f}x--{s['max_skinny_static_loss_x']:.2f}x, "
        f"SMEM-overflow crashes={s['static_smem_crashes']}/12"
    )
    print(
        f"D4 Exhaustive(100 shapes): {s['exhaustive_evals_100_shapes']:,} evals ({s['exhaustive_gpu_hours_100_shapes']:.2f} GPU-h) "
        f"vs FeasibleRoofline-BO {s['frbo_evals_100_shapes']:,} evals ({s['frbo_gpu_seconds_100_shapes']:.1f} s) = {s['search_cost_reduction_x']:.0f}x"
    )
    print("\nPer-workload breakdown:")
    for r in out["rows"]:
        st_str = (
            f"{r['static_def_oracle_pct']:5.1f}% ({r['static_def_loss_x']:.2f}x)"
            if r["static_def_loss_x"] is not None
            else "SMEM_OVERFLOW"
        )
        print(
            f"  {r['workload']:38s} | Oracle={r['oracle_tflops']:7.1f} | "
            f"Prune={r['prune_pct']:5.2f}% ({r['frontier_size']:4d}, {r['prune_ms']:4.2f}ms) | "
            f"FRBO={r['frbo_oracle_pct']:5.2f}% | "
            f"BB-BO={r['bb_bo15_oracle_pct']:5.1f}%({r['bb_bo15_invalid_pct']:4.0f}%inv) | "
            f"FLOPs={r['flops_only_oracle_pct']:5.1f}% | "
            f"Static={st_str}"
        )
