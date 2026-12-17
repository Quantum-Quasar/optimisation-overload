"""End-to-end deterministic benchmark runner for VLM Visual Token Pruning Lab.

Evaluates all methods across:
- Patch grids: 24x24 (576 patches) and 48x48 (2304 patches)
- Workloads: `dense_ocr`, `multiturn_bg`, `natural_salient`
- Retention ratios: R in {0.10, 0.25, 0.50, 0.75}
- Multiple deterministic seeds per configuration (default: 5 seeds)

Outputs structured JSON to `results/benchmark_results.json` and prints summary tables.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List
import numpy as np

from .cost_model import VLMConfig, compute_method_costs
from .methods import METHOD_REGISTRY, evaluate_method_on_scene
from .workloads import generate_scene


WORKLOADS = ["dense_ocr", "multiturn_bg", "natural_salient"]
GRID_SIZES = [24, 48]
RETENTION_RATIOS = [0.10, 0.25, 0.50, 0.75]
METHODS = [
    "full",
    "fastv",
    "visionzip",
    "sieve",
    "tome",
    "naive_laplacian_hf_sieve",
    "hf_anchor_sieve",
    "reversible_kv_vit_reprefill",
    "hf_reversible_hybrid",
]


def run_benchmark(n_seeds: int = 5, base_seed: int = 2026) -> Dict:
    """Execute the full deterministic benchmark matrix and return aggregated metrics."""
    cfg = VLMConfig()
    records: List[Dict] = []

    for grid_size in GRID_SIZES:
        n_patches = grid_size * grid_size
        for workload in WORKLOADS:
            # Pre-generate scenes once per (grid_size, workload) so all methods see identical inputs
            scenes = [
                generate_scene(workload=workload, grid_size=grid_size, seed=base_seed + s)
                for s in range(n_seeds)
            ]
            for r in RETENTION_RATIOS:
                for method in METHODS:
                    effective_r = 1.0 if method == "full" else r
                    costs = compute_method_costs(
                        method=method,
                        n_visual_full=n_patches,
                        retention_ratio=effective_r,
                        cfg=cfg,
                    )
                    seed_metrics = [
                        evaluate_method_on_scene(method, sc, effective_r)
                        for sc in scenes
                    ]
                    agg = {}
                    for k in seed_metrics[0].keys():
                        vals = [m[k] for m in seed_metrics]
                        agg[k] = float(np.mean(vals))
                        agg[f"{k}_std"] = float(np.std(vals))

                    records.append({
                        "grid_size": grid_size,
                        "n_patches": n_patches,
                        "workload": workload,
                        "retention_ratio": r,
                        "method": method,
                        **costs,
                        **agg,
                    })

    # Also compute explicit comparison of Full-KV CPU offload vs ViT-Embedding CPU offload
    offload_comparison = {}
    for grid_size in GRID_SIZES:
        n_patches = grid_size * grid_size
        for r in [0.10, 0.25]:
            full_kv = compute_method_costs("reversible_kv_full_offload", n_patches, r, cfg)
            vit_emb = compute_method_costs("reversible_kv_vit_reprefill", n_patches, r, cfg)
            offload_comparison[f"{grid_size}x{grid_size}_R{int(r*100)}"] = {
                "full_kv_cpu_offload_mb": full_kv["cpu_offload_mb"],
                "full_kv_rehydrate_ms": full_kv["turn2_rehydrate_ms"],
                "vit_emb_cpu_offload_mb": vit_emb["cpu_offload_mb"],
                "vit_emb_rehydrate_ms": vit_emb["turn2_rehydrate_ms"],
                "cpu_ram_reduction_x": full_kv["cpu_offload_mb"] / max(vit_emb["cpu_offload_mb"], 1e-9),
            }

    return {
        "config": {
            "n_seeds": n_seeds,
            "base_seed": base_seed,
            "grid_sizes": GRID_SIZES,
            "workloads": WORKLOADS,
            "retention_ratios": RETENTION_RATIOS,
            "methods": METHODS,
        },
        "offload_comparison": offload_comparison,
        "records": records,
    }


def print_summary(results: Dict) -> None:
    """Print concise Markdown-friendly summary tables for 48x48 and 24x24 grids."""
    records = results["records"]
    for grid_size in [24, 48]:
        print(f"\n=== Grid {grid_size}x{grid_size} ({grid_size**2} patches) @ R=25% ===")
        header = (
            f"{'Method':<28} | {'FLOPsCut':>8} | {'KVCut':>7} | "
            f"{'OCR_Surv':>8} | {'T2_BG':>7} | {'Nat_Mass':>8} | {'T2_Rehyd':>8}"
        )
        print(header)
        print("-" * len(header))
        for method in METHODS:
            ocr_rec = next(
                x for x in records
                if x["grid_size"] == grid_size and x["workload"] == "dense_ocr"
                and x["retention_ratio"] == 0.25 and x["method"] == method
            )
            mt_rec = next(
                x for x in records
                if x["grid_size"] == grid_size and x["workload"] == "multiturn_bg"
                and x["retention_ratio"] == 0.25 and x["method"] == method
            )
            nat_rec = next(
                x for x in records
                if x["grid_size"] == grid_size and x["workload"] == "natural_salient"
                and x["retention_ratio"] == 0.25 and x["method"] == method
            )
            print(
                f"{method:<28} | {ocr_rec['llm_flops_reduction_pct']:7.1f}% | "
                f"{ocr_rec['kv_mem_reduction_pct']:6.1f}% | "
                f"{ocr_rec['t1_needle_survival']*100:7.1f}% | "
                f"{mt_rec['t2_needle_survival']*100:6.1f}% | "
                f"{nat_rec['t1_attn_mass_retention']*100:7.1f}% | "
                f"{mt_rec['turn2_rehydrate_ms']:6.2f}ms"
            )

    print("\n=== Grid 48x48 (2304 patches) Retention Sweep (R = 10%, 25%, 50%, 75%) ===")
    for r in RETENTION_RATIOS:
        print(f"\n--- R = {int(r*100)}% ---")
        for method in METHODS:
            ocr_rec = next(
                x for x in records
                if x["grid_size"] == 48 and x["workload"] == "dense_ocr"
                and x["retention_ratio"] == r and x["method"] == method
            )
            mt_rec = next(
                x for x in records
                if x["grid_size"] == 48 and x["workload"] == "multiturn_bg"
                and x["retention_ratio"] == r and x["method"] == method
            )
            print(
                f"  {method:<28} FLOPsCut={ocr_rec['llm_flops_reduction_pct']:5.1f}% "
                f"KVCut={ocr_rec['kv_mem_reduction_pct']:5.1f}% "
                f"OCR_Surv={ocr_rec['t1_needle_survival']*100:5.1f}% "
                f"OCR_L2={ocr_rec['t1_attn_rel_l2']:.3f} "
                f"T2_BG={mt_rec['t2_needle_survival']*100:5.1f}% "
                f"T2_L2={mt_rec['t2_attn_rel_l2']:.3f}"
            )


def main() -> None:
    results = run_benchmark(n_seeds=5, base_seed=2026)
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print_summary(results)
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
