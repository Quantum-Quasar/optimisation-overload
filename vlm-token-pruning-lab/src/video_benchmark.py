"""End-to-end deterministic Loop-2 multi-frame video & multi-page VLM benchmark runner.

Evaluates all Loop-2 methods across:
- Stream lengths: T in {16, 32, 64} frames x 24x24 (576 patches) = 9,216 to 36,864 visual tokens
- Workloads: `video_transient_ocr`, `video_fast_pan`, `multipage_doc_stream`
- Aggressive retention ratios: R in {0.05, 0.10} (90%-95% visual token pruning)
- Multiple deterministic seeds per configuration (default: 3 seeds for fast CPU reproducibility)

Outputs structured JSON to `results/loop2_video_results.json` and prints summary tables.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List
import numpy as np

from .cost_model import VLMConfig
from .video_cost_model import (
    DeltaPagingConfig,
    block_local_submod_cost,
    compute_delta_paging_host_ram,
    compute_video_method_costs,
    exact_submod_n2_cost,
)
from .video_methods import (
    ReversibleDeltaPagedStore,
    evaluate_video_method,
    run_exact_submod_n2,
    run_st_submod_vlm,
)
from .video_workloads import generate_video_scene


VIDEO_METHODS = [
    "video_full",
    "uniform_temporal_subsample",
    "naive_temporal_merge",
    "loop1_frame_independent_hf_sieve",
    "st_submod_vlm",
    "rev_delta_paging",
    "st_submod_rev_delta",
]


def run_loop2_benchmark(n_seeds: int = 3, base_seed: int = 2026) -> Dict:
    """Execute the deterministic Loop-2 multi-frame benchmark suite."""
    cfg = VLMConfig()
    dp_cfg_int8 = DeltaPagingConfig(gop_size=16, delta_quant="int8")
    dp_cfg_fp16 = DeltaPagingConfig(gop_size=16, delta_quant="fp16")

    records: List[Dict] = []

    # 1. Main scaling sweep on video_transient_ocr across T in {16, 32, 64} and R in {0.05, 0.10}
    for n_frames in [16, 32, 64]:
        scenes = [
            generate_video_scene("video_transient_ocr", n_frames=n_frames, seed=base_seed + s)
            for s in range(n_seeds)
        ]
        for r in [0.05, 0.10]:
            for method in VIDEO_METHODS:
                eff_r = 1.0 if method == "video_full" else r
                seed_metrics = [evaluate_video_method(method, sc, eff_r) for sc in scenes]
                agg: Dict[str, float] = {}
                for k in seed_metrics[0].keys():
                    vals = [m[k] for m in seed_metrics]
                    agg[k] = float(np.mean(vals))
                act_frac = agg.get("active_delta_frac", 0.085)
                costs = compute_video_method_costs(
                    method=method,
                    n_frames=n_frames,
                    patches_per_frame=576,
                    retention_ratio=eff_r,
                    active_delta_frac=act_frac,
                    cfg=cfg,
                    dp_cfg=dp_cfg_int8,
                )
                records.append({
                    "workload": "video_transient_ocr",
                    "n_frames": n_frames,
                    "retention_ratio": r,
                    "method": method,
                    **costs,
                    **agg,
                })

    # 2. Fast-pan spatial coordinate blur falsification (T=16, R=0.10)
    pan_scenes = [
        generate_video_scene("video_fast_pan", n_frames=16, seed=base_seed + s)
        for s in range(n_seeds)
    ]
    for method in ["video_full", "naive_temporal_merge", "st_submod_vlm", "st_submod_rev_delta"]:
        eff_r = 1.0 if method == "video_full" else 0.10
        seed_metrics = [evaluate_video_method(method, sc, eff_r) for sc in pan_scenes]
        agg = {k: float(np.mean([m[k] for m in seed_metrics])) for k in seed_metrics[0].keys()}
        costs = compute_video_method_costs(method, 16, 576, eff_r, cfg=cfg, dp_cfg=dp_cfg_int8)
        records.append({
            "workload": "video_fast_pan",
            "n_frames": 16,
            "retention_ratio": 0.10,
            "method": method,
            **costs,
            **agg,
        })

    # 3. Multi-page document stream (T=32, R=0.05)
    doc_scenes = [
        generate_video_scene("multipage_doc_stream", n_frames=32, seed=base_seed + s)
        for s in range(n_seeds)
    ]
    for method in ["video_full", "uniform_temporal_subsample", "loop1_frame_independent_hf_sieve", "st_submod_vlm", "st_submod_rev_delta"]:
        eff_r = 1.0 if method == "video_full" else 0.05
        seed_metrics = [evaluate_video_method(method, sc, eff_r) for sc in doc_scenes]
        agg = {k: float(np.mean([m[k] for m in seed_metrics])) for k in seed_metrics[0].keys()}
        act_frac = agg.get("active_delta_frac", 0.08)
        costs = compute_video_method_costs(method, 32, 576, eff_r, active_delta_frac=act_frac, cfg=cfg, dp_cfg=dp_cfg_int8)
        records.append({
            "workload": "multipage_doc_stream",
            "n_frames": 32,
            "retention_ratio": 0.05,
            "method": method,
            **costs,
            **agg,
        })

    # 4. Exact O(N^2) vs Block-Local scaling profile
    scaling_profile = {}
    for n_frames in [16, 32, 64]:
        n_tok = n_frames * 576
        scaling_profile[f"T{n_frames}_N{n_tok}"] = {
            "exact_n2": exact_submod_n2_cost(n_tok),
            "block_local": block_local_submod_cost(n_tok, n_frames, 576, block_frames=4, n_landmarks=160),
        }

    # Empirical timing comparison on small N=2304 (T=4) where exact O(N^2) still fits in CPU RAM
    sc_small = generate_video_scene("video_transient_ocr", n_frames=4, seed=base_seed)
    ex_small = run_exact_submod_n2(sc_small, 0.10, max_n_guard=2500)
    bl_small = run_st_submod_vlm(sc_small, 0.10)
    scaling_profile["empirical_T4_N2304"] = {
        "exact_n2_ms": ex_small.diagnostics["runtime_ms"],
        "block_local_ms": bl_small.diagnostics["runtime_ms"],
        "speedup_x": ex_small.diagnostics["runtime_ms"] / max(bl_small.diagnostics["runtime_ms"], 1e-6),
        "exact_ratio": ex_small.diagnostics["submod_empirical_ratio"],
        "block_local_ratio": bl_small.diagnostics["submod_empirical_ratio"],
    }

    # 5. Rev-Delta-Paging FP16 vs INT8 compression & reconstruction error comparison (T=64)
    sc64 = generate_video_scene("video_transient_ocr", n_frames=64, seed=base_seed)
    delta_comparison = {}
    for qmode, dpc in [("fp16", dp_cfg_fp16), ("int8", dp_cfg_int8)]:
        store = ReversibleDeltaPagedStore(
            sc64.frame_feats, sc64.frame_values, gop_size=16, delta_thresh=0.16, quant=qmode
        )
        # Measure reconstruction error across active delta patches and all patches
        active_errs = []
        all_cos = []
        for t in range(sc64.n_frames):
            rec_f, _ = store.reconstruct_frame(t)
            cos_sim = np.sum(rec_f * sc64.frame_feats[t], axis=-1)
            all_cos.append(float(np.mean(cos_sim)))
            if t in store.delta_pages and len(store.delta_pages[t].patch_indices) > 0:
                idx = store.delta_pages[t].patch_indices
                err = np.linalg.norm(rec_f[idx] - sc64.frame_feats[t, idx], axis=-1)
                active_errs.append(float(np.max(err)))
        st_metrics = store.measure_storage_compression(d_vit_model=cfg.vit_d_model)
        cost_m = compute_delta_paging_host_ram(64, 576, store.active_delta_frac, cfg=cfg, dp_cfg=dpc)
        delta_comparison[qmode] = {
            **st_metrics,
            "compression_vs_full_kv_x": cost_m["compression_vs_full_kv_x"],
            "turn2_rehydrate_ms": cost_m["turn2_rehydrate_ms"],
            "gpu_routing_pct_of_full_kv": cost_m["gpu_routing_pct_of_full_kv"],
            "mean_frame_cos_sim": float(np.mean(all_cos)),
            "max_active_patch_l2_err": float(np.max(active_errs)) if active_errs else 0.0,
        }

    return {
        "config": {
            "n_seeds": n_seeds,
            "base_seed": base_seed,
            "frame_counts": [16, 32, 64],
            "retention_ratios": [0.05, 0.10],
        },
        "scaling_profile": scaling_profile,
        "delta_paging_comparison_T64": delta_comparison,
        "records": records,
    }


def print_loop2_summary(results: Dict) -> None:
    records = results["records"]
    print("\n=== Loop 2: video_transient_ocr @ R=5% (95% pruned), T=64 (36,864 tokens) ===")
    header = (
        f"{'Method':<34} | {'FLOPsCut':>8} | {'KVCut':>6} | "
        f"{'T1_OCR':>6} | {'T2_BG':>6} | {'HostMB':>7} | {'SubRatio':>8}"
    )
    print(header)
    print("-" * len(header))
    for m in VIDEO_METHODS:
        rec = next(
            x for x in records
            if x["workload"] == "video_transient_ocr" and x["n_frames"] == 64
            and x["retention_ratio"] == 0.05 and x["method"] == m
        )
        sr = rec.get("submod_empirical_ratio", 0.0)
        sr_str = f"{sr:8.3f}" if sr > 0 else f"{'-':>8}"
        print(
            f"{m:<34} | {rec['llm_flops_reduction_pct']:7.1f}% | "
            f"{rec['kv_mem_reduction_pct']:5.1f}% | "
            f"{rec['t1_needle_survival']*100:5.1f}% | "
            f"{rec['t2_needle_survival']*100:5.1f}% | "
            f"{rec['host_dram_mb']:7.2f} | {sr_str}"
        )


def main() -> None:
    results = run_loop2_benchmark(n_seeds=3, base_seed=2026)
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "loop2_video_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print_loop2_summary(results)
    print(f"\nSaved Loop-2 results to {out_path}")


if __name__ == "__main__":
    main()
