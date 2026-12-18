#!/usr/bin/env python3
"""Head-to-head benchmark & falsification suite for multimodal-rag-video-indexing."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from src.cost_model import (
    HierVideoConfig,
    LongVideoSpec,
    hier_video_index_metrics,
    nyquist_miss_rate_analytical,
    raw_colpali_index_metrics,
)
from src.indexing import (
    HierVideoMuveraRaBitQIndex,
    NaiveGlobalFrameDiffIndex,
    PSAnchorCertMaxSimIndex,
    RawColPaliIndex,
    SingleMeanPoolClipIndex,
    UniformSubsampleIndex,
)
from src.workload import VideoWorkload, generate_long_video_workload


def evaluate_index_recall(
    index_obj,
    workload: VideoWorkload,
    top_k: int = 10,
    is_clip_index: bool = False,
) -> Dict[str, float]:
    """Evaluate Recall@K, MRR@K, Needle Keyframe Capture Rate, and mean reranked count."""
    hits = 0
    mrr_sum = 0.0
    rerank_counts: List[int] = []

    for needle in workload.needles:
        gt_frames = workload.needle_frame_sets[needle.needle_id]
        if is_clip_index:
            ranges = index_obj.search_clip_ranges(needle.query_tokens, top_k=top_k)
            rerank_counts.append(len(index_obj.clip_ranges))
            rank_found = None
            for r_idx, (s, e) in enumerate(ranges, start=1):
                if any(s <= f < e for f in gt_frames):
                    rank_found = r_idx
                    break
        else:
            top_frames, n_rerank = index_obj.search(needle.query_tokens, top_k=top_k)
            rerank_counts.append(n_rerank)
            rank_found = None
            for r_idx, f in enumerate(top_frames, start=1):
                if int(f) in gt_frames:
                    rank_found = r_idx
                    break

        if rank_found is not None:
            hits += 1
            mrr_sum += 1.0 / float(rank_found)

    n_q = len(workload.needles)
    if hasattr(index_obj, "kf_indices") and index_obj.kf_indices is not None:
        kf_set = set(int(x) for x in index_obj.kf_indices)
        captured = sum(
            1 for nd in workload.needles
            if any(f in kf_set for f in workload.needle_frame_sets[nd.needle_id])
        )
        capture_rate = captured / float(n_q)
        n_kf = len(index_obj.kf_indices)
    elif is_clip_index:
        capture_rate = 1.0
        n_kf = len(index_obj.clip_ranges)
    else:
        capture_rate = 1.0
        n_kf = workload.frames.shape[0]

    return {
        "recall_at_10": hits / float(n_q),
        "mrr_at_10": mrr_sum / float(n_q),
        "needle_capture_rate": capture_rate,
        "n_keyframes": float(n_kf),
        "mean_reranked": float(np.mean(rerank_counts)),
    }


def run_benchmark(seeds: tuple[int, ...] = (2026, 2027, 2028, 2029, 2030)) -> Dict[str, Dict[str, float]]:
    """Run multi-seed empirical benchmark + 10-hour analytical scaling."""
    spec = LongVideoSpec()
    raw_10h = raw_colpali_index_metrics(spec)
    hier_10h = hier_video_index_metrics(spec, HierVideoConfig())

    print("=== 10-Hour Video (2 FPS = 72,000 frames, P=1024 patches) Analytical Scaling ===")
    print(f"  Raw ColPali D=128 FP32 RAM : {raw_10h['ram_d128_fp32_gb']:.2f} GB (FP16: {raw_10h['ram_d128_fp16_gb']:.2f} GB, +HNSW: {raw_10h['ram_d128_fp32_hnsw_gb']:.2f} GB)")
    print(f"  Raw ColPali D=512 FP32 RAM : {raw_10h['ram_d512_fp32_gb']:.2f} GB (>100 GB wall!), scan latency: {raw_10h['scan_latency_ms']:.1f} ms")
    print(f"  HierVideo-MUVERA-RaBitQ    : {hier_10h['total_ram_mb']:.2f} MB total (Tier-1 FDE: {hier_10h['tier1_ram_mb']:.2f} MB, Tier-2 INT8: {hier_10h['tier2_ram_mb']:.2f} MB)")
    print(f"  Compression vs D=128 FP32  : {hier_10h['compression_vs_d128_fp32']:.1f}x (vs FP16: {hier_10h['compression_vs_d128_fp16']:.1f}x, vs D=512 FP32: {hier_10h['compression_vs_d512_fp32']:.1f}x)")
    print(f"  Full-1024-Patch INT8 Comp  : {hier_10h['compression_full_patch_vs_d128_fp32']:.1f}x ({hier_10h['total_full_patch_ram_mb']:.1f} MB)")
    print(f"  Two-Stage Query Latency    : {hier_10h['total_latency_ms']:.2f} ms (Stage-1: {hier_10h['stage1_latency_ms']:.3f} ms, Stage-2: {hier_10h['stage2_latency_ms']:.2f} ms)")
    print(f"  Nyquist 0.1 FPS Miss Rate  : {nyquist_miss_rate_analytical(2.0, 0.1)*100:.1f}% analytical lower bound")
    print()

    method_names = [
        "raw_colpali_oracle",
        "hier_video_muvera_rabitq_2bit",
        "ps_anchor_cert_maxsim_4bit",
        "ablation_uniform_patch_fde",
        "uniform_0.1fps_subsample",
        "single_mean_pool_clip",
        "naive_global_frame_diff",
    ]
    accum: Dict[str, List[Dict[str, float]]] = {m: [] for m in method_names}

    for seed in seeds:
        wl = generate_long_video_workload(
            n_frames=3600,
            fps=2.0,
            n_shots=60,
            n_patches=64,
            dim=64,
            n_needles=40,
            needle_duration_sec=2.0,
            n_needle_patches=2,
            n_query_tokens=8,
            bg_jitter_std=0.045,
            seed=seed,
        )

        # 1. Oracle Raw ColPali
        raw_idx = RawColPaliIndex()
        raw_idx.build(wl.frames)
        accum["raw_colpali_oracle"].append(evaluate_index_recall(raw_idx, wl))

        # 2. Novel Algorithm 1: HierVideo-MUVERA-RaBitQ (2-bit RaBitQ + 16 salient INT8 patches)
        hv_idx = HierVideoMuveraRaBitQIndex(
            dim=64, r_reps=8, k_sim=4, d_proj=16, rabitq_bits=2,
            p_salient=16, tau_scene=0.12, tau_ocr=0.95, max_gap=120, rerank_m=48,
            salience_anchored_fde=True, seed=seed,
        )
        hv_idx.build(wl.frames)
        accum["hier_video_muvera_rabitq_2bit"].append(evaluate_index_recall(hv_idx, wl))

        # 3. Novel Algorithm 2: PS-Anchor + Certified Early-Exit MaxSim (4-bit RaBitQ)
        ps_idx = PSAnchorCertMaxSimIndex(
            dim=64, r_reps=8, k_sim=4, d_proj=16, rabitq_bits=4,
            p_salient=16, tau_scene=0.12, tau_ocr=0.95, max_gap=120,
            rerank_m=48, min_rerank=16, safety_sigma=2.5, seed=seed,
        )
        ps_idx.build(wl.frames)
        accum["ps_anchor_cert_maxsim_4bit"].append(evaluate_index_recall(ps_idx, wl))

        # 4. Ablation: HierVideo WITHOUT salience-anchored FDE (raw 64-patch FDE -> bucket dilution)
        ab_idx = HierVideoMuveraRaBitQIndex(
            dim=64, r_reps=8, k_sim=4, d_proj=16, rabitq_bits=2,
            p_salient=16, tau_scene=0.12, tau_ocr=0.95, max_gap=120, rerank_m=48,
            salience_anchored_fde=False, seed=seed,
        )
        ab_idx.build(wl.frames)
        accum["ablation_uniform_patch_fde"].append(evaluate_index_recall(ab_idx, wl))

        # 5. Dead End 1: Uniform 0.1 FPS Subsampling
        uni_idx = UniformSubsampleIndex(fps=2.0, target_fps=0.1)
        uni_idx.build(wl.frames)
        accum["uniform_0.1fps_subsample"].append(evaluate_index_recall(uni_idx, wl))

        # 6. Dead End 2: Single Mean-Pooled Clip Embedding
        mp_idx = SingleMeanPoolClipIndex(clip_frames=20)
        mp_idx.build(wl.frames)
        accum["single_mean_pool_clip"].append(evaluate_index_recall(mp_idx, wl, is_clip_index=True))

        # 7. Dead End 4: Naive Global Frame-Diff Deduplication
        gd_idx = NaiveGlobalFrameDiffIndex(tau_global=0.08)
        gd_idx.build(wl.frames)
        accum["naive_global_frame_diff"].append(evaluate_index_recall(gd_idx, wl))

    summary: Dict[str, Dict[str, float]] = {}
    print(f"=== Empirical Multi-Seed Results ({len(seeds)} seeds x 40 brief 2s OCR needles in 3,600 frames) ===")
    header = f"{'Method':<32} | {'Recall@10':>9} | {'MRR@10':>8} | {'Capture':>8} | {'Keyframes':>9} | {'Reranked':>8}"
    print(header)
    print("-" * len(header))
    for name in method_names:
        rows = accum[name]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        summary[name] = agg
        print(
            f"{name:<32} | {agg['recall_at_10']*100:>8.2f}% | {agg['mrr_at_10']:>8.4f} | "
            f"{agg['needle_capture_rate']*100:>7.2f}% | {agg['n_keyframes']:>9.1f} | {agg['mean_reranked']:>8.1f}"
        )

    return summary


if __name__ == "__main__":
    run_benchmark()
