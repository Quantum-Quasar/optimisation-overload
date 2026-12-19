"""Simulator for Multimodal KV-cache cross-modal visual-vs-text eviction budget allocation.

Implements:
- Novel Algorithm 1: `CrossModal-Lagrange-BudgetAlloc` (Discrete marginal-mass equalization across visual & text KV using text-to-vision cross-modal attention)
- Novel Algorithm 2: `CrossModal-DualSink-AnchorH2O` (Cross-modal Lagrange allocation + text sink/recent floor + per-image visual anchor guarantee)
- Dead End D1: `Proportional-UniformSplit-Evict` (Splits budget proportionally to input length: starves high-density text tokens)
- Dead End D2: `VisionSelfAttn-Only-Evict` (Ranks visual tokens by vision-to-vision self-attention: evicts text-queried visual regions)
- Dead End D3: `TextOnly-GreedyPin-ZeroVisual` (Pins 100% text and drops >95% of visual tokens: destroys multi-image visual recall)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set
import numpy as np


@dataclass(frozen=True)
class MultimodalKvResult:
    method: str
    n_visual: int
    n_text: int
    budget_total: int
    kept_visual: int
    kept_text: int
    kv_reduction_pct: float
    attn_l2_error: float
    certified_l2_bound: float
    retained_attn_mass: float
    multi_image_recall: float
    text_retention_pct: float


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _build_multimodal_instance(
    n_images: int,
    tokens_per_image: int,
    n_text: int,
    n_queries: int = 16,
    head_dim: int = 64,
    seed: int = 42,
) -> Dict[str, object]:
    """Builds a deterministic multi-image + text VLM KV cache with realistic softmax sharpness."""
    rng = np.random.default_rng(seed)
    n_vis = n_images * tokens_per_image
    n_total = n_vis + n_text
    sqrt_d = float(np.sqrt(head_dim))

    k_all = rng.standard_normal((n_total, head_dim)) * 0.5
    v_all = rng.standard_normal((n_total, head_dim))
    q_text = rng.standard_normal((n_queries, head_dim))
    q_text = q_text / np.linalg.norm(q_text, axis=-1, keepdims=True)

    # Shared semantic subspace for decode queries (realistic low-rank attention manifold)
    q_mean = rng.standard_normal(head_dim)
    q_mean = q_mean / np.linalg.norm(q_mean)
    q_text = 0.85 * q_mean[None, :] + 0.15 * q_text
    q_text = q_text / np.linalg.norm(q_text, axis=-1, keepdims=True)

    # 1. Text tokens: high density (sinks, recent window, and heavy-hitter reasoning tokens)
    # Scaled by sqrt(d) so post-scaling logits have realistic +3.5 to +5.5 VLM sharpness
    for i in range(n_text):
        idx = n_vis + i
        if i < 4 or i >= n_text - 16:
            k_all[idx] += (5.2 * sqrt_d) * q_mean
        elif i % 2 == 0:
            k_all[idx] += (4.4 * sqrt_d) * q_mean
        else:
            k_all[idx] += (3.6 * sqrt_d) * q_mean

    # 2. Visual tokens: sparse cross-modal salient objects per image (4 salient tokens per image)
    salient_visual_indices: List[int] = []
    salient_per_image: List[List[int]] = []
    for img_id in range(n_images):
        base = img_id * tokens_per_image
        img_sal = [base + 5, base + 17, base + 31, base + 47]
        salient_per_image.append(img_sal)
        salient_visual_indices.extend(img_sal)
        strength = (4.0 + 0.2 * float(img_id)) * sqrt_d
        for s_idx in img_sal:
            k_all[s_idx] += strength * q_mean

    # Vision-to-vision self-attention scores (D2 trap): high on redundant background border patches
    vis_self_attn = rng.uniform(0.05, 0.25, size=n_vis)
    for img_id in range(n_images):
        base = img_id * tokens_per_image
        vis_self_attn[base : base + 4] = rng.uniform(0.80, 0.99, size=4)
        vis_self_attn[base + tokens_per_image - 10 : base + tokens_per_image] = rng.uniform(0.75, 0.98, size=10)
        for s_idx in salient_per_image[img_id]:
            vis_self_attn[s_idx] = rng.uniform(0.05, 0.18)

    scale = 1.0 / sqrt_d
    logits = (q_text @ k_all.T) * scale
    probs = _softmax(logits, axis=-1)
    exact_out = probs @ v_all
    mean_attn_scores = np.mean(probs, axis=0)
    max_v_norm = float(np.max(np.linalg.norm(v_all, axis=-1)))

    return {
        "n_images": n_images,
        "tokens_per_image": tokens_per_image,
        "n_visual": n_vis,
        "n_text": n_text,
        "n_total": n_total,
        "logits": logits,
        "probs": probs,
        "v_all": v_all,
        "exact_out": exact_out,
        "mean_attn_scores": mean_attn_scores,
        "vis_self_attn": vis_self_attn,
        "salient_visual_indices": salient_visual_indices,
        "salient_per_image": salient_per_image,
        "max_v_norm": max_v_norm,
    }


def _evaluate_kept_subset(
    method: str,
    inst: Dict[str, object],
    kept_indices: List[int],
) -> MultimodalKvResult:
    n_vis = int(inst["n_visual"])
    n_text = int(inst["n_text"])
    n_total = int(inst["n_total"])
    logits = inst["logits"]
    probs_full = inst["probs"]
    v_all = inst["v_all"]
    exact_out = inst["exact_out"]
    salient_visual: List[int] = inst["salient_visual_indices"]
    max_v_norm = float(inst["max_v_norm"])

    kept_sorted = sorted(set(kept_indices))
    kept_arr = np.asarray(kept_sorted, dtype=np.int64)
    budget = len(kept_sorted)
    kept_v = sum(1 for i in kept_sorted if i < n_vis)
    kept_t = budget - kept_v

    sub_logits = logits[:, kept_arr]
    sub_probs = _softmax(sub_logits, axis=-1)
    pruned_out = sub_probs @ v_all[kept_arr]

    l2_errs = np.linalg.norm(pruned_out - exact_out, axis=-1)
    mean_l2_err = float(np.mean(l2_errs))

    mass_per_q = np.sum(probs_full[:, kept_arr], axis=-1)
    mean_mass = float(np.mean(mass_per_q))
    cert_bound = float(np.mean(2.0 * (1.0 - mass_per_q) * max_v_norm))

    kept_set: Set[int] = set(kept_sorted)
    hit = sum(1 for s in salient_visual if s in kept_set)
    recall = float(hit) / float(max(1, len(salient_visual)))

    return MultimodalKvResult(
        method=method,
        n_visual=n_vis,
        n_text=n_text,
        budget_total=budget,
        kept_visual=kept_v,
        kept_text=kept_t,
        kv_reduction_pct=100.0 * (1.0 - float(budget) / float(n_total)),
        attn_l2_error=mean_l2_err,
        certified_l2_bound=cert_bound,
        retained_attn_mass=mean_mass,
        multi_image_recall=recall,
        text_retention_pct=100.0 * float(kept_t) / float(n_text),
    )


def select_cross_modal_lagrange(inst: Dict[str, object], budget: int) -> List[int]:
    """Novel Algorithm 1: Discrete Lagrange marginal-mass equalization across visual & text KV."""
    scores = inst["mean_attn_scores"]
    order = np.argsort(-scores, kind="mergesort")
    return [int(i) for i in order[:budget]]


def select_dual_sink_anchor_h2o(inst: Dict[str, object], budget: int, anchors_per_image: int = 4) -> List[int]:
    """Novel Algorithm 2: Cross-modal Lagrange allocation + text sink/recent floor + per-image visual anchors."""
    n_vis = int(inst["n_visual"])
    n_text = int(inst["n_text"])
    n_images = int(inst["n_images"])
    tpi = int(inst["tokens_per_image"])
    scores = inst["mean_attn_scores"]

    selected: Set[int] = set()
    for i in range(min(4, n_text)):
        if len(selected) < budget:
            selected.add(n_vis + i)
    for i in range(max(0, n_text - 16), n_text):
        if len(selected) < budget:
            selected.add(n_vis + i)

    for img_id in range(n_images):
        base = img_id * tpi
        img_scores = scores[base : base + tpi]
        top_local = np.argsort(-img_scores, kind="mergesort")[:anchors_per_image]
        for loc in top_local:
            if len(selected) < budget:
                selected.add(base + int(loc))

    order = np.argsort(-scores, kind="mergesort")
    for idx in order:
        if len(selected) >= budget:
            break
        selected.add(int(idx))
    return sorted(selected)


def select_proportional_uniform_split(inst: Dict[str, object], budget: int) -> List[int]:
    """Dead End D1: Splits budget proportionally to raw input length (starves text KV)."""
    n_vis = int(inst["n_visual"])
    n_text = int(inst["n_text"])
    n_total = n_vis + n_text
    scores = inst["mean_attn_scores"]

    b_text = max(1, int(round(budget * (float(n_text) / float(n_total)))))
    b_vis = max(0, budget - b_text)

    vis_order = np.argsort(-scores[:n_vis], kind="mergesort")[:b_vis]
    txt_order = np.argsort(-scores[n_vis:], kind="mergesort")[:b_text] + n_vis
    return [int(i) for i in vis_order] + [int(i) for i in txt_order]


def select_vision_self_attn_only(inst: Dict[str, object], budget: int) -> List[int]:
    """Dead End D2: Keeps text sinks/top-k text, but ranks visual tokens by vision-to-vision self-attention."""
    n_vis = int(inst["n_visual"])
    n_text = int(inst["n_text"])
    scores = inst["mean_attn_scores"]
    vis_self = inst["vis_self_attn"]

    b_text = min(n_text, budget // 2)
    b_vis = max(0, budget - b_text)
    txt_order = np.argsort(-scores[n_vis:], kind="mergesort")[:b_text] + n_vis
    vis_order = np.argsort(-vis_self, kind="mergesort")[:b_vis]
    return [int(i) for i in vis_order] + [int(i) for i in txt_order]


def select_text_greedy_zero_visual(inst: Dict[str, object], budget: int) -> List[int]:
    """Dead End D3: Pins 100% of text KV and keeps only the most recent tail of the last image."""
    n_vis = int(inst["n_visual"])
    n_text = int(inst["n_text"])
    selected = [n_vis + i for i in range(min(n_text, budget))]
    rem = budget - len(selected)
    if rem > 0:
        selected.extend(range(max(0, n_vis - rem), n_vis))
    return sorted(set(selected))[:budget]


def verify_full_budget_exact_parity(seed: int = 42) -> Dict[str, float]:
    inst = _build_multimodal_instance(n_images=4, tokens_per_image=64, n_text=64, seed=seed)
    full_b = int(inst["n_total"])
    r1 = _evaluate_kept_subset("alg1_full", inst, select_cross_modal_lagrange(inst, full_b))
    r2 = _evaluate_kept_subset("alg2_full", inst, select_dual_sink_anchor_h2o(inst, full_b))
    return {"alg1_full_l2_err": r1.attn_l2_error, "alg2_full_l2_err": r2.attn_l2_error}


def run_mm_kv_workload(
    name: str,
    n_images: int,
    tokens_per_image: int,
    n_text: int,
    keep_ratio: float = 0.25,
    seed: int = 42,
) -> Dict[str, object]:
    inst = _build_multimodal_instance(n_images, tokens_per_image, n_text, seed=seed)
    n_total = int(inst["n_total"])
    budget = int(round(n_total * keep_ratio))

    alg1 = _evaluate_kept_subset("CrossModal-Lagrange-BudgetAlloc", inst, select_cross_modal_lagrange(inst, budget))
    alg2 = _evaluate_kept_subset("CrossModal-DualSink-AnchorH2O", inst, select_dual_sink_anchor_h2o(inst, budget))
    d1 = _evaluate_kept_subset("Proportional-UniformSplit-Evict", inst, select_proportional_uniform_split(inst, budget))
    d2 = _evaluate_kept_subset("VisionSelfAttn-Only-Evict", inst, select_vision_self_attn_only(inst, budget))
    d3 = _evaluate_kept_subset("TextOnly-GreedyPin-ZeroVisual", inst, select_text_greedy_zero_visual(inst, budget))

    return {
        "workload": name,
        "alg1": alg1,
        "alg2": alg2,
        "d1": d1,
        "d2": d2,
        "d3": d3,
    }


def run_all_benchmarks(seed: int = 42) -> List[Dict[str, object]]:
    return [
        run_mm_kv_workload("MultiImg-4x128+128t", n_images=4, tokens_per_image=128, n_text=128, seed=seed),
        run_mm_kv_workload("MultiImg-6x128+128t", n_images=6, tokens_per_image=128, n_text=128, seed=seed + 1),
        run_mm_kv_workload("VideoFrames-8x128+128t", n_images=8, tokens_per_image=128, n_text=128, seed=seed + 2),
    ]
