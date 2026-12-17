"""Implementations of VLM visual token pruning, merging, and reversible offloading methods.

Methods implemented:
- `full`: Unpruned baseline (R = 100%).
- `fastv`: Early-layer (K=2) LLM attention-based visual token pruning (irreversible).
- `visionzip`: Pre-LLM CLS-dominant selection + contextual merging of non-dominant patches.
- `sieve`: Query-aware cross-modal residual energy selection conditioned on Turn-1 query.
- `tome`: Progressive bipartite soft Token Merging inside ViT layers.
- `hf_anchor_sieve`: Hybrid local window-novelty high-frequency anchor reservation +
  uniform spatial-coverage anchors + query-aware SIEVE selection (with strict no-merge guard).
- `reversible_kv_vit_reprefill`: Turn-1 SIEVE pruning + Tier-2 CPU ViT-embedding offload +
  lightweight GPU routing keys for Turn-2 selective rehydration.
- `hf_reversible_hybrid`: Combined `hf_anchor_sieve` (Turn 1) + `reversible_kv_vit_reprefill`
  (Turn 2) — solves both Dense OCR and Multi-Turn Background VQA simultaneously.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from .workloads import PatchGridScene


@dataclass
class CompressedVisualState:
    """Active visual tokens for Turn 1 and Turn 2 after compression/rehydration."""
    t1_feats: np.ndarray
    t1_values: np.ndarray
    t1_weights: np.ndarray
    t1_members: List[List[int]]
    t2_feats: np.ndarray
    t2_values: np.ndarray
    t2_weights: np.ndarray
    t2_members: List[List[int]]


def _normalize_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _subset_state(
    scene: PatchGridScene,
    indices: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[int]]]:
    idx = np.sort(np.unique(indices.astype(np.int32)))
    feats = scene.patch_feats[idx]
    vals = scene.patch_values[idx]
    weights = np.ones(len(idx), dtype=np.float32)
    members = [[int(i)] for i in idx]
    return feats, vals, weights, members


def compute_local_high_frequency_score(scene: PatchGridScene) -> np.ndarray:
    """Compute local window-novelty high-frequency score for each patch.

    Combines:
    1. 5x5 local window contrast: `||x_{r,c} - mean_{5x5}(r,c)||_2`
    2. Local non-redundancy: `1 - mean(cos(x_{r,c}, x_{r',c'}))` over the 5x5 window
       (excluding self). Repetitive textures, checkerboard body text, and long panel
       edges have many near-identical neighbors in their 5x5 window and are suppressed,
       whereas tiny 1-4 patch OCR needles and chart tick values remain sharply isolated.
    """
    h, w, d = scene.grid_h, scene.grid_w, scene.d_feat
    grid = scene.patch_feats.reshape(h, w, d)
    pad = 2
    padded = np.pad(grid, ((pad, pad), (pad, pad), (0, 0)), mode="edge")

    # Vectorized 5x5 window mean and mean cosine similarity
    win_sum = np.zeros_like(grid)
    sim_sum = np.zeros((h, w), dtype=np.float32)
    count = 0
    for dr in range(-pad, pad + 1):
        for dc in range(-pad, pad + 1):
            if dr == 0 and dc == 0:
                continue
            shifted = padded[pad + dr:pad + dr + h, pad + dc:pad + dc + w]
            win_sum += shifted
            sim_sum += np.sum(grid * shifted, axis=-1)
            count += 1

    win_mean = win_sum / float(count)
    contrast = np.linalg.norm(grid - win_mean, axis=-1)
    mean_sim = sim_sum / float(count)
    # Non-redundancy: isolated 1-4 patch needles have low average similarity to their 5x5 window
    non_redundancy = np.clip(1.0 - mean_sim, 0.0, 2.0)
    score = (contrast * non_redundancy).reshape(h * w)
    return score.astype(np.float32)


def compute_sieve_scores(scene: PatchGridScene, query: np.ndarray) -> np.ndarray:
    """Cross-modal query alignment + residual energy relative to global mean patch."""
    mean_patch = np.mean(scene.patch_feats, axis=0, keepdims=True)
    residual = scene.patch_feats - mean_patch
    residual_energy = np.linalg.norm(residual, axis=-1)
    q_align = scene.patch_feats @ query
    q_z = (q_align - np.mean(q_align)) / (np.std(q_align) + 1e-6)
    r_z = (residual_energy - np.mean(residual_energy)) / (np.std(residual_energy) + 1e-6)
    return (0.85 * q_z + 0.15 * r_z).astype(np.float32)


def _select_spatial_coverage_indices(h: int, w: int, n_cov: int) -> np.ndarray:
    """Select n_cov uniformly strided 2D spatial-coverage anchor indices."""
    if n_cov <= 0:
        return np.array([], dtype=np.int32)
    side = max(1, int(np.floor(np.sqrt(n_cov))))
    rows = np.linspace(0, h - 1, side, dtype=np.int32)
    cols = np.linspace(0, w - 1, side, dtype=np.int32)
    grid_idx = [int(r * w + c) for r in rows for c in cols]
    return np.unique(np.array(grid_idx, dtype=np.int32))[:n_cov]


def run_full(scene: PatchGridScene, retention_ratio: float = 1.0) -> CompressedVisualState:
    del retention_ratio
    idx = np.arange(scene.grid_h * scene.grid_w, dtype=np.int32)
    f, v, w, m = _subset_state(scene, idx)
    return CompressedVisualState(f, v, w, m, f, v, w, m)


def run_fastv(scene: PatchGridScene, retention_ratio: float) -> CompressedVisualState:
    """FastV: prune visual tokens after LLM Layer K=2 using Layer-K attention scores."""
    n = scene.grid_h * scene.grid_w
    k = max(1, int(round(n * retention_ratio)))
    top_idx = np.argpartition(scene.layer_k_attn_t1, -k)[-k:]
    f, v, w, m = _subset_state(scene, top_idx)
    return CompressedVisualState(f, v, w, m, f, v, w, m)


def run_visionzip(scene: PatchGridScene, retention_ratio: float) -> CompressedVisualState:
    """VisionZip: pre-LLM CLS-dominant tokens (85%) + contextual merged tokens (15%)."""
    n = scene.grid_h * scene.grid_w
    k = max(1, int(round(n * retention_ratio)))
    if k >= n:
        return run_full(scene, 1.0)

    k_dom = max(1, int(round(0.85 * k)))
    k_ctx = max(0, k - k_dom)

    order = np.argsort(-scene.cls_attn)
    dom_idx = order[:k_dom]
    rem_idx = order[k_dom:]

    feats_list = [scene.patch_feats[dom_idx]]
    vals_list = [scene.patch_values[dom_idx]]
    weights_list = [np.ones(k_dom, dtype=np.float32)]
    members: List[List[int]] = [[int(i)] for i in dom_idx]

    if k_ctx > 0 and len(rem_idx) > 0:
        n_targets = min(k_ctx, len(rem_idx))
        stride_pos = np.linspace(0, len(rem_idx) - 1, n_targets, dtype=np.int32)
        target_idx = rem_idx[stride_pos]
        target_feats = scene.patch_feats[target_idx]

        rem_feats = scene.patch_feats[rem_idx]
        sim = rem_feats @ target_feats.T
        assign = np.argmax(sim, axis=1)

        ctx_feats = np.zeros((n_targets, scene.d_feat), dtype=np.float32)
        ctx_vals = np.zeros((n_targets, scene.d_feat), dtype=np.float32)
        ctx_weights = np.zeros(n_targets, dtype=np.float32)
        for c in range(n_targets):
            mask = assign == c
            if not np.any(mask):
                t_i = int(target_idx[c])
                ctx_feats[c] = scene.patch_feats[t_i]
                ctx_vals[c] = scene.patch_values[t_i]
                ctx_weights[c] = 1.0
                members.append([t_i])
            else:
                grp = rem_idx[mask]
                ctx_feats[c] = np.mean(scene.patch_feats[grp], axis=0)
                ctx_vals[c] = np.mean(scene.patch_values[grp], axis=0)
                ctx_weights[c] = float(len(grp))
                members.append([int(i) for i in grp])

        ctx_feats = _normalize_rows(ctx_feats)
        feats_list.append(ctx_feats)
        vals_list.append(ctx_vals)
        weights_list.append(ctx_weights)

    f = np.concatenate(feats_list, axis=0)
    v = np.concatenate(vals_list, axis=0)
    w = np.concatenate(weights_list, axis=0)
    return CompressedVisualState(f, v, w, members, f, v, w, members)


def run_sieve(scene: PatchGridScene, retention_ratio: float) -> CompressedVisualState:
    """SIEVE: query-aware cross-modal residual energy selection (irreversible)."""
    n = scene.grid_h * scene.grid_w
    k = max(1, int(round(n * retention_ratio)))
    scores = compute_sieve_scores(scene, scene.query_t1)
    top_idx = np.argpartition(scores, -k)[-k:]
    f, v, w, m = _subset_state(scene, top_idx)
    return CompressedVisualState(f, v, w, m, f, v, w, m)


def run_tome(
    scene: PatchGridScene,
    retention_ratio: float,
    n_merge_steps: int = 12,
) -> CompressedVisualState:
    """ToMe: progressive bipartite soft token merging inside ViT layers."""
    n = scene.grid_h * scene.grid_w
    target_k = max(1, int(round(n * retention_ratio)))
    if target_k >= n:
        return run_full(scene, 1.0)

    feats = scene.patch_feats.copy()
    vals = scene.patch_values.copy()
    weights = np.ones(n, dtype=np.float32)
    members: List[List[int]] = [[i] for i in range(n)]

    total_to_remove = n - target_k
    remaining_steps = n_merge_steps

    while len(feats) > target_k:
        curr_n = len(feats)
        to_remove_now = min(
            curr_n - target_k,
            max(1, int(np.ceil(total_to_remove / max(1, remaining_steps)))),
        )
        a_idx = np.arange(0, curr_n, 2)
        b_idx = np.arange(1, curr_n, 2)
        if len(b_idx) == 0:
            break
        r = min(to_remove_now, len(a_idx))

        a_feats = _normalize_rows(feats[a_idx])
        b_feats = _normalize_rows(feats[b_idx])
        sim = a_feats @ b_feats.T
        best_b_local = np.argmax(sim, axis=1)
        best_sim = sim[np.arange(len(a_idx)), best_b_local]

        merge_a_local = np.argpartition(best_sim, -r)[-r:]
        merge_mask_a = np.zeros(len(a_idx), dtype=bool)
        merge_mask_a[merge_a_local] = True

        b_feat_acc = feats[b_idx] * weights[b_idx, None]
        b_val_acc = vals[b_idx] * weights[b_idx, None]
        b_w_acc = weights[b_idx].copy()
        b_mem_acc = [list(members[i]) for i in b_idx]

        for loc_a in merge_a_local:
            orig_a = int(a_idx[loc_a])
            loc_b = int(best_b_local[loc_a])
            w_a = float(weights[orig_a])
            b_feat_acc[loc_b] += feats[orig_a] * w_a
            b_val_acc[loc_b] += vals[orig_a] * w_a
            b_w_acc[loc_b] += w_a
            b_mem_acc[loc_b].extend(members[orig_a])

        b_feat_new = _normalize_rows(b_feat_acc / b_w_acc[:, None])
        b_val_new = b_val_acc / b_w_acc[:, None]

        keep_a_orig = a_idx[~merge_mask_a]
        feats = np.concatenate([feats[keep_a_orig], b_feat_new], axis=0)
        vals = np.concatenate([vals[keep_a_orig], b_val_new], axis=0)
        weights = np.concatenate([weights[keep_a_orig], b_w_acc], axis=0)
        members = [members[int(i)] for i in keep_a_orig] + b_mem_acc

        total_to_remove = len(feats) - target_k
        remaining_steps = max(1, remaining_steps - 1)

    return CompressedVisualState(feats, vals, weights, members, feats, vals, weights, members)


def run_hf_anchor_sieve(
    scene: PatchGridScene,
    retention_ratio: float,
    max_hf_frac: float = 0.25,
    cov_frac: float = 0.08,
) -> CompressedVisualState:
    """Hybrid Novel Pathway 1: Local Window-Novelty HF Anchor + Spatial Coverage + SIEVE.

    Reserves:
    - Adaptive high-frequency novelty budget: patches whose 5x5 window-novelty contrast
      exceeds `mu + 2.0 * sigma` (capped at `max_hf_frac * k`) are reserved unmerged.
      Suppresses repetitive borders/body text while reliably anchoring tiny 1-4 patch
      OCR needles and chart values.
    - `cov_frac` of k for uniform 2D strided spatial-coverage anchors.
    - Remaining budget for Turn-1 query-aware SIEVE selection.
    """
    n = scene.grid_h * scene.grid_w
    k = max(1, int(round(n * retention_ratio)))
    if k >= n:
        return run_full(scene, 1.0)

    hf_scores = compute_local_high_frequency_score(scene)
    hf_thresh = float(np.mean(hf_scores) + 2.0 * np.std(hf_scores))
    hf_candidates = np.where(hf_scores >= hf_thresh)[0]
    k_hf_cap = max(1, int(round(max_hf_frac * k)))
    if len(hf_candidates) > k_hf_cap:
        cand_scores = hf_scores[hf_candidates]
        top_local = np.argpartition(cand_scores, -k_hf_cap)[-k_hf_cap:]
        hf_idx = hf_candidates[top_local]
    else:
        hf_idx = hf_candidates

    selected = set(int(i) for i in hf_idx)

    k_cov = max(0, int(round(cov_frac * k)))
    if k_cov > 0:
        cov_idx = _select_spatial_coverage_indices(scene.grid_h, scene.grid_w, k_cov)
        for i in cov_idx:
            if len(selected) < k:
                selected.add(int(i))

    remaining = k - len(selected)
    if remaining > 0:
        sieve_scores = compute_sieve_scores(scene, scene.query_t1)
        order = np.argsort(-sieve_scores)
        for i in order:
            ii = int(i)
            if ii not in selected:
                selected.add(ii)
                if len(selected) >= k:
                    break

    sel_arr = np.array(sorted(selected), dtype=np.int32)
    f, v, w, m = _subset_state(scene, sel_arr)
    return CompressedVisualState(f, v, w, m, f, v, w, m)


def _rehydrate_turn2(
    scene: PatchGridScene,
    t1_indices: np.ndarray,
    rehydrate_frac: float = 0.08,
) -> np.ndarray:
    """Rehydrate top-Delta_k pruned visual tokens on Turn 2 using lightweight routing keys."""
    n = scene.grid_h * scene.grid_w
    t1_set = set(int(i) for i in t1_indices)
    pruned = np.array([i for i in range(n) if i not in t1_set], dtype=np.int32)
    if len(pruned) == 0:
        return t1_indices

    n_rehydrate = min(len(pruned), max(1, int(round(n * rehydrate_frac))))
    t2_scores = compute_sieve_scores(scene, scene.query_t2)
    pruned_scores = t2_scores[pruned]
    top_local = np.argpartition(pruned_scores, -n_rehydrate)[-n_rehydrate:]
    rehydrated = pruned[top_local]
    return np.sort(np.unique(np.concatenate([t1_indices, rehydrated])))


def run_reversible_kv(
    scene: PatchGridScene,
    retention_ratio: float,
    rehydrate_frac: float = 0.08,
) -> CompressedVisualState:
    """Hybrid Novel Pathway 2: Turn-1 SIEVE + Tier-2 CPU Offload + Turn-2 Rehydration."""
    n = scene.grid_h * scene.grid_w
    k = max(1, int(round(n * retention_ratio)))
    scores_t1 = compute_sieve_scores(scene, scene.query_t1)
    t1_idx = np.sort(np.argpartition(scores_t1, -k)[-k:])
    f1, v1, w1, m1 = _subset_state(scene, t1_idx)

    t2_idx = _rehydrate_turn2(scene, t1_idx, rehydrate_frac=rehydrate_frac)
    f2, v2, w2, m2 = _subset_state(scene, t2_idx)
    return CompressedVisualState(f1, v1, w1, m1, f2, v2, w2, m2)


def run_hf_reversible_hybrid(
    scene: PatchGridScene,
    retention_ratio: float,
    max_hf_frac: float = 0.25,
    cov_frac: float = 0.08,
    rehydrate_frac: float = 0.08,
) -> CompressedVisualState:
    """Combined Novel Pathway: HF-Anchor SIEVE (Turn 1) + Reversible-KV Rehydration (Turn 2)."""
    t1_state = run_hf_anchor_sieve(
        scene, retention_ratio, max_hf_frac=max_hf_frac, cov_frac=cov_frac
    )
    t1_idx = np.array([m[0] for m in t1_state.t1_members], dtype=np.int32)
    t2_idx = _rehydrate_turn2(scene, t1_idx, rehydrate_frac=rehydrate_frac)
    f2, v2, w2, m2 = _subset_state(scene, t2_idx)
    return CompressedVisualState(
        t1_state.t1_feats,
        t1_state.t1_values,
        t1_state.t1_weights,
        t1_state.t1_members,
        f2,
        v2,
        w2,
        m2,
    )


def evaluate_turn(
    scene: PatchGridScene,
    query: np.ndarray,
    needle_indices: np.ndarray,
    comp_feats: np.ndarray,
    comp_values: np.ndarray,
    comp_weights: np.ndarray,
    comp_members: List[List[int]],
    ocr_cos_threshold: float = 0.85,
) -> Dict[str, float]:
    """Compute exact attention-mass retention, output relative L2 error, and needle survival."""
    full_logits = (scene.patch_feats @ query) / scene.attn_scale
    full_probs = _softmax(full_logits)
    full_out = full_probs @ scene.patch_values

    comp_logits = (comp_feats @ query) / scene.attn_scale + np.log(np.maximum(comp_weights, 1e-8))
    comp_probs = _softmax(comp_logits)
    comp_out = comp_probs @ comp_values

    attn_rel_l2 = float(
        np.linalg.norm(comp_out - full_out) / (np.linalg.norm(full_out) + 1e-8)
    )

    n = scene.grid_h * scene.grid_w
    patch_fidelity = np.zeros(n, dtype=np.float32)
    patch_uncorrupted = np.zeros(n, dtype=bool)

    for tok_j, mem in enumerate(comp_members):
        digit_groups = {
            int(scene.ocr_digit_group[p])
            for p in mem
            if scene.ocr_digit_group[p] >= 0
        }
        has_digit_collision = len(digit_groups) > 1
        tok_feat = comp_feats[tok_j]

        for p in mem:
            cos_sim = float(np.dot(scene.patch_feats[p], tok_feat))
            cos_sim = max(0.0, min(1.0, cos_sim))
            if cos_sim > patch_fidelity[p]:
                patch_fidelity[p] = cos_sim
            is_ocr = scene.ocr_digit_group[p] >= 0
            if cos_sim >= ocr_cos_threshold and not (is_ocr and has_digit_collision):
                patch_uncorrupted[p] = True

    attn_mass_retention = float(np.sum(full_probs * patch_fidelity))
    if len(needle_indices) > 0:
        needle_survival = float(np.mean(patch_uncorrupted[needle_indices]))
    else:
        needle_survival = 1.0

    return {
        "attn_mass_retention": attn_mass_retention,
        "attn_rel_l2": attn_rel_l2,
        "needle_survival": needle_survival,
    }



def compute_naive_laplacian_score(scene: PatchGridScene) -> np.ndarray:
    """Naive 4-neighbor Laplacian contrast (vulnerable to repetitive textures/checkerboards)."""
    h, w, d = scene.grid_h, scene.grid_w, scene.d_feat
    grid = scene.patch_feats.reshape(h, w, d)
    padded = np.pad(grid, ((1, 1), (1, 1), (0, 0)), mode="edge")
    neighbor_mean = 0.25 * (
        padded[0:h, 1:w + 1]
        + padded[2:h + 2, 1:w + 1]
        + padded[1:h + 1, 0:w]
        + padded[1:h + 1, 2:w + 2]
    )
    return np.linalg.norm(grid - neighbor_mean, axis=-1).reshape(h * w).astype(np.float32)


def run_naive_laplacian_hf_sieve(
    scene: PatchGridScene,
    retention_ratio: float,
    max_hf_frac: float = 0.25,
    cov_frac: float = 0.08,
) -> CompressedVisualState:
    """Ablation dead end: naive 4-neighbor Laplacian HF anchors + SIEVE."""
    n = scene.grid_h * scene.grid_w
    k = max(1, int(round(n * retention_ratio)))
    if k >= n:
        return run_full(scene, 1.0)
    hf_scores = compute_naive_laplacian_score(scene)
    hf_thresh = float(np.mean(hf_scores) + 1.8 * np.std(hf_scores))
    hf_candidates = np.where(hf_scores >= hf_thresh)[0]
    k_hf_cap = max(1, int(round(max_hf_frac * k)))
    if len(hf_candidates) > k_hf_cap:
        cand_scores = hf_scores[hf_candidates]
        top_local = np.argpartition(cand_scores, -k_hf_cap)[-k_hf_cap:]
        hf_idx = hf_candidates[top_local]
    else:
        hf_idx = hf_candidates
    selected = set(int(i) for i in hf_idx)
    k_cov = max(0, int(round(cov_frac * k)))
    if k_cov > 0:
        for i in _select_spatial_coverage_indices(scene.grid_h, scene.grid_w, k_cov):
            if len(selected) < k:
                selected.add(int(i))
    remaining = k - len(selected)
    if remaining > 0:
        sieve_scores = compute_sieve_scores(scene, scene.query_t1)
        for i in np.argsort(-sieve_scores):
            ii = int(i)
            if ii not in selected:
                selected.add(ii)
                if len(selected) >= k:
                    break
    sel_arr = np.array(sorted(selected), dtype=np.int32)
    f, v, w, m = _subset_state(scene, sel_arr)
    return CompressedVisualState(f, v, w, m, f, v, w, m)

METHOD_REGISTRY = {
    "full": run_full,
    "fastv": run_fastv,
    "visionzip": run_visionzip,
    "sieve": run_sieve,
    "tome": run_tome,
    "naive_laplacian_hf_sieve": run_naive_laplacian_hf_sieve,
    "hf_anchor_sieve": run_hf_anchor_sieve,
    "reversible_kv_vit_reprefill": run_reversible_kv,
    "hf_reversible_hybrid": run_hf_reversible_hybrid,
}


def evaluate_method_on_scene(
    method_name: str,
    scene: PatchGridScene,
    retention_ratio: float,
) -> Dict[str, float]:
    """Run a registered pruning method on a scene and return Turn-1 & Turn-2 metrics."""
    fn = METHOD_REGISTRY[method_name]
    state = fn(scene, retention_ratio)

    t1 = evaluate_turn(
        scene,
        scene.query_t1,
        scene.t1_needle_indices,
        state.t1_feats,
        state.t1_values,
        state.t1_weights,
        state.t1_members,
    )
    t2 = evaluate_turn(
        scene,
        scene.query_t2,
        scene.t2_needle_indices,
        state.t2_feats,
        state.t2_values,
        state.t2_weights,
        state.t2_members,
    )
    return {
        "t1_attn_mass_retention": t1["attn_mass_retention"],
        "t1_attn_rel_l2": t1["attn_rel_l2"],
        "t1_needle_survival": t1["needle_survival"],
        "t2_attn_mass_retention": t2["attn_mass_retention"],
        "t2_attn_rel_l2": t2["attn_rel_l2"],
        "t2_needle_survival": t2["needle_survival"],
    }
