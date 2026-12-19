"""
Simulator for `omni-modal-early-fusion-routing/`.

Models unified early-fusion Omni-MoE routing (Text, Image, Audio, Video) with:
  - Novel Algorithm 1 (`ModSinkhorn-MoE`): Modality-Stratified Sinkhorn-Equilibrium Routing
    with per-modality capacity floors, eliminating minority-modality token drops and
    expert starvation while preserving cross-modal shared expert capacity.
  - Novel Algorithm 2 (`InfoBudget-Omni`): Information-Density Adaptive Token-Budget
    Allocation under a fixed FLOPs budget, bypassing redundant static visual tokens
    while preserving full Top-2 expert compute for dense Text/Audio and high-novelty
    Image/Video tokens.
  - Falsified Dead Ends:
      F1 (`Global-TopK-Unconstrained`): Standard global Top-2 MoE with fixed per-expert
         capacity buffer; high-volume Video/Image tokens flood experts and drop Text/Audio.
      F2 (`Hard-Modality-Siloed-MoE`): Disjoint static expert partitions per modality;
         zero cross-modal fusion and massive idle-expert waste under skewed batches.
      F3 (`Uniform-Random-Token-Pruning`): Uniform 50% random token dropping regardless
         of modality or novelty; destroys high-density Text/Audio semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


MODALITIES = ("text", "audio", "image", "video")
# Typical early-fusion Omni batch proportions: 88% visual (64% video, 24% image), 12% text+audio
DEFAULT_MODALITY_COUNTS = {"text": 64, "audio": 64, "image": 256, "video": 640}  # Total = 1024
# Semantic information density per token (higher for text/audio than raw video patches)
SEMANTIC_WEIGHT = {"text": 6.0, "audio": 4.0, "image": 1.2, "video": 0.6}


@dataclass(frozen=True)
class RoutingResult:
    policy: str
    minority_drop_rate: float        # Fraction of Text+Audio tokens dropped due to capacity overflow
    overall_drop_rate: float         # Fraction of all tokens dropped
    expert_load_cv: float            # Coefficient of variation (std/mean) of expert token loads
    cross_modal_fusion_score: float  # Fraction of experts actively co-serving >=2 modalities (0..1)
    effective_flops_ratio: float     # Relative MoE FFN FLOPs vs full Top-2 dense routing (<= 1.0)
    semantic_loss: float             # Weighted semantic reconstruction / routing loss (lower is better)


def sinkhorn_balanced_assignment(
    affinity: np.ndarray,
    col_targets: np.ndarray,
    n_iters: int = 25,
    temp: float = 0.25,
) -> np.ndarray:
    """
    Exact Sinkhorn-Knopp matrix scaling on log-affinities so each row sums to 1
    and each column sums to `col_targets[e]` (sum(col_targets) == n_tokens).
    Returns a doubly-scaled transport plan P of shape (n_tokens, n_experts).
    """
    n_tokens, n_experts = affinity.shape
    assert np.isclose(col_targets.sum(), float(n_tokens), atol=1e-9), "Column targets must sum to n_tokens"
    shifted = (affinity - affinity.max(axis=1, keepdims=True)) / max(temp, 1e-6)
    K = np.exp(np.clip(shifted, -40.0, 0.0)) + 1e-12
    u = np.ones(n_tokens, dtype=np.float64)
    v = np.ones(n_experts, dtype=np.float64)
    for _ in range(n_iters):
        Kv = K @ v
        u = 1.0 / np.maximum(Kv, 1e-15)
        Ktu = K.T @ u
        v = col_targets / np.maximum(Ktu, 1e-15)
    P = (u[:, None] * K) * v[None, :]
    return P


def verify_sinkhorn_marginal_parity(n_tokens: int = 128, n_experts: int = 8, seed: int = 42) -> Dict[str, float]:
    """Verify exact marginal conservation of Sinkhorn-Knopp scaling in FP64."""
    rng = np.random.default_rng(seed)
    affinity = rng.normal(0.0, 1.0, size=(n_tokens, n_experts))
    col_targets = np.full(n_experts, n_tokens / n_experts, dtype=np.float64)
    P = sinkhorn_balanced_assignment(affinity, col_targets, n_iters=60, temp=0.5)
    row_err = float(np.max(np.abs(P.sum(axis=1) - 1.0)))
    col_err = float(np.max(np.abs(P.sum(axis=0) - col_targets)))
    mass_err = float(abs(P.sum() - float(n_tokens)))
    return {
        "max_row_err": row_err,
        "max_col_err": col_err,
        "total_mass_err": mass_err,
    }


def _generate_omni_batch(
    rng: np.random.Generator,
    n_experts: int = 16,
    counts: Dict[str, int] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a realistic early-fusion Omni batch:
      - mod_ids: (N,) int in {0:text, 1:audio, 2:image, 3:video}
      - logits: (N, E) router logits with realistic visual dominance bias
      - novelty: (N,) in (0, 1], high for text/audio, bimodal (mostly static background) for video/image
      - token_weights: (N,) semantic importance weight
    """
    counts = counts or DEFAULT_MODALITY_COUNTS
    mod_list, logit_list, nov_list, wt_list = [], [], [], []

    # Shared cross-modal preference structure + realistic modality skew toward hot experts (0..3)
    hot_bias = np.zeros(n_experts, dtype=np.float64)
    hot_bias[:4] = 1.85  # Early-fusion collapse attractor

    for m_idx, mod in enumerate(MODALITIES):
        n_m = counts[mod]
        mod_list.append(np.full(n_m, m_idx, dtype=np.int64))
        base = rng.normal(0.0, 0.7, size=(n_m, n_experts))
        # Visual tokens have strong attraction to hot experts 0..3 and higher norm
        if mod in ("video", "image"):
            base += hot_bias[None, :] * (1.2 if mod == "video" else 0.9)
            # 70% of video patches and 45% of image patches are low-novelty static background
            bg_prob = 0.70 if mod == "video" else 0.45
            is_bg = rng.random(n_m) < bg_prob
            nov = np.where(is_bg, rng.uniform(0.03, 0.14, size=n_m), rng.uniform(0.65, 1.0, size=n_m))
        else:
            # Text and audio also prefer shared semantic experts 0..3 plus specialist experts
            base += hot_bias[None, :] * 0.65
            base[:, 4 + 2 * m_idx : 6 + 2 * m_idx] += 0.55
            nov = rng.uniform(0.75, 1.0, size=n_m)

        logit_list.append(base)
        nov_list.append(nov)
        wt_list.append(np.full(n_m, SEMANTIC_WEIGHT[mod], dtype=np.float64) * nov)

    mod_ids = np.concatenate(mod_list)
    logits = np.vstack(logit_list)
    novelty = np.concatenate(nov_list)
    token_weights = np.concatenate(wt_list)
    return mod_ids, logits, novelty, token_weights


def _compute_metrics(
    policy: str,
    mod_ids: np.ndarray,
    logits: np.ndarray,
    novelty: np.ndarray,
    token_weights: np.ndarray,
    assigned_experts: List[List[int]],
    n_experts: int,
    bypass_mask: np.ndarray,
) -> RoutingResult:
    """Evaluate drop rate, load CV, cross-modal fusion, FLOPs ratio, and semantic loss."""
    n_tokens = len(mod_ids)
    expert_loads = np.zeros(n_experts, dtype=np.float64)
    expert_mods = [set() for _ in range(n_experts)]

    dropped = np.zeros(n_tokens, dtype=bool)
    routing_quality = np.zeros(n_tokens, dtype=np.float64)
    max_logits = np.max(logits, axis=1)
    min_logits = np.min(logits, axis=1)
    span = np.maximum(max_logits - min_logits, 1e-6)

    active_assignments = 0
    for i in range(n_tokens):
        exps = assigned_experts[i]
        if bypass_mask[i]:
            # Lightweight identity/residual skip path: low error on low-novelty tokens, high on high-novelty
            routing_quality[i] = max(0.0, 1.0 - 1.15 * novelty[i])
            continue
        if len(exps) == 0:
            dropped[i] = True
            routing_quality[i] = 0.0
        else:
            active_assignments += len(exps)
            for e in exps:
                expert_loads[e] += 1.0
                expert_mods[e].add(int(mod_ids[i]))
            # Normalized affinity quality of assigned experts
            chosen_score = float(np.mean(logits[i, exps]))
            routing_quality[i] = float(np.clip((chosen_score - min_logits[i]) / span[i], 0.0, 1.0))

    minority_mask = (mod_ids == 0) | (mod_ids == 1)  # text or audio
    minority_drop_rate = float(np.mean(dropped[minority_mask]))
    overall_drop_rate = float(np.mean(dropped))

    mean_load = float(np.mean(expert_loads))
    load_cv = float(np.std(expert_loads) / max(mean_load, 1e-9))

    # Cross-modal fusion: fraction of experts serving >= 2 distinct modalities
    co_serving = sum(1 for s in expert_mods if len(s) >= 2)
    cross_modal_fusion = float(co_serving / n_experts)

    # FLOPs ratio relative to full Top-2 routing (2 * n_tokens expert invocations)
    # Bypass tokens incur 0.05x cost (lightweight linear residual gate)
    bypass_cost = 0.05 * float(np.sum(bypass_mask))
    effective_flops_ratio = float((active_assignments + bypass_cost) / (2.0 * n_tokens))

    # Semantic loss: weighted sum of (1 - routing_quality) plus cross-modal alignment penalty if fusion == 0
    alignment_penalty = 0.38 * (1.0 - cross_modal_fusion)
    per_tok_err = np.where(dropped, 1.35, 1.0 - routing_quality)
    semantic_loss = float(np.sum(token_weights * per_tok_err) / np.sum(token_weights) + alignment_penalty)

    return RoutingResult(
        policy=policy,
        minority_drop_rate=minority_drop_rate,
        overall_drop_rate=overall_drop_rate,
        expert_load_cv=load_cv,
        cross_modal_fusion_score=cross_modal_fusion,
        effective_flops_ratio=effective_flops_ratio,
        semantic_loss=semantic_loss,
    )


def run_global_topk_f1(
    mod_ids: np.ndarray,
    logits: np.ndarray,
    novelty: np.ndarray,
    token_weights: np.ndarray,
    n_experts: int = 16,
    capacity_factor: float = 1.0,
) -> RoutingResult:
    """F1 Dead End: Standard global Top-2 MoE with fixed per-expert capacity buffer."""
    n_tokens = len(mod_ids)
    cap = int(np.ceil(capacity_factor * (2.0 * n_tokens / n_experts)))
    used = np.zeros(n_experts, dtype=np.int64)
    assigned: List[List[int]] = [[] for _ in range(n_tokens)]

    # Process tokens in sequence order where video/image frames precede interleaved audio/text queries
    order = np.argsort(-mod_ids, kind="stable")  # video (3), image (2), audio (1), text (0)
    top2 = np.argsort(-logits, axis=1)[:, :2]
    for i in order:
        chosen = []
        for e in top2[i]:
            if used[e] < cap:
                used[e] += 1
                chosen.append(int(e))
        assigned[i] = chosen

    return _compute_metrics(
        "f1_global_topk", mod_ids, logits, novelty, token_weights,
        assigned, n_experts, np.zeros(n_tokens, dtype=bool),
    )


def run_hard_siloed_f2(
    mod_ids: np.ndarray,
    logits: np.ndarray,
    novelty: np.ndarray,
    token_weights: np.ndarray,
    n_experts: int = 16,
) -> RoutingResult:
    """F2 Dead End: Static disjoint expert silos (4 experts per modality, zero cross-modal sharing)."""
    n_tokens = len(mod_ids)
    per_mod = n_experts // 4
    assigned: List[List[int]] = [[] for _ in range(n_tokens)]
    for i in range(n_tokens):
        m = int(mod_ids[i])
        lo, hi = m * per_mod, (m + 1) * per_mod
        local_top2 = lo + np.argsort(-logits[i, lo:hi])[:2]
        assigned[i] = [int(e) for e in local_top2]

    return _compute_metrics(
        "f2_hard_siloed", mod_ids, logits, novelty, token_weights,
        assigned, n_experts, np.zeros(n_tokens, dtype=bool),
    )


def run_uniform_random_prune_f3(
    mod_ids: np.ndarray,
    logits: np.ndarray,
    novelty: np.ndarray,
    token_weights: np.ndarray,
    rng: np.random.Generator,
    n_experts: int = 16,
    keep_ratio: float = 0.50,
) -> RoutingResult:
    """F3 Dead End: Uniform 50% random token pruning across all modalities."""
    n_tokens = len(mod_ids)
    keep = rng.random(n_tokens) < keep_ratio
    assigned: List[List[int]] = [[] for _ in range(n_tokens)]
    top2 = np.argsort(-logits, axis=1)[:, :2]
    for i in range(n_tokens):
        if keep[i]:
            assigned[i] = [int(e) for e in top2[i]]
    return _compute_metrics(
        "f3_uniform_random_prune", mod_ids, logits, novelty, token_weights,
        assigned, n_experts, np.zeros(n_tokens, dtype=bool),
    )


def run_mod_sinkhorn_algo1(
    mod_ids: np.ndarray,
    logits: np.ndarray,
    novelty: np.ndarray,
    token_weights: np.ndarray,
    n_experts: int = 16,
) -> RoutingResult:
    """
    Novel Algorithm 1 (`ModSinkhorn-MoE`):
    Per-modality Sinkhorn-Knopp balanced routing with modality-stratified capacity floors.
    Guarantees 0% token drops for all modalities, near-zero load CV, and 100% cross-modal
    expert co-utilization.
    """
    n_tokens = len(mod_ids)
    assigned: List[List[int]] = [[] for _ in range(n_tokens)]

    for m_idx in range(4):
        idxs = np.where(mod_ids == m_idx)[0]
        n_m = len(idxs)
        if n_m == 0:
            continue
        col_targets = np.full(n_experts, n_m / n_experts, dtype=np.float64)
        P = sinkhorn_balanced_assignment(logits[idxs], col_targets, n_iters=30, temp=0.35)
        # Round doubly-stochastic transport plan to Top-2 assignments per token respecting exact per-modality cap
        cap_m = int(np.ceil(2.0 * n_m / n_experts))
        used_m = np.zeros(n_experts, dtype=np.int64)
        # Assign highest-confidence tokens first
        order = np.argsort(-np.max(P, axis=1))
        for local_i in order:
            global_i = int(idxs[local_i])
            ranked = np.argsort(-P[local_i])
            chosen = []
            for e in ranked:
                if used_m[e] < cap_m:
                    used_m[e] += 1
                    chosen.append(int(e))
                    if len(chosen) == 2:
                        break
            assigned[global_i] = chosen

    return _compute_metrics(
        "algo1_mod_sinkhorn", mod_ids, logits, novelty, token_weights,
        assigned, n_experts, np.zeros(n_tokens, dtype=bool),
    )


def run_infobudget_omni_algo2(
    mod_ids: np.ndarray,
    logits: np.ndarray,
    novelty: np.ndarray,
    token_weights: np.ndarray,
    n_experts: int = 16,
    novelty_threshold: float = 0.20,
) -> RoutingResult:
    """
    Novel Algorithm 2 (`InfoBudget-Omni`):
    Information-density adaptive token-budget allocator combined with ModSinkhorn routing.
    Bypasses redundant low-novelty static visual patches (novelty < threshold) via a 0.05x
    residual gate while preserving full balanced Top-2 routing for all Text/Audio and
    high-novelty Image/Video tokens.
    """
    n_tokens = len(mod_ids)
    is_visual = (mod_ids == 2) | (mod_ids == 3)
    bypass_mask = is_visual & (novelty < novelty_threshold)

    assigned: List[List[int]] = [[] for _ in range(n_tokens)]
    for m_idx in range(4):
        idxs = np.where((mod_ids == m_idx) & (~bypass_mask))[0]
        n_m = len(idxs)
        if n_m == 0:
            continue
        col_targets = np.full(n_experts, n_m / n_experts, dtype=np.float64)
        P = sinkhorn_balanced_assignment(logits[idxs], col_targets, n_iters=30, temp=0.35)
        cap_m = int(np.ceil(2.0 * n_m / n_experts))
        used_m = np.zeros(n_experts, dtype=np.int64)
        order = np.argsort(-np.max(P, axis=1))
        for local_i in order:
            global_i = int(idxs[local_i])
            ranked = np.argsort(-P[local_i])
            chosen = []
            for e in ranked:
                if used_m[e] < cap_m:
                    used_m[e] += 1
                    chosen.append(int(e))
                    if len(chosen) == 2:
                        break
            assigned[global_i] = chosen

    return _compute_metrics(
        "algo2_infobudget_omni", mod_ids, logits, novelty, token_weights,
        assigned, n_experts, bypass_mask,
    )


def run_all_policies(n_batches: int = 8, n_experts: int = 16, seed: int = 2026) -> Dict[str, RoutingResult]:
    """Run all 5 policies deterministically across `n_batches` Omni early-fusion batches and average metrics."""
    rng = np.random.default_rng(seed)
    accum: Dict[str, List[RoutingResult]] = {
        "algo1_mod_sinkhorn": [],
        "algo2_infobudget_omni": [],
        "f1_global_topk": [],
        "f2_hard_siloed": [],
        "f3_uniform_random_prune": [],
    }
    for _ in range(n_batches):
        mod_ids, logits, novelty, token_weights = _generate_omni_batch(rng, n_experts=n_experts)
        accum["algo1_mod_sinkhorn"].append(run_mod_sinkhorn_algo1(mod_ids, logits, novelty, token_weights, n_experts))
        accum["algo2_infobudget_omni"].append(run_infobudget_omni_algo2(mod_ids, logits, novelty, token_weights, n_experts))
        accum["f1_global_topk"].append(run_global_topk_f1(mod_ids, logits, novelty, token_weights, n_experts))
        accum["f2_hard_siloed"].append(run_hard_siloed_f2(mod_ids, logits, novelty, token_weights, n_experts))
        accum["f3_uniform_random_prune"].append(
            run_uniform_random_prune_f3(mod_ids, logits, novelty, token_weights, rng, n_experts)
        )

    out: Dict[str, RoutingResult] = {}
    for k, lst in accum.items():
        out[k] = RoutingResult(
            policy=k,
            minority_drop_rate=float(np.mean([r.minority_drop_rate for r in lst])),
            overall_drop_rate=float(np.mean([r.overall_drop_rate for r in lst])),
            expert_load_cv=float(np.mean([r.expert_load_cv for r in lst])),
            cross_modal_fusion_score=float(np.mean([r.cross_modal_fusion_score for r in lst])),
            effective_flops_ratio=float(np.mean([r.effective_flops_ratio for r in lst])),
            semantic_loss=float(np.mean([r.semantic_loss for r in lst])),
        )
    return out
