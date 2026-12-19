"""KV-cache eviction & quantization policies for long-context speculative decoding.

Compares:
1. FullFP16Eagle3: Exact full FP16 KV + EAGLE-3 tree drafting (ceiling, high HBM).
2. IndependentEvictionSpecDec: Draft & target evict independently -> KV mismatch -> alpha collapse.
3. NaiveH2OSpecDec: Naive H2O eviction + SpecDec (unpinned rejected tree branches pollute scores,
   no sink/needle guard, no KIVI parity guard).
4. SharedEvictSpecKV (Novel): Target-authoritative eviction log synced to draft (J=1.0) +
   shadow heavy-hitter pin for speculative verification trees + KIVI INT2/FP16 parity guard.
5. Graveyard ablations: OverEvictedSpecKV and UnguardedINT2SpecDec.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from kv_cache import LongContextWorkload, ModelHWConfig, jaccard_overlap
from spec_decoding import (
    StepLatencyBreakdown,
    TreeDraftConfig,
    compute_step_latency,
    exact_speculative_marginal,
    total_variation_distance,
)


DEFAULT_EVICT_BUDGET_PAGES: int = 64  # 4096 tokens fixed KV budget (standard H2O/Quest)


@dataclass
class PolicyEvalResult:
    """Complete evaluation metrics for a single policy on a long-context workload."""

    policy_name: str
    context_len: int
    budget_pages: int
    fp16_pages: int
    kivi_pages: int
    kv_memory_gb: float
    memory_savings_ratio: float
    fits_single_h100: bool
    jaccard_draft_target: float
    alpha: float
    exact_rej_tvd: float            # TVD(p_spec, p_target) -- MUST be ~0.0
    oracle_target_tvd: float        # TVD(p_target, p_full_fp16_oracle)
    needle_recall: float            # Fraction of planted needles retained in target KV
    sink_recall: float              # Fraction of attention sinks retained in target KV
    score_pollution_displaced: int  # Heavy hitters displaced by rejected tree branches
    parity_promoted_pages: int      # Outlier pages promoted from INT2 -> FP16 by parity guard
    latency: StepLatencyBreakdown


def _softmax(logits: np.ndarray, beta: float = 1.0) -> np.ndarray:
    scaled = beta * (logits - np.max(logits))
    ex = np.exp(scaled)
    return ex / np.sum(ex)


class ContextLogitModel:
    """Deterministic page-to-logit model for evaluating KV eviction & INT2 parity.

    Each KV page contributes a deterministic semantic feature vector v_i in R^V.
    Full-FP16 oracle logits are sum_i w_i * v_i. Evicting or quantizing pages
    perturbs target and draft logits identically to real long-context attention.
    """

    def __init__(self, workload: LongContextWorkload, num_trials: int = 24):
        self.workload = workload
        self.num_trials = num_trials
        self.vocab_size = workload.base_vocab_size
        rng = np.random.default_rng(workload.seed + 7919 + workload.context_len)

        self.page_vecs = rng.normal(
            0.0, 1.0, size=(num_trials, workload.num_pages, self.vocab_size)
        )
        self.page_vecs[:, workload.sink_pages, :] *= 3.8
        self.page_vecs[:, workload.needle_pages, :] *= 6.2
        self.page_vecs[:, workload.recent_pages, :] *= 2.2

        # Intrinsic EAGLE-3 draft logit noise (calibrated so full-FP16 alpha ~ 0.84)
        self.draft_intrinsic_noise = rng.normal(
            0.0, 0.19, size=(num_trials, self.vocab_size)
        )

        # KIVI INT2 quantization noise per page: tiny on normal pages, severe on high-kurtosis outliers
        raw_q = rng.normal(0.0, 1.0, size=(num_trials, workload.num_pages, self.vocab_size))
        scale = np.where(workload.outlier_pages, 5.2, 0.14)[None, :, None]
        self.target_int2_noise = raw_q * scale
        raw_qd = rng.normal(0.0, 1.0, size=(num_trials, workload.num_pages, self.vocab_size))
        self.draft_int2_noise = (0.35 * raw_q + 0.94 * raw_qd) * scale

        self.beta = 2.45

        all_mask = np.ones(workload.num_pages, dtype=bool)
        no_quant = np.zeros(workload.num_pages, dtype=bool)
        self.oracle_probs = self._compute_probs(all_mask, no_quant, is_draft=False)

    def _compute_probs(
        self,
        keep_mask: np.ndarray,
        quant_mask: np.ndarray,
        is_draft: bool,
    ) -> np.ndarray:
        """Compute next-token distributions across all trials for given KV state."""
        w = self.workload.target_importance
        w_kept = np.where(keep_mask, w, 0.0)
        total_w = float(np.sum(w_kept))
        if total_w <= 1e-12:
            return np.full(
                (self.num_trials, self.vocab_size), 1.0 / self.vocab_size, dtype=np.float64
            )
        w_norm = w_kept / total_w

        logits = np.tensordot(self.page_vecs, w_norm, axes=([1], [0]))

        eff_q = keep_mask & quant_mask
        if np.any(eff_q):
            q_weights = np.where(eff_q, w_norm, 0.0)
            q_noise = self.draft_int2_noise if is_draft else self.target_int2_noise
            logits = logits + np.tensordot(q_noise, q_weights, axes=([1], [0]))

        if is_draft:
            logits = logits + self.draft_intrinsic_noise

        probs = np.empty_like(logits)
        for t in range(self.num_trials):
            probs[t] = _softmax(logits[t], beta=self.beta)
        return probs

    def evaluate_kv_pair(
        self,
        target_keep: np.ndarray,
        target_quant: np.ndarray,
        draft_keep: np.ndarray,
        draft_quant: np.ndarray,
    ) -> Tuple[float, float, float]:
        """Evaluate mean (alpha, max_exact_rej_tvd, mean_oracle_target_tvd)."""
        p_target = self._compute_probs(target_keep, target_quant, is_draft=False)
        q_draft = self._compute_probs(draft_keep, draft_quant, is_draft=True)

        alphas = []
        rej_tvds = []
        oracle_tvds = []
        for t in range(self.num_trials):
            _, alpha_t, rej_tvd_t = exact_speculative_marginal(p_target[t], q_draft[t])
            alphas.append(alpha_t)
            rej_tvds.append(rej_tvd_t)
            oracle_tvds.append(total_variation_distance(p_target[t], self.oracle_probs[t]))

        return (
            float(np.mean(alphas)),
            float(np.max(rej_tvds)),
            float(np.mean(oracle_tvds)),
        )


def _select_top_k_mask(scores: np.ndarray, k: int, pinned: Optional[np.ndarray] = None) -> np.ndarray:
    """Select exactly min(k, len(scores)) pages, prioritizing pinned pages first."""
    n = len(scores)
    k = max(0, min(k, n))
    mask = np.zeros(n, dtype=bool)
    if k == 0:
        return mask

    if pinned is not None:
        pin_idx = np.flatnonzero(pinned)
        if len(pin_idx) >= k:
            order = pin_idx[np.argsort(-scores[pin_idx], kind="mergesort")]
            mask[order[:k]] = True
            return mask
        mask[pin_idx] = True
        rem = k - len(pin_idx)
        avail = np.flatnonzero(~mask)
        order = avail[np.argsort(-scores[avail], kind="mergesort")]
        mask[order[:rem]] = True
        return mask

    order = np.argsort(-scores, kind="mergesort")
    mask[order[:k]] = True
    return mask


def _simulate_naive_h2o_pollution(
    workload: LongContextWorkload,
    budget_pages: int,
    decode_steps: int = 64,
    tree_nodes: int = 64,
    rejected_ratio: float = 0.72,
) -> Tuple[np.ndarray, int]:
    """Simulate cumulative H2O score pollution from unpinned rejected tree branches."""
    rng = np.random.default_rng(workload.seed + 31337 + workload.context_len)
    scores = workload.target_importance.copy() * 40.0

    distractor_pool = np.flatnonzero(
        ~(workload.sink_pages | workload.needle_pages | workload.recent_pages)
    )
    n_dist = min(len(distractor_pool), max(budget_pages, 32))
    hot_distractors = rng.choice(distractor_pool, size=n_dist, replace=False)

    for _ in range(decode_steps):
        scores[workload.sink_pages] += 0.25 / workload.num_sink_pages
        scores[workload.recent_pages] += 0.35 / workload.num_recent_pages
        rejected_mass = tree_nodes * rejected_ratio * 0.22
        hits_per_step = min(max(16, budget_pages // 3), n_dist)
        per_step_hits = rng.choice(hot_distractors, size=hits_per_step, replace=False)
        scores[per_step_hits] += rejected_mass / hits_per_step

    naive_mask = _select_top_k_mask(scores, budget_pages, pinned=workload.recent_pages)
    clean_mask = _select_top_k_mask(
        workload.target_importance, budget_pages, pinned=workload.recent_pages
    )
    displaced = int(np.sum(clean_mask & ~naive_mask))
    return naive_mask, displaced


def _build_result(
    policy_name: str,
    hw: ModelHWConfig,
    tree: TreeDraftConfig,
    workload: LongContextWorkload,
    logit_model: ContextLogitModel,
    target_keep: np.ndarray,
    target_quant: np.ndarray,
    draft_keep: np.ndarray,
    draft_quant: np.ndarray,
    has_eviction_sync: bool,
    score_pollution_displaced: int = 0,
    parity_promoted_pages: int = 0,
) -> PolicyEvalResult:
    alpha, exact_rej_tvd, oracle_tvd = logit_model.evaluate_kv_pair(
        target_keep, target_quant, draft_keep, draft_quant
    )
    jaccard = jaccard_overlap(draft_keep, target_keep)

    kivi_pages = int(np.sum(target_keep & target_quant))
    fp16_pages = int(np.sum(target_keep & ~target_quant))
    budget_pages = fp16_pages + kivi_pages

    fp16_tokens = fp16_pages * workload.page_size
    kivi_tokens = kivi_pages * workload.page_size
    target_kv_gb = hw.kv_memory_gb(fp16_tokens, kivi_tokens)

    d_kivi_pages = int(np.sum(draft_keep & draft_quant))
    d_fp16_pages = int(np.sum(draft_keep & ~draft_quant))
    draft_kv_gb = hw.kv_memory_gb(
        d_fp16_pages * workload.page_size, d_kivi_pages * workload.page_size
    )

    savings = hw.memory_savings_ratio(workload.context_len, fp16_tokens, kivi_tokens)
    fits_h100 = (hw.target_weights_gb + hw.draft_weights_gb + target_kv_gb) <= hw.hbm_capacity_gb

    needle_recall = (
        float(np.sum(target_keep & workload.needle_pages)) / max(1, workload.num_needle_pages)
    )
    sink_recall = (
        float(np.sum(target_keep & workload.sink_pages)) / max(1, workload.num_sink_pages)
    )

    lat = compute_step_latency(
        hw=hw,
        tree=tree,
        context_len=workload.context_len,
        target_kv_gb=target_kv_gb,
        draft_kv_gb=draft_kv_gb,
        alpha=alpha,
        has_eviction_sync=has_eviction_sync,
    )

    return PolicyEvalResult(
        policy_name=policy_name,
        context_len=workload.context_len,
        budget_pages=budget_pages,
        fp16_pages=fp16_pages,
        kivi_pages=kivi_pages,
        kv_memory_gb=target_kv_gb,
        memory_savings_ratio=savings,
        fits_single_h100=fits_h100,
        jaccard_draft_target=jaccard,
        alpha=alpha,
        exact_rej_tvd=exact_rej_tvd,
        oracle_target_tvd=oracle_tvd,
        needle_recall=needle_recall,
        sink_recall=sink_recall,
        score_pollution_displaced=score_pollution_displaced,
        parity_promoted_pages=parity_promoted_pages,
        latency=lat,
    )


def evaluate_full_fp16_eagle3(
    hw: ModelHWConfig,
    tree: TreeDraftConfig,
    workload: LongContextWorkload,
    logit_model: ContextLogitModel,
) -> PolicyEvalResult:
    """(1) Exact ceiling: Full FP16 KV cache + EAGLE-3 tree drafting."""
    all_pages = np.ones(workload.num_pages, dtype=bool)
    no_quant = np.zeros(workload.num_pages, dtype=bool)
    return _build_result(
        policy_name="Full-FP16 + EAGLE-3",
        hw=hw,
        tree=tree,
        workload=workload,
        logit_model=logit_model,
        target_keep=all_pages,
        target_quant=no_quant,
        draft_keep=all_pages,
        draft_quant=no_quant,
        has_eviction_sync=False,
    )


def evaluate_independent_eviction(
    hw: ModelHWConfig,
    tree: TreeDraftConfig,
    workload: LongContextWorkload,
    logit_model: ContextLogitModel,
    budget_pages: int = DEFAULT_EVICT_BUDGET_PAGES,
) -> PolicyEvalResult:
    """(2) Independent eviction: draft & target evict separately -> acceptance collapse."""
    b_pages = min(workload.num_pages, max(workload.min_critical_pages + 4, budget_pages))
    target_keep = _select_top_k_mask(
        workload.target_importance, b_pages, pinned=workload.recent_pages
    )
    draft_keep = _select_top_k_mask(
        workload.draft_importance, b_pages, pinned=workload.recent_pages
    )
    no_quant = np.zeros(workload.num_pages, dtype=bool)
    return _build_result(
        policy_name="Independent Eviction + SpecDec",
        hw=hw,
        tree=tree,
        workload=workload,
        logit_model=logit_model,
        target_keep=target_keep,
        target_quant=no_quant,
        draft_keep=draft_keep,
        draft_quant=no_quant,
        has_eviction_sync=False,
    )


def evaluate_naive_h2o_specdec(
    hw: ModelHWConfig,
    tree: TreeDraftConfig,
    workload: LongContextWorkload,
    logit_model: ContextLogitModel,
    budget_pages: int = DEFAULT_EVICT_BUDGET_PAGES,
    decode_steps: int = 64,
) -> PolicyEvalResult:
    """(3) Naive H2O eviction + SpecDec (unpinned rejected tree branches pollute H2O)."""
    b_pages = min(workload.num_pages, max(workload.min_critical_pages + 4, budget_pages))
    target_keep, displaced = _simulate_naive_h2o_pollution(
        workload, b_pages, decode_steps=decode_steps, tree_nodes=tree.tree_nodes
    )
    lagged_scores = 0.30 * workload.target_importance + 0.70 * workload.draft_importance
    draft_keep = _select_top_k_mask(
        lagged_scores, b_pages, pinned=workload.recent_pages
    )
    no_quant = np.zeros(workload.num_pages, dtype=bool)
    return _build_result(
        policy_name="Naive H2O + SpecDec",
        hw=hw,
        tree=tree,
        workload=workload,
        logit_model=logit_model,
        target_keep=target_keep,
        target_quant=no_quant,
        draft_keep=draft_keep,
        draft_quant=no_quant,
        has_eviction_sync=False,
        score_pollution_displaced=displaced,
    )


def evaluate_shared_evict_speckv(
    hw: ModelHWConfig,
    tree: TreeDraftConfig,
    workload: LongContextWorkload,
    logit_model: ContextLogitModel,
    budget_pages: int = DEFAULT_EVICT_BUDGET_PAGES,
    tau_parity: float = 0.030,
    budget_pages_override: Optional[int] = None,
) -> PolicyEvalResult:
    """(4) Novel SharedEvict-SpecKV:
    - Exact target-authoritative eviction log synced to draft (J = 1.0, S_d == S_t).
    - Shadow heavy-hitter pin for speculative verification trees (zero rejected-branch
      score pollution; explicit pinning of sinks + recent + clean heavy-hitters/needles).
    - KIVI INT2/FP16 parity guard: cold heavy-hitters compressed to KIVI INT2 (3 bits/elem),
      while sinks + recent + parity-flagged outlier pages are kept/promoted to FP16 so
      quantization logit TVD stays <= tau_parity.
    """
    if budget_pages_override is not None:
        b_pages = max(1, min(workload.num_pages, budget_pages_override))
    else:
        b_pages = min(workload.num_pages, max(workload.min_critical_pages + 8, budget_pages))

    pinned = workload.sink_pages | workload.recent_pages
    target_keep = _select_top_k_mask(
        workload.target_importance, b_pages, pinned=pinned
    )
    draft_keep = target_keep.copy()

    # KIVI INT2/FP16 Parity Guard
    target_quant = target_keep & ~pinned
    candidate_outliers = target_quant & workload.outlier_pages
    promoted_count = 0
    if np.any(candidate_outliers):
        no_q = np.zeros(workload.num_pages, dtype=bool)
        p_fp16_sub = logit_model._compute_probs(target_keep, no_q, is_draft=False)
        outlier_idx = np.flatnonzero(candidate_outliers)
        outlier_idx = outlier_idx[
            np.argsort(-workload.target_importance[outlier_idx], kind="mergesort")
        ]

        p_curr = logit_model._compute_probs(target_keep, target_quant, is_draft=False)
        curr_tvd = float(
            np.mean([
                total_variation_distance(p_curr[t], p_fp16_sub[t])
                for t in range(logit_model.num_trials)
            ])
        )
        if curr_tvd > tau_parity:
            for idx in outlier_idx:
                target_quant[idx] = False
                promoted_count += 1
                if promoted_count % 2 == 0 or promoted_count == len(outlier_idx):
                    p_curr = logit_model._compute_probs(target_keep, target_quant, is_draft=False)
                    curr_tvd = float(
                        np.mean([
                            total_variation_distance(p_curr[t], p_fp16_sub[t])
                            for t in range(logit_model.num_trials)
                        ])
                    )
                    if curr_tvd <= tau_parity:
                        break

    draft_quant = target_quant.copy()

    return _build_result(
        policy_name="SharedEvict-SpecKV (Novel)",
        hw=hw,
        tree=tree,
        workload=workload,
        logit_model=logit_model,
        target_keep=target_keep,
        target_quant=target_quant,
        draft_keep=draft_keep,
        draft_quant=draft_quant,
        has_eviction_sync=True,
        score_pollution_displaced=0,
        parity_promoted_pages=promoted_count,
    )


def evaluate_unguarded_int2_specdec(
    hw: ModelHWConfig,
    tree: TreeDraftConfig,
    workload: LongContextWorkload,
    logit_model: ContextLogitModel,
    budget_pages: int = DEFAULT_EVICT_BUDGET_PAGES,
) -> PolicyEvalResult:
    """Graveyard ablation: Shared eviction with unguarded INT2 KIVI on ALL pages (no FP16 parity guard)."""
    b_pages = min(workload.num_pages, max(workload.min_critical_pages + 8, budget_pages))
    pinned = workload.sink_pages | workload.recent_pages
    target_keep = _select_top_k_mask(
        workload.target_importance, b_pages, pinned=pinned
    )
    draft_keep = target_keep.copy()
    target_quant = target_keep.copy()
    draft_quant = draft_keep.copy()

    return _build_result(
        policy_name="Unguarded INT2 KIVI + SpecDec",
        hw=hw,
        tree=tree,
        workload=workload,
        logit_model=logit_model,
        target_keep=target_keep,
        target_quant=target_quant,
        draft_keep=draft_keep,
        draft_quant=draft_quant,
        has_eviction_sync=True,
        score_pollution_displaced=0,
        parity_promoted_pages=0,
    )
