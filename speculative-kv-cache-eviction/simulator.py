"""Deterministic benchmark runner and graveyard breaks_at threshold sweeps
for `speculative-kv-cache-eviction`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

from kv_cache import (
    ModelHWConfig,
    generate_long_context_workload,
    jaccard_overlap,
)
from spec_decoding import TreeDraftConfig, compute_step_latency
from eviction_policies import (
    DEFAULT_EVICT_BUDGET_PAGES,
    ContextLogitModel,
    PolicyEvalResult,
    _select_top_k_mask,
    evaluate_full_fp16_eagle3,
    evaluate_independent_eviction,
    evaluate_naive_h2o_specdec,
    evaluate_shared_evict_speckv,
    evaluate_unguarded_int2_specdec,
)

CONTEXT_LENGTHS: Tuple[int, ...] = (16384, 32768, 65536, 131072, 262144)


@dataclass
class GraveyardThresholdSummary:
    """Exact empirical `breaks_at` thresholds for the 4 graveyard failure modes."""

    # G1: Independent draft/target eviction divergence
    indep_breaks_at_jaccard: float
    indep_alpha_at_break: float
    indep_alpha_star: float
    indep_speedup_at_break: float
    indep_64k_jaccard: float
    indep_64k_alpha: float
    indep_64k_speedup_same_kv: float

    # G2: Over-eviction below critical sink + needle + recent budget
    critical_pages: int
    critical_tokens: int
    over_evict_breaks_at_pages: int
    over_evict_breaks_at_tokens: int
    over_evict_needle_recall_at_break: float
    over_evict_oracle_tvd_at_break: float
    safe_budget_needle_recall: float

    # G3: Acceptance-rate speedup inversion (unguarded INT2 KIVI / low alpha)
    unguarded_int2_64k_alpha: float
    unguarded_int2_64k_alpha_star: float
    unguarded_int2_64k_speedup_same_kv: float
    unguarded_int2_256k_alpha: float
    unguarded_int2_256k_speedup_same_kv: float
    inversion_breaks_at_alpha: float

    # G4: Naive H2O rejected-branch score pollution
    naive_h2o_64k_displaced: int
    naive_h2o_64k_needle_recall: float
    naive_h2o_64k_alpha: float
    pollution_breaks_at_steps: int


def run_context_sweep(
    context_lengths: Tuple[int, ...] = CONTEXT_LENGTHS,
    seed: int = 42,
    num_trials: int = 24,
) -> Dict[int, Dict[str, PolicyEvalResult]]:
    """Run all 5 policies across 16K..256K context lengths deterministically."""
    hw = ModelHWConfig()
    tree = TreeDraftConfig()
    results: Dict[int, Dict[str, PolicyEvalResult]] = {}

    for ctx in context_lengths:
        wl = generate_long_context_workload(context_len=ctx, seed=seed)
        lm = ContextLogitModel(wl, num_trials=num_trials)
        results[ctx] = {
            "full_fp16": evaluate_full_fp16_eagle3(hw, tree, wl, lm),
            "independent": evaluate_independent_eviction(hw, tree, wl, lm),
            "naive_h2o": evaluate_naive_h2o_specdec(hw, tree, wl, lm),
            "shared_evict": evaluate_shared_evict_speckv(hw, tree, wl, lm),
            "unguarded_int2": evaluate_unguarded_int2_specdec(hw, tree, wl, lm),
        }
    return results


def run_graveyard_sweeps(seed: int = 42, num_trials: int = 24) -> GraveyardThresholdSummary:
    """Measure exact `breaks_at` thresholds for all 4 graveyard failure modes."""
    hw = ModelHWConfig()
    tree = TreeDraftConfig()

    wl64 = generate_long_context_workload(context_len=65536, seed=seed)
    lm64 = ContextLogitModel(wl64, num_trials=num_trials)

    # --- G1: Independent Draft/Target Eviction Divergence vs Jaccard overlap ---
    indep_64k = evaluate_independent_eviction(hw, tree, wl64, lm64)
    budget_pages = DEFAULT_EVICT_BUDGET_PAGES
    target_keep = _select_top_k_mask(
        wl64.target_importance, budget_pages, pinned=wl64.recent_pages
    )
    no_q = np.zeros(wl64.num_pages, dtype=bool)
    kv_gb = hw.kv_memory_gb(budget_pages * wl64.page_size, 0)

    breaks_j = 1.0
    breaks_alpha = 1.0
    breaks_alpha_star = 0.0
    breaks_speedup = 1.0

    for noise_lvl in np.linspace(0.0, 3.6, 37):
        wl_n = generate_long_context_workload(
            context_len=65536, draft_rank_noise=float(noise_lvl), seed=seed
        )
        draft_keep = _select_top_k_mask(
            wl_n.draft_importance, budget_pages, pinned=wl64.recent_pages
        )
        j_val = jaccard_overlap(draft_keep, target_keep)
        alpha_n, _, _ = lm64.evaluate_kv_pair(target_keep, no_q, draft_keep, no_q)
        lat_n = compute_step_latency(
            hw=hw,
            tree=tree,
            context_len=65536,
            target_kv_gb=kv_gb,
            draft_kv_gb=kv_gb,
            alpha=alpha_n,
            has_eviction_sync=False,
        )
        if lat_n.speedup_vs_same_kv_ar < 1.0:
            breaks_j = j_val
            breaks_alpha = alpha_n
            breaks_alpha_star = lat_n.alpha_star_same_kv
            breaks_speedup = lat_n.speedup_vs_same_kv_ar
            break

    # --- G2: Over-Eviction Below Critical Sink + Needle + Recent Budget ---
    crit_pages = wl64.min_critical_pages  # 2 sinks + 8 needles + 16 recent = 26 pages (1664 tok)
    safe_res = evaluate_shared_evict_speckv(
        hw, tree, wl64, lm64, budget_pages_override=crit_pages + 4
    )
    over_breaks_pages = crit_pages
    over_needle_at_break = 1.0
    over_tvd_at_break = 0.0
    for b_pages in range(crit_pages + 4, 8, -1):
        res_b = evaluate_shared_evict_speckv(
            hw, tree, wl64, lm64, budget_pages_override=b_pages
        )
        if res_b.needle_recall < 1.0:
            over_breaks_pages = b_pages
            over_needle_at_break = res_b.needle_recall
            over_tvd_at_break = res_b.oracle_target_tvd
            break

    # --- G3: Acceptance-Rate Speedup Inversion (Unguarded INT2 KIVI) ---
    ung64 = evaluate_unguarded_int2_specdec(hw, tree, wl64, lm64)
    wl256 = generate_long_context_workload(context_len=262144, seed=seed)
    lm256 = ContextLogitModel(wl256, num_trials=num_trials)
    ung256 = evaluate_unguarded_int2_specdec(hw, tree, wl256, lm256)

    # --- G4: Naive H2O Rejected-Branch Score Pollution ---
    naive64 = evaluate_naive_h2o_specdec(hw, tree, wl64, lm64, decode_steps=64)
    pollution_breaks_steps = 64
    for steps in (4, 8, 12, 16, 20, 24, 32, 48, 64):
        res_s = evaluate_naive_h2o_specdec(hw, tree, wl64, lm64, decode_steps=steps)
        if res_s.needle_recall < 1.0:
            pollution_breaks_steps = steps
            break

    return GraveyardThresholdSummary(
        indep_breaks_at_jaccard=breaks_j,
        indep_alpha_at_break=breaks_alpha,
        indep_alpha_star=breaks_alpha_star,
        indep_speedup_at_break=breaks_speedup,
        indep_64k_jaccard=indep_64k.jaccard_draft_target,
        indep_64k_alpha=indep_64k.alpha,
        indep_64k_speedup_same_kv=indep_64k.latency.speedup_vs_same_kv_ar,
        critical_pages=crit_pages,
        critical_tokens=crit_pages * wl64.page_size,
        over_evict_breaks_at_pages=over_breaks_pages,
        over_evict_breaks_at_tokens=over_breaks_pages * wl64.page_size,
        over_evict_needle_recall_at_break=over_needle_at_break,
        over_evict_oracle_tvd_at_break=over_tvd_at_break,
        safe_budget_needle_recall=safe_res.needle_recall,
        unguarded_int2_64k_alpha=ung64.alpha,
        unguarded_int2_64k_alpha_star=ung64.latency.alpha_star_same_kv,
        unguarded_int2_64k_speedup_same_kv=ung64.latency.speedup_vs_same_kv_ar,
        unguarded_int2_256k_alpha=ung256.alpha,
        unguarded_int2_256k_speedup_same_kv=ung256.latency.speedup_vs_same_kv_ar,
        inversion_breaks_at_alpha=ung64.latency.alpha_star_same_kv,
        naive_h2o_64k_displaced=naive64.score_pollution_displaced,
        naive_h2o_64k_needle_recall=naive64.needle_recall,
        naive_h2o_64k_alpha=naive64.alpha,
        pollution_breaks_at_steps=pollution_breaks_steps,
    )


if __name__ == "__main__":
    sweep = run_context_sweep()
    print("=== Context Sweep (16K..256K) ===")
    for ctx, pols in sweep.items():
        print(f"\n--- Context {ctx // 1024}K ---")
        for key, r in pols.items():
            print(
                f"  {r.policy_name:32s} | KV={r.kv_memory_gb:5.2f}GB ({r.memory_savings_ratio:5.1f}x) "
                f"| J={r.jaccard_draft_target:.3f} | alpha={r.alpha:.3f} (a*={r.latency.alpha_star_same_kv:.3f}) "
                f"| E[t]={r.latency.expected_tokens:.2f} | tok/s={r.latency.tok_per_s:6.1f} "
                f"| spd_kv={r.latency.speedup_vs_same_kv_ar:.2f}x | spd_full={r.latency.speedup_vs_full_ar:.2f}x "
                f"| needle={r.needle_recall*100:5.1f}% | ora_tvd={r.oracle_target_tvd:.3f} "
                f"| rej_tvd={r.exact_rej_tvd:.1e} | H100={r.fits_single_h100}"
            )
    g = run_graveyard_sweeps()
    print("\n=== Graveyard Thresholds ===")
    print(g)
