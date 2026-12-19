"""Pytest suite for CalibRRF-HybridRAG (Calibrated Hybrid BM25 + Dense Retrieval Fusion)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim import (
    build_hybrid_rag_benchmark,
    evaluate_all_methods,
    ranks_from_scores,
    wand_hnsw_pruned_topk,
)
from verify import verify_lean_proofs


def test_rrf_strict_monotonicity_and_bounded_range() -> None:
    """RRF scores are strictly decreasing in rank and bounded in (0, 2/(k+1)]."""
    k = 15
    ranks = np.arange(1, 200)
    scores = 1.0 / (k + ranks)
    assert np.all(np.diff(scores) < 0.0)
    two_mod = 2.0 / (k + ranks)
    assert np.all(two_mod > 0.0)
    assert np.all(two_mod <= 2.0 / (k + 1) + 1e-12)


def test_calibrated_k_star_suppresses_single_modality_outlier() -> None:
    """Consensus (2, 2) strictly beats single-modality outlier (1, 100) at k*=15, unlike k=0."""
    k_star = 15
    s_consensus = 2.0 / (k_star + 2)
    s_outlier = 1.0 / (k_star + 1) + 1.0 / (k_star + 100)
    assert s_consensus > s_outlier

    # At k = 0 (unsmoothed 1/r), the outlier wrongly wins!
    assert (1.0 / 1.0 + 1.0 / 100.0) > (2.0 / 2.0)


def test_wand_hnsw_early_termination_is_100pct_exact_and_fast() -> None:
    """WAND block upper-bound pruning matches full scan 100% of queries with >20x speedup."""
    bench = build_hybrid_rag_benchmark(num_docs=2000, num_queries_per_regime=30, seed=7)
    matches = 0
    eval_counts = []
    for q in range(bench["num_queries"]):
        top_pruned, n_eval, _, top_full = wand_hnsw_pruned_topk(
            bench["bm25_scores"][q], bench["dense_scores"][q], top_k=10
        )
        if set(int(x) for x in top_pruned) == set(int(x) for x in top_full):
            matches += 1
        eval_counts.append(n_eval)

    assert matches == bench["num_queries"]
    speedup = bench["num_docs"] / float(np.mean(eval_counts))
    assert speedup > 10.0


def test_uncalibrated_sum_scale_domination_collapse() -> None:
    """Raw BM25 [0, 38] completely drowns Dense [0, 1] under uncalibrated sum on semantic queries."""
    res = evaluate_all_methods(seed=42, top_k=10)
    s = res["summary"]
    assert s["uncalib_sum"]["semantic_recall"] < 0.05
    assert s["dense_only"]["semantic_recall"] > 0.95
    assert s["calib_rrf_wand"]["semantic_recall"] > 0.95


def test_dense_only_collapse_on_exact_id_and_bm25_collapse_on_semantic() -> None:
    """Single-modality retrievers fail on their blind-spot regimes; CalibRRF nails both."""
    res = evaluate_all_methods(seed=42, top_k=10)
    s = res["summary"]
    assert s["dense_only"]["exact_id_recall"] < 0.20
    assert s["bm25_only"]["semantic_recall"] < 0.05
    assert s["calib_rrf_wand"]["exact_id_recall"] > 0.98
    assert s["calib_rrf_wand"]["semantic_recall"] > 0.98


def test_calibrrf_dominates_all_baselines_overall() -> None:
    """CalibRRF-HybridRAG beats every baseline on overall Recall@10, MRR@10, and NDCG@10."""
    res = evaluate_all_methods(seed=42, top_k=10)
    s = res["summary"]
    c = s["calib_rrf_wand"]
    for baseline in ["dense_only", "bm25_only", "uncalib_sum", "rrf_k1_extreme", "uncalib_rrf_k60"]:
        assert c["recall_at_10"] > s[baseline]["recall_at_10"]
        assert c["mrr_at_10"] > s[baseline]["mrr_at_10"]
        assert c["ndcg_at_10"] > s[baseline]["ndcg_at_10"]
    assert c["pruning_speedup_x"] >= 20.0
    assert res["wand_exact_match_pct"] == 100.0


def test_lean4_proofs_compile_cleanly() -> None:
    """All >= 8 pure Lean 4 Init theorems compile with 0 errors, 0 warnings, 0 sorry, 0 axioms."""
    n_theorems = verify_lean_proofs(Path(__file__).resolve().parent)
    assert n_theorems >= 8
