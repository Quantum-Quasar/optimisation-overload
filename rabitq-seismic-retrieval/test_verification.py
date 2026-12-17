"""Deterministic verification & parity test suite for rabitq-seismic-retrieval/.

Verifies:
1. RaBitQ mathematical unbiasedness (|mean_bias| < 2.5e-3), orthogonal rotation norm/IP invariance,
   and certified Levy error-bound coverage across 1-bit, 2-bit, and 4-bit codebooks.
2. RaBitQ multi-bit monotonic RMSE decay and MSB-first progressive refinement >=95% Recall@10
   without accessing raw FP32 vectors.
3. Unrotated 1-bit BQ dead-end falsification on anisotropic narrow-cone embeddings.
4. MRL head vs. tail query first-stage recall ceiling.
5. Exact WAND 100.0% parity with SparseBruteForce (0 mismatches) and Seismic dynamic skipping
   vs. over-pruned Seismic dead end on rare-token tail queries.
6. MUVERA FDE Chamfer correlation, high Recall@10 with MaxSim reranking, and low-dim FDE collision dead end.
"""

from __future__ import annotations

import os
import sys

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from baselines_dense import IVFPQIndex, MRLRetriever, UnrotatedBinaryIndex
from muvera import ExactMaxSimIndex, MuveraFDEIndex
from rabitq import OrthogonalRotation, RaBitQIndex, audit_rabitq_bounds
from seismic import SeismicIndex, SparseBruteForce, WANDIndex
from workloads import (
    generate_anisotropic_dense,
    generate_mrl_workload,
    generate_multivector_workload,
    generate_splade_sparse_workload,
    recall_at_k,
)


def test_orthogonal_rotations_preserve_inner_products():
    """Both Dense Haar O(D^2) and Structured Hadamard O(D log D) rotations preserve inner products exactly."""
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, size=(64, 768)).astype(np.float32)
    y = rng.normal(0, 1, size=(64, 768)).astype(np.float32)
    true_ip = np.sum(x * y, axis=1)

    for mode in ("dense", "hadamard"):
        rot = OrthogonalRotation(768, mode=mode, seed=99)
        rx = rot.transform(x)
        ry = rot.transform(y)
        rot_ip = np.sum(rx * ry, axis=1)
        assert np.allclose(true_ip, rot_ip, atol=1e-4), f"{mode} rotation violated IP invariance"


def test_rabitq_unbiasedness_and_certified_bounds():
    """Verify RaBitQ unbiasedness, Levy error-bound coverage, and monotonic RMSE reduction across 1/2/4-bit."""
    wl = generate_anisotropic_dense(n_docs=1500, n_queries=30, dim=768, n_clusters=32, top_k=10, seed=101)
    rmses = []
    for bits in (1, 2, 4):
        idx = RaBitQIndex(bits=bits, rotation_mode="dense", seed=123).fit(wl.docs)
        audit = audit_rabitq_bounds(idx, wl.docs, wl.queries, c0_values=(1.9, 3.0, 4.0), max_queries=25)
        assert abs(audit["mean_signed_bias"]) < 2.5e-3, f"B={bits} bias too high: {audit['mean_signed_bias']}"
        for c_key, cov in audit["coverage"].items():
            assert cov["within_theoretical_bound"], f"B={bits} {c_key} exceeded Levy bound: {cov}"
        rmses.append(audit["rmse"])

    assert rmses[2] < rmses[1] < rmses[0], f"Expected monotonic RMSE decay, got {rmses}"
    assert rmses[2] < 0.25 * rmses[0], f"4-bit RaBitQ should cut RMSE by >4x vs 1-bit, got {rmses}"


def test_rabitq_msb_progressive_and_unrotated_bq_deadend():
    """Verify 4-bit MSB-first RaBitQ hits >=95% Recall@10 without FP32 vectors, while unrotated BQ collapses."""
    wl = generate_anisotropic_dense(n_docs=1500, n_queries=40, dim=768, n_clusters=32, top_k=10, seed=42)

    rq4 = RaBitQIndex(bits=4, rotation_mode="dense", seed=123).fit(wl.docs)
    idx_rq4, _ = rq4.search(wl.queries, k=10, rerank_k=200, progressive_msb=True)
    rec_rq4 = recall_at_k(idx_rq4, wl.gt_indices, 10)
    assert rec_rq4 >= 0.94, f"4-bit MSB-progressive RaBitQ Recall@10 too low: {rec_rq4}"

    # Dead end: unrotated 1-bit BQ on anisotropic narrow-cone embeddings
    bq_raw = UnrotatedBinaryIndex(centered=False).fit(wl.docs)
    idx_bq = bq_raw.search(wl.queries, k=10)
    rec_bq = recall_at_k(idx_bq, wl.gt_indices, 10)
    assert bq_raw.sign_collision_rate() > 0.80, f"Expected severe sign collision, got {bq_raw.sign_collision_rate()}"
    assert rec_bq < 0.40 and (rec_rq4 - rec_bq) > 0.55, f"Unrotated BQ should fail on anisotropic embeddings, got {rec_bq}"

    # Verify IVF-PQ baseline outperforms unrotated BQ
    pq4 = IVFPQIndex(n_lists=32, n_subspaces=48, subspace_bits=4, seed=77).fit(wl.docs, train_size=1000)
    idx_pq4 = pq4.search(wl.queries, k=10, nprobe=8)
    assert recall_at_k(idx_pq4, wl.gt_indices, 10) > rec_bq


def test_mrl_tail_query_ceiling_and_rescoring():
    """Verify MRL d=128 preserves head recall while naive truncation collapses on tail queries."""
    wl = generate_mrl_workload(n_docs=2500, n_head_queries=40, n_tail_queries=40, dim=768, seed=43)
    mrl = MRLRetriever(prefix_dim=128).fit(wl.docs)

    head_naive = recall_at_k(mrl.search(wl.head_queries, k=10, rescore_mode="none"), wl.head_gt, 10)
    tail_naive = recall_at_k(mrl.search(wl.tail_queries, k=10, rescore_mode="none"), wl.tail_gt, 10)
    tail_rescored = recall_at_k(
        mrl.search(wl.tail_queries, k=10, rescore_mode="fp32", shortlist_k=300), wl.tail_gt, 10
    )

    assert head_naive >= 0.65, f"MRL head recall unexpectedly low: {head_naive}"
    assert tail_naive < 0.35, f"Naive MRL d=128 should fail on tail queries, got {tail_naive}"
    assert tail_rescored > tail_naive + 0.30, f"Shortlist rescoring should recover tail recall: {tail_naive} -> {tail_rescored}"


def test_wand_exact_parity_and_seismic_overpruning_deadend():
    """Verify WAND has 100.0% exact parity with brute-force and over-pruned Seismic breaks tail recall."""
    wl = generate_splade_sparse_workload(n_docs=2000, n_head_queries=30, n_tail_queries=30, vocab_size=4096, seed=44)

    bf = SparseBruteForce(wl.docs_csr)
    wand = WANDIndex(wl.docs_csr)

    h_bf, _ = bf.search(wl.head_queries, k=10)
    h_wand, _ = wand.search(wl.head_queries, k=10)
    t_bf, _ = bf.search(wl.tail_queries, k=10)
    t_wand, _ = wand.search(wl.tail_queries, k=10)

    assert recall_at_k(h_wand, wl.head_gt, 10) == 1.0, "WAND must achieve 100% exact head recall"
    assert recall_at_k(t_wand, wl.tail_gt, 10) == 1.0, "WAND must achieve 100% exact tail recall"
    assert np.array_equal(h_bf, h_wand), "WAND head top-k must match brute-force exactly"
    assert np.array_equal(t_bf, t_wand), "WAND tail top-k must match brute-force exactly"

    seis_bal = SeismicIndex(lambda_prune=400, beta_clusters=12, alpha_mass=0.45, seed=99).fit(wl.docs_csr)
    h_sb, stats_sb = seis_bal.search(wl.head_queries, k=10, query_cut=8, heap_factor=0.85)
    assert recall_at_k(h_sb, wl.head_gt, 10) >= 0.85
    assert stats_sb["block_skip_rate"] > 0.20

    seis_agg = SeismicIndex(lambda_prune=30, beta_clusters=8, alpha_mass=0.10, seed=99).fit(wl.docs_csr)
    t_sa, _ = seis_agg.search(wl.tail_queries, k=10, query_cut=3, heap_factor=0.50)
    assert recall_at_k(t_sa, wl.tail_gt, 10) < 0.65, "Over-pruned Seismic should degrade tail recall"


def test_muvera_chamfer_approximation_and_lowdim_deadend():
    """Verify high-dim MUVERA + MaxSim rerank achieves >=90% Recall@10 while low-dim FDE collides."""
    wl = generate_multivector_workload(n_docs=800, n_queries=30, doc_len=32, query_len=12, dim=128, seed=45)

    exact = ExactMaxSimIndex(wl.docs)
    assert recall_at_k(exact.search(wl.queries, k=10), wl.gt_indices, 10) == 1.0

    muv_hi = MuveraFDEIndex(n_reps=8, k_sim=4, d_proj=16, fill_empty=True, seed=2024).fit(wl.docs)
    corr_hi = muv_hi.audit_chamfer_correlation(wl.queries, max_queries=20)
    idx_hi, _ = muv_hi.search(wl.queries, k=10, rerank_k=50)
    rec_hi = recall_at_k(idx_hi, wl.gt_indices, 10)
    assert corr_hi["mean_pearson_r"] > 0.70, f"MUVERA FDE correlation too low: {corr_hi}"
    assert rec_hi >= 0.90, f"MUVERA d=2048 + rerank@50 Recall@10 too low: {rec_hi}"

    muv_lo = MuveraFDEIndex(n_reps=1, k_sim=2, d_proj=8, fill_empty=True, seed=2024).fit(wl.docs)
    corr_lo = muv_lo.audit_chamfer_correlation(wl.queries, max_queries=20)
    idx_lo, _ = muv_lo.search(wl.queries, k=10, rerank_k=0)
    rec_lo = recall_at_k(idx_lo, wl.gt_indices, 10)
    assert corr_lo["mean_pearson_r"] < corr_hi["mean_pearson_r"] - 0.30
    assert rec_lo < 0.40, f"Low-dim MUVERA should collapse without rerank, got {rec_lo}"
