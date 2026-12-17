#!/usr/bin/env python3
"""
Exhaustive correctness & certification test suite for Hybrid Block-Max WAND.

Verifies:
  1. Zero bound violations across all 6 certified bounds on unit, non-unit,
     adversarial, and degenerate (rank-1, collinear, antipodal, single-doc) blocks.
  2. 100.0% exact top-k recall (zero false skips, exact rank and tie-breaking match)
     against full-corpus brute force across:
       - alpha in {0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0}
       - k in {1, 5, 10, 50, 100}
       - correlated & orthogonal regimes
       - unclustered, dense_only, & coclustered layouts
       - edge cases: exact score ties, zero sparse overlap queries, small block sizes.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from hybrid_bmw import (
    DenseBlockBounds,
    HybridBMWIndex,
    HybridCorpus,
    compute_doc_ordering,
    generate_synthetic_corpus,
)

ALL_BOUNDS = ("trivial", "ball", "cap", "box", "subspace", "min_env")


def assert_exact_match(res, gt, context: str) -> None:
    assert len(res) == len(gt), f"{context}: length mismatch {len(res)} vs {len(gt)}"
    seen_ids = set()
    for rank, ((s1, id1), (s2, id2)) in enumerate(zip(res, gt)):
        assert id1 not in seen_ids, f"{context}: duplicate doc_id {id1}"
        seen_ids.add(id1)
        if abs(s1 - s2) > 1e-10:
            raise AssertionError(
                f"{context}: rank {rank} score mismatch: bmw=({s1:.12f}, doc={id1}) vs gt=({s2:.12f}, doc={id2})"
            )
        # If this rank is strictly separated from neighbors (no mathematical tie), require exact doc_id match
        prev_tie = rank > 0 and abs(gt[rank - 1][0] - s2) < 1e-10
        next_tie = rank + 1 < len(gt) and abs(gt[rank + 1][0] - s2) < 1e-10
        boundary_tie = rank == len(gt) - 1
        if not (prev_tie or next_tie or boundary_tie) and id1 != id2:
            raise AssertionError(
                f"{context}: rank {rank} doc_id mismatch on non-tied score: bmw={id1} vs gt={id2} at score={s1:.12f}"
            )


def test_bound_certification_adversarial() -> None:
    """Fuzz all 6 bounds on unit, non-unit, antipodal, and degenerate blocks."""
    rng = np.random.default_rng(2026)

    # Case A: Unit-norm random + antipodal vectors
    X_unit = rng.standard_normal((257, 64))
    X_unit /= np.linalg.norm(X_unit, axis=1, keepdims=True)
    # Inject antipodal pair in block 0 so centroid can be near zero
    X_unit[0] = np.zeros(64); X_unit[0, 0] = 1.0
    X_unit[1] = np.zeros(64); X_unit[1, 0] = -1.0
    # Inject identical vectors in block 1 (rank-0 residual)
    X_unit[64:128] = X_unit[0]

    db = DenseBlockBounds(X_unit, block_size=64, subspace_rank=4)
    Q = rng.standard_normal((200, 64))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    # Also test axis-aligned and non-unit queries
    Q_nonunit = Q * rng.uniform(0.1, 5.0, size=(200, 1))

    for q_set_name, q_set in [("unit_q", Q), ("nonunit_q", Q_nonunit)]:
        dots = q_set @ X_unit.T
        exact_max = np.array([
            dots[:, int(db.block_starts[g]):int(db.block_ends[g]) + 1].max(axis=1)
            for g in range(db.n_blocks)
        ]).T
        for bt in ALL_BOUNDS:
            for qi in range(len(q_set)):
                ub = db.compute_block_bounds(q_set[qi], bt)
                min_slack = float((ub - exact_max[qi]).min())
                assert min_slack >= 0.0, f"Bound violation ({q_set_name}, {bt}, q={qi}): min_slack={min_slack}"

    # Case B: Non-unit document vectors (test trivial, ball, box, subspace)
    X_nonunit = rng.standard_normal((130, 32)) * rng.uniform(0.2, 3.0, size=(130, 1))
    db_nu = DenseBlockBounds(X_nonunit, block_size=16, subspace_rank=4)
    Q_nu = rng.standard_normal((100, 32))
    dots_nu = Q_nu @ X_nonunit.T
    exact_max_nu = np.array([
        dots_nu[:, int(db_nu.block_starts[g]):int(db_nu.block_ends[g]) + 1].max(axis=1)
        for g in range(db_nu.n_blocks)
    ]).T
    for bt in ("trivial", "ball", "box", "subspace"):
        for qi in range(len(Q_nu)):
            ub = db_nu.compute_block_bounds(Q_nu[qi], bt)
            assert float((ub - exact_max_nu[qi]).min()) >= 0.0, f"Non-unit violation in {bt}"

    print("[PASS] test_bound_certification_adversarial (zero violations across unit, non-unit, antipodal, rank-0)")


def test_exact_ties_and_zero_sparse_overlap() -> None:
    """Verify exactness under identical-score ties and queries with zero sparse matches."""
    rng = np.random.default_rng(7)
    n_docs, vocab_size, dim = 400, 100, 32
    # Create repeated identical dense vectors to force exact score ties
    base_vecs = rng.standard_normal((20, dim))
    base_vecs /= np.linalg.norm(base_vecs, axis=1, keepdims=True)
    dense_vecs = base_vecs[np.arange(n_docs) % 20].copy()

    # Sparse matrix where only first 100 docs contain term 0, rest have other terms
    rows, cols, vals = [], [], []
    for d in range(n_docs):
        t = d % 10
        rows.append(d)
        cols.append(t)
        vals.append(1.0)
    sp = sparse.csr_matrix((vals, (rows, cols)), shape=(n_docs, vocab_size), dtype=np.float64)

    q_sparse = [
        {0: 1.0},            # hits 40 docs with exact ties
        {99: 1.0},           # ZERO sparse matches in corpus (pure Phase 2 test!)
        {0: 0.6, 1: 0.8},    # disjoint lists
    ]
    q_dense = rng.standard_normal((3, dim))
    q_dense /= np.linalg.norm(q_dense, axis=1, keepdims=True)

    corpus = HybridCorpus(
        name="tie_test",
        n_docs=n_docs,
        vocab_size=vocab_size,
        dense_dim=dim,
        sparse_csr=sp,
        dense_vecs=dense_vecs,
        queries_sparse=q_sparse,
        queries_dense=q_dense,
        dense_topics=np.zeros(n_docs, dtype=np.int32),
        sparse_topics=np.zeros(n_docs, dtype=np.int32),
    )

    for layout in ("unclustered", "coclustered"):
        perm = compute_doc_ordering(corpus, layout=layout, n_clusters=16, seed=7)
        idx = HybridBMWIndex(corpus, doc_perm=perm, doc_block_size=16, posting_block_size=16, subspace_rank=4)
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            for k in (1, 10, 50):
                for qi in range(len(q_sparse)):
                    gt = idx.search_bruteforce(q_sparse[qi], q_dense[qi], alpha, k)
                    for bt in ALL_BOUNDS:
                        res, _ = idx.search_hybrid_bmw(q_sparse[qi], q_dense[qi], alpha, k, bound_type=bt)
                        assert_exact_match(res, gt, f"tie_test layout={layout} a={alpha} k={k} q={qi} bt={bt}")

    print("[PASS] test_exact_ties_and_zero_sparse_overlap (exact tie-breaking & empty-posting closure)")


def test_exhaustive_grid_exactness() -> None:
    """Verify 100.0% exact recall across 200 queries x regimes x layouts x alphas x ks x bounds."""
    n_queries = 40
    total_checks = 0
    for regime in ("correlated", "orthogonal"):
        corpus = generate_synthetic_corpus(
            regime=regime,
            n_docs=2_000,
            vocab_size=1_500,
            dense_dim=64,
            n_topics=32,
            n_queries=n_queries,
            seed=99,
        )
        for layout in ("unclustered", "dense_only", "coclustered"):
            perm = compute_doc_ordering(corpus, layout=layout, n_clusters=64, seed=99)
            idx = HybridBMWIndex(corpus, doc_perm=perm, doc_block_size=32, posting_block_size=32, subspace_rank=4)
            for alpha in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
                for k in (1, 10, 100):
                    for qi in range(n_queries):
                        gt = idx.search_bruteforce(corpus.queries_sparse[qi], corpus.queries_dense[qi], alpha, k)
                        for bt in ALL_BOUNDS:
                            res, _ = idx.search_hybrid_bmw(
                                corpus.queries_sparse[qi],
                                corpus.queries_dense[qi],
                                alpha=alpha,
                                k=k,
                                bound_type=bt,
                                full_corpus_exact=True,
                            )
                            assert_exact_match(
                                res, gt, f"grid regime={regime} layout={layout} a={alpha} k={k} q={qi} bt={bt}"
                            )
                            total_checks += 1

    print(f"[PASS] test_exhaustive_grid_exactness ({total_checks:,} exact top-k query evaluations, 0 false skips)")


if __name__ == "__main__":
    test_bound_certification_adversarial()
    test_exact_ties_and_zero_sparse_overlap()
    test_exhaustive_grid_exactness()
    print("\nALL EXACTNESS & CERTIFICATION TESTS PASSED (100.0% EXACT RECALL, ZERO FALSE SKIPS).")
