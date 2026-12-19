"""Unit and parity tests for `kv-cache-dedup-content-hash-page`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    PAGE_TOKENS,
    CoWKvPageTable,
    DedupWorkload,
    birthday_collision_prob,
    evaluate_workload,
    run_all_benchmarks,
    verify_exact_rope_dedup_parity,
)


def test_exact_fp64_rope_dedup_parity():
    p = verify_exact_rope_dedup_parity(seed=99)
    assert p["alg1_max_err"] < 1e-13
    assert p["alg2_max_err"] < 1e-13


def test_cow_isolates_shared_page_mutation():
    pt = CoWKvPageTable(position_agnostic=False)
    shared_prefix = list(range(PAGE_TOKENS))
    p1 = pt.map_sequence(shared_prefix)
    p2 = pt.map_sequence(shared_prefix)
    assert p1 == p2
    assert pt.pages[p1[0]].refcount == 2

    # Force a shared partial page to verify CoW detachment
    shared_partial = pt.pages[p1[0]]
    shared_partial.tokens.pop()  # length = PAGE_TOKENS - 1, refcount = 2
    p1_new = pt.append_token_cow(p1, 777)
    p2_new = pt.append_token_cow(p2, 888)
    assert p1_new[0] != p2_new[0]
    assert pt.cow_copies == 1
    assert pt.reconstruct(p1_new)[-1] == 777
    assert pt.reconstruct(p2_new)[-1] == 888


def test_position_agnostic_rag_beats_chained_prefix():
    wl = DedupWorkload("Test-RAG", 64, 32, 8, 16, 3, 8)
    r = evaluate_workload(wl, seed=42)
    assert r["alg1"].corrupted_users == 0
    assert r["alg2"].corrupted_users == 0
    assert r["alg2"].physical_pages < r["alg1"].physical_pages
    assert r["alg2"].dedup_ratio >= 5.0


def test_d2_nocow_corrupts_shared_users():
    wl = DedupWorkload("Test-NoCoW", 64, 32, 8, 16, 3, 8)
    r = evaluate_workload(wl, seed=42)
    assert r["d2"].corrupted_users == 63


def test_d3_32bit_hash_fails_birthday_bound():
    assert birthday_collision_prob(65536, 32) > 0.39
    assert birthday_collision_prob(65536, 128) < 1e-25


def test_all_benchmarks_complete():
    rows = run_all_benchmarks()
    assert len(rows) == 4
    for r in rows:
        assert r["alg2"].dedup_ratio > r["alg1"].dedup_ratio > r["d1"].dedup_ratio
