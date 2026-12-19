"""Pytest test suite for Compounded Heap-BPE + Radix-KV Prefix Cache + SAM-PLD Pipeline."""

from __future__ import annotations

import numpy as np

from sim import (
    RadixKVPrefixCache,
    SuffixAutomaton,
    bpe_encode_heap_linked,
    bpe_encode_naive,
    build_bpe_merge_table,
    generate_code_prompt_bytes,
    naive_pld_longest_suffix,
    run_compound_benchmarks,
    simulate_speculative_pld_decode,
)


def test_heap_bpe_bit_exact_with_naive_bpe_on_code() -> None:
    """O(N log N) Heap-LinkedList BPE produces 100% identical token IDs to naive O(N^2) BPE."""
    merges = build_bpe_merge_table(base_vocab=128, num_merges=256)
    for seed in (1, 2, 3):
        raw = generate_code_prompt_bytes(1200, seed=seed)
        assert bpe_encode_heap_linked(raw, merges) == bpe_encode_naive(raw, merges)


def test_heap_bpe_tie_breaking_repeated_runs() -> None:
    """Canonical leftmost tie-breaking on runs like 'aaaaaaaa' matches naive BPE bit-exactly."""
    merges = build_bpe_merge_table(base_vocab=128, num_merges=256)
    for text in ("        ", "aaaaaaaaa", "def def def return return self self"):
        raw = [ord(c) for c in text]
        assert bpe_encode_heap_linked(raw, merges) == bpe_encode_naive(raw, merges)


def test_radix_tree_insert_match_and_edge_split() -> None:
    """Radix-Tree handles exact prefix match, mid-edge splitting, and divergent continuations."""
    cache = RadixKVPrefixCache(max_tokens=1000)
    p1 = [10, 20, 30, 40, 50, 60]
    p2 = [10, 20, 30, 99, 100]  # Diverges mid-edge at index 3
    p3 = [10, 20, 30, 40, 50, 60, 70, 80]

    assert cache.match_prefix(p1) == 0
    assert cache.insert(p1) == 6
    assert cache.match_prefix(p1) == 6
    assert cache.match_prefix(p2) == 3

    # Inserting p2 splits [10,20,30,40,50,60] -> [10,20,30] + {[40,50,60], [99,100]}
    assert cache.insert(p2) == 2
    assert cache.total_cached_tokens == 8
    assert cache.match_prefix(p1) == 6
    assert cache.match_prefix(p2) == 5
    assert cache.match_prefix(p3) == 6
    assert cache.insert(p3) == 2
    assert cache.total_cached_tokens == 10


def test_radix_tree_lru_leaf_eviction() -> None:
    """LRU eviction removes the least-recently-used leaf while keeping hot prefixes intact."""
    cache = RadixKVPrefixCache(max_tokens=12)
    seq_old = [1, 2, 3, 4, 5, 6]
    seq_hot = [1, 2, 3, 7, 8, 9]
    seq_new = [1, 2, 3, 10, 11, 12]

    cache.insert(seq_old)       # 6 tokens
    cache.insert(seq_hot)       # +3 -> 9 tokens
    assert cache.match_prefix(seq_hot) == 6  # Refresh seq_hot timestamp
    cache.insert(seq_new)       # +3 -> 12 tokens (fits)
    assert cache.total_cached_tokens == 12

    # Insert one more branch -> triggers LRU eviction of seq_old's leaf [4,5,6]
    seq_extra = [1, 2, 3, 13, 14, 15]
    cache.insert(seq_extra)
    assert cache.total_cached_tokens <= 12
    assert cache.match_prefix(seq_hot) == 6
    assert cache.match_prefix(seq_old) == 3  # Shared prefix [1,2,3] survives; cold leaf evicted


def test_sam_online_append_and_size_invariants() -> None:
    """Online SAM append preserves <= 2N-1 states, <= 3N-4 edges, and exact match equivalence."""
    ctx = list(np.random.default_rng(17).integers(1, 50, size=512).tolist())
    sam = SuffixAutomaton().build(ctx[:256])
    for tok in ctx[256:]:
        sam.extend(tok)
    assert sam.num_states() <= 2 * len(ctx) - 1
    assert sam.num_transitions() <= 3 * len(ctx) - 4

    query = ctx[100:120] + [999] + ctx[300:315]
    state, mlen = 0, 0
    for i, tok in enumerate(query):
        state, mlen = sam.step_match(state, mlen, tok)
        naive_len, _ = naive_pld_longest_suffix(ctx, query[: i + 1])
        assert mlen == naive_len


def test_speculative_pld_reduces_decode_steps_on_copied_code() -> None:
    """SAM-PLD cuts decode forward steps by >2.5x when output reuses context spans."""
    merges = build_bpe_merge_table(128, 256)
    ctx = bpe_encode_heap_linked(generate_code_prompt_bytes(1600, seed=11), merges)
    sam = SuffixAutomaton().build(ctx)
    # Output copies two 40-token spans from context
    target = ctx[50:90] + ctx[200:240]
    steps, accepted = simulate_speculative_pld_decode(sam, target, draft_k=6, min_match=3)
    assert accepted > 50
    assert len(target) / steps > 2.5


def test_causal_prefix_soundness_property() -> None:
    """Shared prefix P is bit-identical across all continuations P ++ C1, P ++ C2."""
    p = [11, 22, 33, 44, 55]
    c1 = [66, 77, 88]
    c2 = [99, 100, 101, 102]
    for i in range(len(p)):
        assert (p + c1)[: i + 1] == (p + c2)[: i + 1]


def test_end_to_end_compound_beats_every_single_ablation() -> None:
    """Full 3-way compounded pipeline strictly beats BPE-only, Radix-only, and SAM-only."""
    rows = run_compound_benchmarks(seed=42)["compound_benchmarks"]
    assert len(rows) == 3
    for r in rows:
        assert r["bpe_bit_exact"] is True
        assert r["sam_mismatches_vs_naive"] == 0
        assert r["compound_total_ms"] < r["bpe_only_ms"]
        assert r["compound_total_ms"] < r["radix_only_ms"]
        assert r["compound_total_ms"] < r["sam_only_ms"]
    assert rows[-1]["compound_e2e_speedup_x"] > 6.5
