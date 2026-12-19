"""Pytest suite for O(N log N) Priority-Queue + Doubly-Linked-List BPE Tokenization."""

from __future__ import annotations

import pytest

from sim import (
    BpeVocab,
    bpe_encode_buggy_no_rank_guard,
    bpe_encode_buggy_right_tiebreak,
    bpe_encode_heap,
    bpe_encode_naive_pass,
    bpe_encode_naive_rescan,
    make_test_text,
    run_benchmark_suite,
    train_bpe_vocab,
)


@pytest.fixture(scope="module")
def vocab() -> BpeVocab:
    return train_bpe_vocab()


def test_exact_parity_across_diverse_texts(vocab: BpeVocab) -> None:
    """100% bit-exact token-ID parity across prose, code, repetitive, mixed, and edge cases."""
    cases = [
        b"",
        b"a",
        b"aa",
        b"aaa",
        b"aaaaa",
        b"abababababab",
        make_test_text(400, "prose"),
        make_test_text(400, "code"),
        make_test_text(400, "repetitive"),
        make_test_text(800, "mixed"),
    ]
    for data in cases:
        t_naive, m_naive, _ = bpe_encode_naive_rescan(data, vocab)
        t_heap, m_heap, _, _ = bpe_encode_heap(data, vocab)
        assert t_heap == t_naive, f"Token mismatch on len={len(data)}"
        assert m_heap == m_naive, f"Merge count mismatch on len={len(data)}"


def test_exact_parity_at_20k_length(vocab: BpeVocab) -> None:
    """100% bit-exact parity at N=20,000 against pass-based exact reference."""
    data = make_test_text(20000, "mixed")
    t_ref, m_ref = bpe_encode_naive_pass(data, vocab)
    t_heap, m_heap, heap_ops, _ = bpe_encode_heap(data, vocab)
    assert t_heap == t_ref
    assert m_heap == m_ref
    assert m_heap <= len(data) - 1
    assert heap_ops <= 6 * len(data)  # O(N) pushes + O(N) pops


def test_merge_count_and_heap_push_invariants(vocab: BpeVocab) -> None:
    """Empirically validates Lean 4 Theorems 2 & 9: merges <= N - 1 and ops <= 6 N."""
    for N in (100, 500, 2000):
        data = make_test_text(N, "mixed")
        tokens, merges, heap_ops, stale_pops = bpe_encode_heap(data, vocab)
        assert len(tokens) + merges == N
        assert merges <= N - 1
        # Initial <= N-1 pushes + <= 2*(N-1) merge pushes + <= 3*(N-1) pops = <= 6*(N-1)
        assert heap_ops <= 6 * N
        assert stale_pops <= 3 * N


def test_speedup_and_operation_collapse(vocab: BpeVocab) -> None:
    """Verifies >50x wall-clock speedup at N=4000 and >4000x op collapse at N=20,000."""
    rows = run_benchmark_suite(vocab, lengths=(100, 1000, 4000, 20000), max_naive_rescan_N=4000)
    by_n = {r.N: r for r in rows}
    assert all(r.parity_exact for r in rows)
    assert by_n[4000].wall_speedup is not None and by_n[4000].wall_speedup > 50.0
    assert by_n[20000].op_collapse > 4000.0


def test_graveyard_bug_missing_rank_guard() -> None:
    """Omitting the rank guard in lazy deletion causes silent token corruption."""
    # Construct minimal BPE table where (b, c) has rank 0 -> BC, (a, b) has rank 1 -> AB,
    # and (a, BC) has rank 2 -> ABC, while (d, a) has rank 3 -> DA.
    # Input: "abc" with rank(a,b)=1, rank(b,c)=0, rank(a,BC)=2, plus (x,a) at rank 0.
    # Better: input "dabc" where (b,c)->BC (rank 0), (a,b)->AB (rank 1), (a,BC)->ABC (rank 2),
    # (d,a)->DA (rank 3). Wait: when (a,b) is popped... let's trigger stale (prev, i) with
    # a VALID rule at higher rank:
    # Input "abc": (a,b)->AB rank 1, (b,c)->BC rank 0, (a,BC)->ABC rank 5, (c,d)->CD rank 2 on "abcd".
    # At init, (a,b) has rank 1, (b,c) has rank 0, (c,d) has rank 2.
    # After (b,c)->BC (rank 0), node 1 becomes BC! Node 0 is still 'a', nxt[0]==1, alive[0]&alive[1]==True!
    # The stale entry (rank=1, 0, 1) pops BEFORE (rank=2, 1, 3) (BC, d)!
    # Without the rank guard, (0, 1) merges (a, BC) at rank 1 instead of rank 5, stealing BC from (BC, d)!
    A, B, C, D = ord("a"), ord("b"), ord("c"), ord("d")
    BC, AB, BCD, ABC = 256, 257, 258, 259
    custom = BpeVocab(
        merge_ranks={(B, C): 0, (A, B): 1, (BC, D): 2, (A, BC): 5},
        merge_token={(B, C): BC, (A, B): AB, (BC, D): BCD, (A, BC): ABC},
        num_merges=4,
    )
    data = b"abcd"
    exact, _, _ = bpe_encode_naive_rescan(data, custom)
    heap_ok, _, _, _ = bpe_encode_heap(data, custom)
    buggy = bpe_encode_buggy_no_rank_guard(data, custom)
    assert heap_ok == exact == [A, BCD]
    assert buggy == [ABC, D] and buggy != exact


def test_graveyard_bug_right_tiebreak() -> None:
    """Rightmost tie-breaking instead of leftmost corrupts odd-length runs like 'aaa'."""
    A, AA = ord("a"), 256
    custom = BpeVocab(merge_ranks={(A, A): 0}, merge_token={(A, A): AA}, num_merges=1)
    data = b"aaa"
    exact, _, _ = bpe_encode_naive_rescan(data, custom)
    heap_ok, _, _, _ = bpe_encode_heap(data, custom)
    buggy = bpe_encode_buggy_right_tiebreak(data, custom)
    assert heap_ok == exact == [AA, A]
    assert buggy == [A, AA] and buggy != exact
