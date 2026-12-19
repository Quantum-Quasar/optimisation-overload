"""Pytest test suite for Online O(N) Suffix Automaton PLD & KV Deduplication."""

from __future__ import annotations

import numpy as np

from sim import (
    BuggyNoCloneSAM,
    SuffixAutomaton,
    generate_code_document_tokens,
    generate_decoding_stream,
    naive_pld_longest_suffix,
)


def test_all_identical_chars_edge_case() -> None:
    """All-identical string 'a'*N has exactly N+1 states, N transitions, and LRS = N-1."""
    n = 64
    tokens = [7] * n
    sam = SuffixAutomaton().build(tokens)
    assert sam.num_states() == n + 1
    assert sam.num_transitions() == n
    assert sam.num_states() <= 2 * n - 1
    assert sam.num_transitions() <= 3 * n - 4
    lrs_len, _ = sam.longest_repeated_substring()
    assert lrs_len == n - 1


def test_worst_case_state_count_abbb_and_fibonacci() -> None:
    """Worst-case 'abbb...b' hits exact 2N-1 state bound; Fibonacci strings stay <= 2N-1, 3N-4."""
    # 'a' followed by N-1 'b's achieves exact worst-case 2N-1 states for N >= 2
    for n in (4, 16, 64):
        worst = [1] + [2] * (n - 1)
        sam = SuffixAutomaton().build(worst)
        assert sam.num_states() == 2 * n - 1
        assert sam.num_transitions() <= 3 * n - 4

    # Fibonacci word F_10 (length 89)
    a, b = [0], [0, 1]
    for _ in range(9):
        a, b = b, b + a
    sam_fib = SuffixAutomaton().build(b)
    n_fib = len(b)
    assert sam_fib.num_states() <= 2 * n_fib - 1
    assert sam_fib.num_transitions() <= 3 * n_fib - 4


def test_de_bruijn_sequence_bounds() -> None:
    """Binary De Bruijn B(2, 6) (length 64) satisfies all SAM structural invariants."""
    # Generate B(2, 6) via standard Lyndon/FKM recursion
    k, n_order = 2, 6
    a = [0] * (k * n_order)
    seq: list[int] = []

    def db(t: int, p: int) -> None:
        if t > n_order:
            if n_order % p == 0:
                seq.extend(a[1 : p + 1])
        else:
            a[t] = a[t - p]
            db(t + 1, p)
            for j in range(a[t - p] + 1, k):
                a[t] = j
                db(t + 1, t)

    db(1, 1)
    assert len(seq) == 64
    sam = SuffixAutomaton().build(seq)
    assert sam.num_states() <= 2 * len(seq) - 1
    assert sam.num_transitions() <= 3 * len(seq) - 4


def test_suffix_link_strict_length_monotonicity() -> None:
    """Every non-root state strictly satisfies length[link[v]] < length[v]."""
    tokens = generate_code_document_tokens(512, seed=9)
    sam = SuffixAutomaton().build(tokens)
    for v in range(1, sam.num_states()):
        assert sam.link[v] >= 0
        assert sam.length[sam.link[v]] < sam.length[v]


def test_incremental_online_append_during_decoding() -> None:
    """Appending newly generated tokens online keeps SAM bit-exact with a fresh rebuild."""
    ctx = generate_code_document_tokens(256, seed=5)
    extra = generate_code_document_tokens(64, seed=6)
    sam_online = SuffixAutomaton().build(ctx)
    for tok in extra:
        sam_online.extend(tok)

    full_seq = ctx + extra
    sam_fresh = SuffixAutomaton().build(full_seq)
    assert sam_online.num_states() == sam_fresh.num_states()
    assert sam_online.num_transitions() == sam_fresh.num_transitions()

    # Check queries against both
    queries = generate_decoding_stream(full_seq, num_queries=32, seed=99)
    for i in range(1, len(queries) + 1):
        assert sam_online.longest_matching_suffix(queries[:i]) == sam_fresh.longest_matching_suffix(
            queries[:i]
        )


def test_longest_repeated_substring_exact() -> None:
    """O(N) SAM longest repeated substring matches known planted repeat exactly."""
    # Plant a unique 25-token repeated span separated by disjoint tokens
    span = list(range(1000, 1025))
    seq = list(range(1, 50)) + span + list(range(50, 120)) + span + list(range(120, 180))
    sam = SuffixAutomaton().build(seq)
    lrs_len, end_pos = sam.longest_repeated_substring()
    assert lrs_len == 25
    assert seq[end_pos - lrs_len + 1 : end_pos + 1] == span


def test_exact_pld_match_equivalence_vs_naive() -> None:
    """Streaming SAM PLD matches brute-force O(N*L) matcher bit-exactly on every token."""
    ctx = generate_code_document_tokens(1024, seed=42)
    gen = generate_decoding_stream(ctx, num_queries=64, seed=101)
    sam = SuffixAutomaton().build(ctx)

    state, mlen = 0, 0
    for i, tok in enumerate(gen):
        state, mlen = sam.step_match(state, mlen, tok)
        naive_len, naive_end = naive_pld_longest_suffix(ctx, gen[: i + 1])
        assert mlen == naive_len
        if mlen > 0:
            # Verify drafted continuation comes from an actual exact match in context
            end_p = sam.first_pos[state]
            assert ctx[end_p - mlen + 1 : end_p + 1] == gen[i - mlen + 1 : i + 1]
            assert ctx[naive_end - mlen + 1 : naive_end + 1] == gen[i - mlen + 1 : i + 1]


def test_buggy_no_clone_sam_fails_on_abba() -> None:
    """Omitting state cloning corrupts endpos equivalence and falsely accepts 'aba' in 'abba'."""
    seq = [1, 2, 2, 1]
    sam = SuffixAutomaton().build(seq)
    buggy = BuggyNoCloneSAM()
    for t in seq:
        buggy.extend(t)
    assert sam.longest_matching_suffix([1, 2, 1])[0] < 3
    assert buggy.accepts([1, 2, 1]) is True
