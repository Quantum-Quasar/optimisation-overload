#!/usr/bin/env python3
"""Online O(N) Suffix Automaton (SAM) for Prompt Lookup Decoding & KV Deduplication.

Replaces O(N * L) naive substring scanning for speculative Prompt Lookup Decoding (PLD)
and repeated-span KV cache detection with an online O(N) Suffix Automaton (Blumer et al.):
  - <= 2N - 1 states, <= 3N - 4 transitions (linear space vs O(N^2) naive suffix trie)
  - O(1) amortized online token append & longest-suffix continuation lookup
  - O(N) longest repeated substring detection for KV prefix/span deduplication
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Online O(N) Suffix Automaton (Blumer et al.)
# ---------------------------------------------------------------------------

class SuffixAutomaton:
    """Online O(N) Suffix Automaton supporting incremental append & O(1) amortized PLD."""

    def __init__(self) -> None:
        self.next_edge: List[Dict[int, int]] = [{}]
        self.link: List[int] = [-1]
        self.length: List[int] = [0]
        self.first_pos: List[int] = [-1]
        self.is_clone: List[bool] = [False]
        self.last: int = 0
        self.tokens: List[int] = []

    def extend(self, token: int) -> None:
        """Append a single token in O(1) amortized time."""
        pos = len(self.tokens)
        self.tokens.append(token)

        cur = len(self.length)
        self.length.append(self.length[self.last] + 1)
        self.next_edge.append({})
        self.link.append(0)
        self.first_pos.append(pos)
        self.is_clone.append(False)

        p = self.last
        while p != -1 and token not in self.next_edge[p]:
            self.next_edge[p][token] = cur
            p = self.link[p]

        if p == -1:
            self.link[cur] = 0
        else:
            q = self.next_edge[p][token]
            if self.length[p] + 1 == self.length[q]:
                self.link[cur] = q
            else:
                # Exact state cloning to preserve endpos equivalence classes
                clone = len(self.length)
                self.length.append(self.length[p] + 1)
                self.next_edge.append(self.next_edge[q].copy())
                self.link.append(self.link[q])
                self.first_pos.append(self.first_pos[q])
                self.is_clone.append(True)
                while p != -1 and self.next_edge[p].get(token) == q:
                    self.next_edge[p][token] = clone
                    p = self.link[p]
                self.link[q] = clone
                self.link[cur] = clone

        self.last = cur

    def build(self, tokens: Sequence[int]) -> "SuffixAutomaton":
        for tok in tokens:
            self.extend(int(tok))
        return self

    def num_states(self) -> int:
        return len(self.length)

    def num_transitions(self) -> int:
        return sum(len(edges) for edges in self.next_edge)

    def step_match(self, state: int, match_len: int, token: int) -> Tuple[int, int]:
        """O(1) amortized streaming PLD step: advance longest-matching suffix by 1 token."""
        while state != 0 and token not in self.next_edge[state]:
            state = self.link[state]
            match_len = self.length[state]
        if token in self.next_edge[state]:
            state = self.next_edge[state][token]
            match_len += 1
        return state, match_len

    def draft_continuation(self, state: int, draft_len: int) -> List[int]:
        """Return up to `draft_len` tokens immediately following the matched context span."""
        if state == 0 or self.first_pos[state] < 0:
            return []
        start = self.first_pos[state] + 1
        return self.tokens[start : start + draft_len]

    def longest_matching_suffix(self, query: Sequence[int]) -> Tuple[int, int]:
        """Find (longest_match_len, earliest_end_pos) of any suffix of `query` in context."""
        state = 0
        match_len = 0
        for tok in query:
            state, match_len = self.step_match(state, match_len, int(tok))
        return match_len, self.first_pos[state]

    def longest_repeated_substring(self) -> Tuple[int, int]:
        """Find (length, end_pos) of the longest substring occurring >= 2 times in O(N)."""
        n_states = len(self.length)
        if n_states <= 1:
            return 0, -1
        # Counting sort states by length descending (topological order of suffix links)
        max_len = len(self.tokens)
        buckets: List[List[int]] = [[] for _ in range(max_len + 1)]
        occ = [0] * n_states
        for v in range(1, n_states):
            buckets[self.length[v]].append(v)
            if not self.is_clone[v]:
                occ[v] = 1

        best_len = 0
        best_end = -1
        for l in range(max_len, 0, -1):
            for v in buckets[l]:
                if occ[v] >= 2 and self.length[v] > best_len:
                    best_len = self.length[v]
                    best_end = self.first_pos[v]
                parent = self.link[v]
                if parent > 0:
                    occ[parent] += occ[v]
        return best_len, best_end


# ---------------------------------------------------------------------------
# Rejected Baseline 1: Naive O(N * L) Substring Scanner for PLD
# ---------------------------------------------------------------------------

def naive_pld_longest_suffix(context: Sequence[int], query: Sequence[int]) -> Tuple[int, int]:
    """Brute-force O(N * L) scan finding the longest suffix of `query` occurring in `context`."""
    n = len(context)
    q_len = len(query)
    if n == 0 or q_len == 0:
        return 0, -1
    last_tok = query[-1]
    best_len = 0
    best_end = -1
    for i in range(n):
        if context[i] != last_tok:
            continue
        # Extend match backwards from i and q_len - 1
        k = 1
        max_k = min(i + 1, q_len)
        while k < max_k and context[i - k] == query[q_len - 1 - k]:
            k += 1
        if k > best_len:
            best_len = k
            best_end = i
    return best_len, best_end


# ---------------------------------------------------------------------------
# Rejected Baseline 2: Buggy SAM Omitting State Cloning (Graveyard #3)
# ---------------------------------------------------------------------------

class BuggyNoCloneSAM:
    """Broken SAM that omits state cloning when len[p] + 1 != len[q] (corrupts endpos)."""

    def __init__(self) -> None:
        self.next_edge: List[Dict[int, int]] = [{}]
        self.link: List[int] = [-1]
        self.length: List[int] = [0]
        self.last: int = 0

    def extend(self, token: int) -> None:
        cur = len(self.length)
        self.length.append(self.length[self.last] + 1)
        self.next_edge.append({})
        self.link.append(0)
        p = self.last
        while p != -1 and token not in self.next_edge[p]:
            self.next_edge[p][token] = cur
            p = self.link[p]
        if p == -1:
            self.link[cur] = 0
        else:
            q = self.next_edge[p][token]
            # BUG: directly link to q without cloning when length[p] + 1 != length[q]
            self.link[cur] = q
        self.last = cur

    def accepts(self, sub: Sequence[int]) -> bool:
        v = 0
        for tok in sub:
            if tok not in self.next_edge[v]:
                return False
            v = self.next_edge[v][tok]
        return True


# ---------------------------------------------------------------------------
# Realistic Code/Document Token Corpus Generator & Benchmarks
# ---------------------------------------------------------------------------

def generate_code_document_tokens(length: int, seed: int = 42) -> List[int]:
    """Generate realistic long code/document token stream with repeated snippets & unique code."""
    rng = np.random.default_rng(seed)
    # 16 reusable "code templates / API idioms" of length 24-48 tokens
    templates = [
        rng.integers(10, 400, size=int(rng.integers(24, 49))).tolist()
        for _ in range(16)
    ]
    tokens: List[int] = []
    while len(tokens) < length:
        if rng.random() < 0.35:
            tpl = templates[int(rng.integers(0, len(templates)))]
            tokens.extend(tpl)
        else:
            chunk_len = int(rng.integers(16, 40))
            tokens.extend(rng.integers(10, 800, size=chunk_len).tolist())
    return tokens[:length]


def generate_decoding_stream(
    context: List[int], num_queries: int = 128, seed: int = 123
) -> List[int]:
    """Simulate LLM generation stream mixing novel tokens with copied context spans."""
    rng = np.random.default_rng(seed)
    n = len(context)
    gen: List[int] = []
    while len(gen) < num_queries:
        if rng.random() < 0.65:
            # Copy a 12-28 token span from somewhere in the long context (speculative PLD hit)
            span_len = int(rng.integers(12, 29))
            start = int(rng.integers(0, max(1, n - span_len)))
            gen.extend(context[start : start + span_len])
        else:
            # Novel generated tokens
            gen.extend(rng.integers(10, 800, size=int(rng.integers(4, 10))).tolist())
    return gen[:num_queries]


def run_pld_benchmarks(seed: int = 42) -> List[Dict[str, object]]:
    """Benchmark O(N) SAM vs Naive O(N*L) PLD across N = 4096, 16384, 65536 tokens."""
    rows: List[Dict[str, object]] = []
    num_queries = 128
    for idx, n in enumerate([4096, 16384, 65536]):
        context = generate_code_document_tokens(n, seed=seed + idx)
        gen_stream = generate_decoding_stream(context, num_queries=num_queries, seed=seed + 100 + idx)

        # Build SAM once on context
        t0 = time.perf_counter()
        sam = SuffixAutomaton().build(context)
        sam_build_ms = (time.perf_counter() - t0) * 1000.0

        # Verify linear size bounds: states <= 2N - 1, transitions <= 3N - 4
        states = sam.num_states()
        edges = sam.num_transitions()
        assert states <= 2 * n - 1
        assert edges <= 3 * n - 4

        # Streaming O(1) amortized SAM lookup over all Q generated tokens
        t0 = time.perf_counter()
        sam_matches: List[int] = []
        sam_drafts: List[List[int]] = []
        state, mlen = 0, 0
        for tok in gen_stream:
            state, mlen = sam.step_match(state, mlen, tok)
            sam_matches.append(mlen)
            sam_drafts.append(sam.draft_continuation(state, 4))
        sam_lookup_ms = (time.perf_counter() - t0) * 1000.0

        # Naive O(N * L) per-token lookup over the same Q tokens
        t0 = time.perf_counter()
        naive_matches: List[int] = []
        for q_idx in range(num_queries):
            ml, _ = naive_pld_longest_suffix(context, gen_stream[: q_idx + 1])
            naive_matches.append(ml)
        naive_lookup_ms = (time.perf_counter() - t0) * 1000.0

        mismatches = sum(1 for a, b in zip(sam_matches, naive_matches) if a != b)
        assert mismatches == 0

        # Longest repeated substring for KV deduplication
        lrs_len, _ = sam.longest_repeated_substring()
        naive_trie_upper = (n * (n + 1)) // 2 + 1

        rows.append(
            {
                "N": n,
                "Q": num_queries,
                "sam_states": states,
                "state_bound_2N_minus_1": 2 * n - 1,
                "sam_edges": edges,
                "edge_bound_3N_minus_4": 3 * n - 4,
                "naive_trie_worst_nodes": naive_trie_upper,
                "sam_build_ms": round(sam_build_ms, 3),
                "sam_lookup_ms": round(sam_lookup_ms, 4),
                "naive_lookup_ms": round(naive_lookup_ms, 3),
                "lookup_speedup_x": round(naive_lookup_ms / max(sam_lookup_ms, 1e-6), 1),
                "mismatches_vs_naive": mismatches,
                "mean_pld_match_len": round(float(np.mean(sam_matches)), 2),
                "longest_repeated_span_tokens": lrs_len,
            }
        )
    return rows


def run_graveyard_checks() -> Dict[str, object]:
    """Demonstrate graveyard #3 (missing state-cloning bug in SAM)."""
    # Classic minimal counterexample: "abcb" -> tokens [1, 2, 3, 2]
    # Substring [1, 3] ("ac") does NOT exist in "abcb", or in "abcbc" -> check exact false accepts
    # On "abcb" = [1, 2, 3, 2], appending final 2 hits p=0 -> q=2 (len[q]=2 != len[p]+1=1).
    # Without cloning, state 2's transition on 3 gets inherited by suffix "b" from "ab" ->
    # Wait: even cleaner counterexample: "abcb" + "d"? Let's check "abb" or "aab" ->
    # On "abcbc" ([1,2,3,2,3]), without cloning, transitions from q get corrupted; let's test "abaab":
    # In "abcb" ([1,2,3,2]): state for "ab" has len=2, p=0 has len=0, edge(0,2)=state("ab")!
    # Wait: in "ab", edge(0, 2) = 2 (len=2). When we add 'b' again ("abb"):
    # p=2 (no 'b') -> edge(2,'b')=3, p=0 -> edge(0,'b')=2 (len[0]+1=1 != len[2]=2).
    # Without cloning, link[3]=2, and later if we add 'c' ("abbc"), wait:
    # Even simpler: check on "abcb" -> "c" follows "b" in "abcb" (at pos 2), so "bc" is valid,
    # while "bb" is NOT in "abcb". Actually on "abb" + "a" = "abba" ([1,2,2,1]):
    # In "ab" -> state 2 has edge(0,2)=2 (len=2). Add 'b' -> link[3]=2, edge(2,2)=3.
    # Now state 0 --2--> 2 --2--> 3 --2-->? No, 2 --2--> 3 means path "bb" (valid).
    # Add 'a' -> p=3 (no 'a'), edge(3,1)=4, p=link[3]=2 (no 'a'), edge(2,1)=4!
    # Now 0 --1--> 1 --2--> 2 --1--> 4 ("aba" ACCEPTED even though "aba" is NOT in "abba"!!).
    seq = [1, 2, 2, 1]  # "abba"
    sam = SuffixAutomaton().build(seq)
    buggy = BuggyNoCloneSAM()
    for t in seq:
        buggy.extend(t)
    false_sub = [1, 2, 1]  # "aba" is NOT a substring of "abba"
    sam_accepts_false = sam.longest_matching_suffix(false_sub)[0] == len(false_sub)
    buggy_accepts_false = buggy.accepts(false_sub)
    return {
        "test_string": "abba",
        "non_substring": "aba",
        "correct_sam_accepts_non_substring": sam_accepts_false,
        "buggy_no_clone_sam_accepts_non_substring": buggy_accepts_false,
    }


def run_all_experiments() -> Dict[str, object]:
    return {
        "pld_benchmarks": run_pld_benchmarks(),
        "graveyard_clone_bug": run_graveyard_checks(),
    }


def main() -> None:
    report = run_all_experiments()
    print("=== Online O(N) Suffix Automaton PLD & KV Deduplication Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
