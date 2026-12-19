"""Unit and parity tests for `retrieval-augmented-spec-decoding/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    CorpusSuffixTrieREST,
    OnlineSuffixAutomaton,
    compute_tvd,
    exact_lossless_rejection_marginal,
    expected_speculative_speedup,
    linear_scan_prompt_lookup,
    lossy_greedy_accept_marginal,
)


def test_sam_linear_state_bound_and_exact_retrieval():
    seq = [1, 2, 3, 4, 5, 6, 7, 8] + [99] * 500
    sam = OnlineSuffixAutomaton()
    sam.extend_many(seq)
    assert len(sam.states) <= 2 * len(seq) - 1
    draft = sam.propose_draft([1, 2, 3], gamma=4)
    assert draft == [4, 5, 6, 7]


def test_corpus_trie_rest_proposes_ranked_branches():
    corpus = [1, 2, 3, 10, 11, 12] * 5 + [1, 2, 3, 20, 21, 22] * 2
    trie = CorpusSuffixTrieREST(max_ngram=6)
    trie.index_corpus(corpus)
    branches = trie.propose_draft_tree([1, 2, 3], branch_width=2, gamma=3)
    assert len(branches) == 2
    assert branches[0] == [10, 11, 12]
    assert branches[1] == [20, 21, 22]


def test_exact_lossless_rejection_sampling_zero_tvd():
    rng = np.random.default_rng(7)
    for _ in range(25):
        p = rng.dirichlet(np.ones(12))
        q = rng.dirichlet(np.ones(12))
        out = exact_lossless_rejection_marginal(p, q)
        assert compute_tvd(out, p) < 1e-14


def test_f2_lossy_greedy_accept_breaks_exactness():
    p = np.array([0.06, 0.44, 0.30, 0.20], dtype=np.float64)
    q = np.array([0.85, 0.05, 0.05, 0.05], dtype=np.float64)
    out = lossy_greedy_accept_marginal(p, q, tau_accept=0.05)
    assert compute_tvd(out, p) > 0.20


def test_f1_linear_scan_overhead_vs_sam():
    history = [5, 6, 7, 8, 9, 10] + [42] * 2000
    sam = OnlineSuffixAutomaton()
    sam.extend_many(history)
    sam_ops_before = sam.lookup_ops
    d_sam = sam.propose_draft([5, 6, 7], gamma=3)
    sam_ops = sam.lookup_ops - sam_ops_before
    d_lin, lin_ops = linear_scan_prompt_lookup(history, [5, 6, 7], gamma=3)
    assert d_sam == d_lin == [8, 9, 10]
    assert lin_ops > sam_ops * 100


def test_f3_unbounded_gamma_causes_net_slowdown():
    s_good = expected_speculative_speedup(alpha=0.80, gamma=5, verif_cost_per_tok=0.04)
    s_bad = expected_speculative_speedup(alpha=0.25, gamma=32, verif_cost_per_tok=0.06)
    assert s_good > 3.0
    assert s_bad < 0.6
