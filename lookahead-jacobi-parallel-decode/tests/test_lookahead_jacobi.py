"""Unit and parity tests for lookahead-jacobi-parallel-decode."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulator import (
    B200_32B,
    H100_7B,
    DeterministicTargetLM,
    evaluate_all,
    make_code_workload,
    make_mixed_workload,
    run_adaptive_trie_lookahead,
    run_ar_baseline,
    run_d1_pure_jacobi_nopool,
    run_d2_unbounded_oversized_pool,
    run_d3_lossy_early_accept,
    run_jacobi_pool_lookahead,
    trie_unique_nodes,
)


def test_exact_greedy_parity_code():
    tokens, confs = make_code_workload(200)
    lm = DeterministicTargetLM(tokens, confs)
    jp = run_jacobi_pool_lookahead(lm, H100_7B)
    at = run_adaptive_trie_lookahead(lm, H100_7B)
    assert jp.mismatches == 0 and jp.exact_matches == 200
    assert at.mismatches == 0 and at.exact_matches == 200


def test_lossless_speedup_exceeds_2x_on_code():
    res = evaluate_all(H100_7B)["code"]
    assert res["jacobi_pool"].tokens_per_sec / res["ar"].tokens_per_sec >= 2.0
    assert res["adaptive_trie"].tokens_per_sec / res["ar"].tokens_per_sec >= 2.0


def test_adaptive_trie_beats_fixed_pool_on_mixed_workload():
    res = evaluate_all(H100_7B)["mixed"]
    assert res["adaptive_trie"].mismatches == 0
    assert res["adaptive_trie"].total_verify_tokens < res["jacobi_pool"].total_verify_tokens
    assert res["adaptive_trie"].tokens_per_sec > res["jacobi_pool"].tokens_per_sec


def test_trie_deduplication_strict_reduction():
    ngrams = [(10, 20, 30, 40), (10, 20, 30, 41), (10, 20, 50, 60)]
    raw = sum(len(g) for g in ngrams)
    assert trie_unique_nodes(ngrams) == 7
    assert trie_unique_nodes(ngrams) < raw


def test_dead_ends_falsified():
    tokens, confs = make_code_workload(200)
    lm = DeterministicTargetLM(tokens, confs)
    ar = run_ar_baseline(lm, H100_7B)
    jp = run_jacobi_pool_lookahead(lm, H100_7B)
    d1 = run_d1_pure_jacobi_nopool(lm, H100_7B)
    d2 = run_d2_unbounded_oversized_pool(lm, H100_7B)
    d3 = run_d3_lossy_early_accept(lm, H100_7B)

    assert d1.tokens_per_sec / ar.tokens_per_sec < 1.25
    assert d2.tokens_per_sec < jp.tokens_per_sec * 0.65
    assert d3.mismatches > 20


def test_b200_roofline_scaling():
    res = evaluate_all(B200_32B)["code"]
    assert res["jacobi_pool"].mismatches == 0
    assert res["jacobi_pool"].tokens_per_sec / res["ar"].tokens_per_sec >= 2.0
