"""Unit and exactness tests for Lab 4: structured-json-schema-jump-decode."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import build_structured_workload, run_benchmark


def test_exact_token_conservation():
    res = run_benchmark(seed=42)
    for m in res.values():
        assert m.total_forward_passes + m.zero_flop_jumped_tokens == m.total_tokens


def test_novel_decoders_exact_parity_and_zero_defects():
    res = run_benchmark(seed=42)
    for key in ("Lookahead-PrefixTrie-JumpSpec", "Coalesced-DFA-JumpForward-BatchedKV"):
        m = res[key]
        assert m.exact_output_parity
        assert m.kv_corrupted_outputs == 0
        assert m.bpe_boundary_mismatches == 0
        assert m.kv_exact_matches == 60


def test_prefix_trie_dominates_dfa_and_token_by_token():
    res = run_benchmark(seed=42)
    assert res["Lookahead-PrefixTrie-JumpSpec"].speedup_vs_token_by_token > 5.0
    assert res["Coalesced-DFA-JumpForward-BatchedKV"].speedup_vs_token_by_token > 3.1
    assert (
        res["Lookahead-PrefixTrie-JumpSpec"].total_forward_passes
        < res["Coalesced-DFA-JumpForward-BatchedKV"].total_forward_passes
    )


def test_skip_kv_corrupts_all_outputs():
    res = run_benchmark(seed=42)
    assert res["Naive-SkipKV-JumpForward"].kv_corrupted_outputs == 60
    assert not res["Naive-SkipKV-JumpForward"].exact_output_parity


def test_char_naive_causes_bpe_mismatches():
    res = run_benchmark(seed=42)
    assert res["CharNaive-Unaligned-Jump"].bpe_boundary_mismatches >= 250
    assert not res["CharNaive-Unaligned-Jump"].exact_output_parity


def test_workload_covers_json_xml_sql_deterministically():
    w1 = build_structured_workload(seed=42)
    w2 = build_structured_workload(seed=42)
    assert len(w1) == 60
    assert w1 == w2
    assert w1[0][0].text.startswith("{")
    assert w1[1][0].text.startswith("<order>")
    assert w1[2][0].text.startswith("SELECT ")
