"""Unit and exactness parity tests for `batched-beam-search-trie-prune/`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import BatchedBeamTrieSim, LivePrefixTrieKV


def test_trie_refcount_gc_conservation() -> None:
    trie = LivePrefixTrieKV()
    n1 = trie.extend(trie.root, 10)
    n2 = trie.extend(n1, 20)
    n3 = trie.extend(n1, 21)
    assert trie.live_nodes == 4
    trie.release(n2)
    assert trie.live_nodes == 3  # n1 still alive because n3 references it
    trie.release(n3)
    assert trie.live_nodes == 2  # n1 still has its own handle
    trie.release(n1)
    assert trie.live_nodes == 1  # only root remains
    assert trie.conservation_ok()


def test_exact_parity_bnb_and_trie_vs_dense() -> None:
    sim = BatchedBeamTrieSim(batch_size=8, beam_width=6, max_steps=20, seed=11)
    _, ref = sim.run_policy("Naive-DenseCopy-BeamSearch")
    m_trie, _ = sim.run_policy("LivePrefixTrie-KVDedup", reference_outputs=ref)
    m_bnb, _ = sim.run_policy("Exact-BnB-Trie-BeamPrune", reference_outputs=ref)
    assert m_trie.exact_top_b_mismatches == 0
    assert m_bnb.exact_top_b_mismatches == 0
    assert m_bnb.max_score_abs_diff < 1e-12


def test_trie_cuts_peak_kv_below_memory_bound() -> None:
    sim = BatchedBeamTrieSim(batch_size=12, beam_width=8, max_steps=22, memory_bound_blocks=1100, seed=7)
    m_dense, ref = sim.run_policy("Naive-DenseCopy-BeamSearch")
    m_bnb, _ = sim.run_policy("Exact-BnB-Trie-BeamPrune", reference_outputs=ref)
    assert m_bnb.peak_kv_blocks < m_dense.peak_kv_blocks * 0.45
    assert m_bnb.within_memory_bound
    assert not m_dense.within_memory_bound


def test_bnb_reduces_expansions_without_losing_exactness() -> None:
    sim = BatchedBeamTrieSim(batch_size=12, beam_width=8, max_steps=22, seed=23)
    m_dense, ref = sim.run_policy("Naive-DenseCopy-BeamSearch")
    m_bnb, _ = sim.run_policy("Exact-BnB-Trie-BeamPrune", reference_outputs=ref)
    assert m_bnb.total_node_expansions < m_dense.total_node_expansions
    assert m_bnb.pruned_candidates > 0
    assert m_bnb.exact_top_b_mismatches == 0


def test_heuristic_gap_pruning_breaks_exactness() -> None:
    sim = BatchedBeamTrieSim(batch_size=16, beam_width=8, max_steps=22, seed=42)
    _, ref = sim.run_policy("Naive-DenseCopy-BeamSearch")
    m_heur, _ = sim.run_policy("Heuristic-ScoreGap-Prune", reference_outputs=ref)
    assert m_heur.exact_top_b_mismatches > 0
