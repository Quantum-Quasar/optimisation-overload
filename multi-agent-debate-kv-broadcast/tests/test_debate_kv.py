"""Unit and parity tests for multi-agent-debate-kv-broadcast."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    DebateConfig,
    compute_debate_costs,
    dense_attention_reference,
    multicast_kv_attention,
    simulate_consensus_early_stopping,
)


def test_multicast_attention_exact_fp64_parity() -> None:
    rng = np.random.default_rng(7)
    q = rng.standard_normal((12, 32))
    k_s = rng.standard_normal((128, 32))
    v_s = rng.standard_normal((128, 32))
    k_p = rng.standard_normal((12, 16, 32))
    v_p = rng.standard_normal((12, 16, 32))
    ref = dense_attention_reference(q, k_s, v_s, k_p, v_p)
    got = multicast_kv_attention(q, k_s, v_s, k_p, v_p)
    assert np.max(np.abs(ref - got)) < 1e-13


def test_multicast_attention_extreme_logits_stability() -> None:
    rng = np.random.default_rng(11)
    q = rng.standard_normal((8, 64)) * 12.0
    k_s = rng.standard_normal((64, 64)) * 12.0
    v_s = rng.standard_normal((64, 64))
    k_p = rng.standard_normal((8, 8, 64)) * 12.0
    v_p = rng.standard_normal((8, 8, 64))
    ref = dense_attention_reference(q, k_s, v_s, k_p, v_p)
    got = multicast_kv_attention(q, k_s, v_s, k_p, v_p)
    assert np.all(np.isfinite(got))
    assert np.max(np.abs(ref - got)) < 1e-12


def test_multicast_achieves_over_10x_token_and_kv_reduction() -> None:
    cfg = DebateConfig(num_agents=16, num_rounds=4, prompt_len=4096, persona_len=64, gen_per_agent=128)
    costs = compute_debate_costs(cfg, avg_stop_round=1.5, avg_active_agents_last_round=8.0)
    assert costs["algo1_vs_f1_token_reduction_x"] > 10.0
    assert costs["algo1_vs_f1_kv_reduction_x"] > 10.0
    assert costs["algo2_vs_f1_token_reduction_x"] > costs["algo1_vs_f1_token_reduction_x"]


def test_sprt_early_stop_preserves_consensus_and_beats_f2() -> None:
    sim = simulate_consensus_early_stopping(num_queries=1000, num_agents=16, num_rounds=4, seed=99)
    assert sim["algo2_vs_full_parity"] >= 0.99
    assert sim["algo2_accuracy"] > sim["f2_accuracy"] + 0.08
    assert sim["algo2_eval_reduction_x"] > 2.0


def test_f3_verbatim_transcript_kv_exceeds_compressed_multicast() -> None:
    cfg = DebateConfig(num_agents=16, num_rounds=6, prompt_len=4096, persona_len=64, gen_per_agent=256)
    costs = compute_debate_costs(cfg, avg_stop_round=1.5, avg_active_agents_last_round=8.0)
    assert costs["f3_peak_kv_gb"] > costs["algo1_peak_kv_gb"]
    assert costs["f1_peak_kv_gb"] > 10.0 * costs["algo1_peak_kv_gb"]
