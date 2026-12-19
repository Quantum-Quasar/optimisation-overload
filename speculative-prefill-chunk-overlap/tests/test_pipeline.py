"""Unit and invariant tests for `speculative-prefill-chunk-overlap/`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import SpecPrefillPipelineSim, generate_mixed_workload


def test_workload_determinism() -> None:
    w1 = generate_mixed_workload(num_prefills=6, num_chats=10, seed=17)
    w2 = generate_mixed_workload(num_prefills=6, num_chats=10, seed=17)
    assert w1 == w2
    assert len(w1.prefills) == 6
    assert len(w1.chats) == 10


def test_token_conservation_all_policies() -> None:
    w = generate_mixed_workload(num_prefills=8, num_chats=16, seed=9)
    sim = SpecPrefillPipelineSim()
    for pol in (
        "StallFree-SpecChunk-Overlap",
        "Adaptive-TokenBudget-Piggyback",
        "PrefillFirst-NonChunked-FCFS",
        "FixedLargeChunk-NoSpec",
        "NaiveSpec-SerializedLargeChunk",
    ):
        m = sim.run_workload(w, pol)
        assert m.token_conservation_ok
        assert m.total_decode_tokens_done == 16 * 64


def test_zero_slo_violations_for_novel_pipelines() -> None:
    w = generate_mixed_workload(num_prefills=10, num_chats=20, seed=21)
    sim = SpecPrefillPipelineSim(itl_slo_ms=35.0)
    m_ov = sim.run_workload(w, "StallFree-SpecChunk-Overlap")
    m_ad = sim.run_workload(w, "Adaptive-TokenBudget-Piggyback")
    assert m_ov.itl_slo_violation_rate == 0.0
    assert m_ad.itl_slo_violation_rate == 0.0
    assert m_ad.p99_itl_ms <= 35.0


def test_adaptive_improves_prefill_ttft_over_static_small() -> None:
    w = generate_mixed_workload(num_prefills=12, num_chats=24, seed=42)
    sim = SpecPrefillPipelineSim(itl_slo_ms=35.0)
    m_ov = sim.run_workload(w, "StallFree-SpecChunk-Overlap")
    m_ad = sim.run_workload(w, "Adaptive-TokenBudget-Piggyback")
    assert m_ad.mean_prefill_ttft_ms < m_ov.mean_prefill_ttft_ms


def test_fcfs_and_naive_spec_violate_slo() -> None:
    w = generate_mixed_workload(num_prefills=10, num_chats=20, seed=55)
    sim = SpecPrefillPipelineSim(itl_slo_ms=35.0)
    m_fcfs = sim.run_workload(w, "PrefillFirst-NonChunked-FCFS")
    m_naive = sim.run_workload(w, "NaiveSpec-SerializedLargeChunk")
    assert m_fcfs.p99_itl_ms > 200.0
    assert m_naive.itl_slo_violation_rate > 0.2
