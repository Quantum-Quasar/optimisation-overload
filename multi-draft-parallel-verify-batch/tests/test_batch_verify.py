"""Unit and parity tests for Lab 3: multi-draft-parallel-verify-batch."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    BatchSpecConfig,
    allocate_calibrated_k,
    allocate_waterfill_k,
    build_heterogeneous_sessions,
    run_benchmark,
    verify_exact_rejection_sampling_tvd,
)


def test_exact_rejection_sampling_tvd_zero():
    assert verify_exact_rejection_sampling_tvd(seed=42) < 1e-14


def test_waterfill_respects_ridge_and_monotonicity_in_alpha():
    cfg = BatchSpecConfig()
    sessions = build_heterogeneous_sessions(cfg)
    ks = allocate_waterfill_k(sessions, cfg)
    assert sum(k + 1 for k in ks) <= cfg.ridge_tokens
    # Code/JSON (a=0.88) gets strictly more draft tokens than Tech QA (0.62) > Creative (0.25)
    assert ks[0] > ks[8] > ks[16]


def test_calibrated_k_stays_under_ridge():
    cfg = BatchSpecConfig()
    ks = allocate_calibrated_k(build_heterogeneous_sessions(cfg), cfg)
    assert sum(k + 1 for k in ks) <= cfg.ridge_tokens


def test_novel_methods_beat_all_baselines():
    res = run_benchmark(seed=42)
    wf = res["Dynamic-MarginalYield-Waterfill"]
    rag = res["Ragged-HeteroK-RidgePacked-Verify"]
    assert wf.throughput_tok_per_s > res["Uniform-MaxK-Padded-Verify"].throughput_tok_per_s
    assert rag.throughput_tok_per_s > res["Uniform-MaxK-Padded-Verify"].throughput_tok_per_s
    assert wf.throughput_tok_per_s > 2.0 * res["NoSpec-Autoregressive-Batch"].throughput_tok_per_s


def test_serialized_is_slower_than_nospec():
    res = run_benchmark(seed=42)
    assert res["Serialized-PerClass-Verify"].throughput_tok_per_s < res["NoSpec-Autoregressive-Batch"].throughput_tok_per_s


def test_deterministic_seed_replay():
    r1 = run_benchmark(seed=123)
    r2 = run_benchmark(seed=123)
    assert r1["Dynamic-MarginalYield-Waterfill"].total_committed_tokens == r2["Dynamic-MarginalYield-Waterfill"].total_committed_tokens
