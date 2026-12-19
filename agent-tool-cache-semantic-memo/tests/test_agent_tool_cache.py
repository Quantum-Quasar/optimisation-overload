"""Unit and parity tests for agent-tool-cache-semantic-memo."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import FleetCacheConfig, run_full_benchmark


def test_deterministic_reproducibility():
    cfg = FleetCacheConfig(num_calls=400)
    r1 = run_full_benchmark(cfg)
    r2 = run_full_benchmark(cfg)
    assert r1["algo2"].cache_hits == r2["algo2"].cache_hits
    assert r1["algo2"].stale_hits == r2["algo2"].stale_hits


def test_epoch_versioned_semmemo_zero_workspace_staleness_and_high_savings():
    res = run_full_benchmark()
    a2 = res["algo2"]
    assert a2.side_effect_violations == 0
    assert a2.semantic_false_positives == 0
    assert a2.workspace_stale_hits == 0
    assert a2.latency_reduction_pct >= 55.0
    assert a2.cost_reduction_pct >= 60.0


def test_epoch_invalidation_beats_ttl_only_on_exact_hits():
    res = run_full_benchmark()
    assert res["algo2"].exact_hit_rate > res["algo1"].exact_hit_rate
    assert res["algo2"].stale_hits <= res["algo1"].stale_hits * 0.15


def test_exact_string_cache_low_exact_hit_and_high_staleness():
    res = run_full_benchmark()
    f1 = res["f1"]
    assert f1.exact_hit_rate < 0.25
    assert f1.stale_hits >= 300


def test_aggressive_unbounded_cache_corrupts_semantics_and_mutations():
    res = run_full_benchmark()
    f2 = res["f2"]
    assert f2.semantic_false_positives >= 150
    assert f2.side_effect_violations >= 100
