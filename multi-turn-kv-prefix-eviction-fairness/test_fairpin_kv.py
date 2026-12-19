"""Pytest suite for FairPin-MultiTurnKV (Wave 32)."""

from __future__ import annotations

import math

from sim import (
    KVCacheSimulator,
    generate_deterministic_workload,
    jain_index,
    run_benchmark,
)
from verify import verify_lean_proofs


def test_lean4_proofs_compile_cleanly():
    n_theorems = verify_lean_proofs()
    assert n_theorems >= 8


def test_jain_index_math_properties():
    # Perfect equality -> 1.0
    assert math.isclose(jain_index([10.0, 10.0, 10.0, 10.0]), 1.0, rel_tol=1e-9)
    # Single monopolist among 4 tenants -> 1/4 = 0.25
    assert math.isclose(jain_index([100.0, 0.0, 0.0, 0.0]), 0.25, rel_tol=1e-9)
    # Lower bound check: min=128, max=256 => J >= (128/256)^2 = 0.25
    vals = [128.0, 128.0, 160.0, 256.0]
    assert jain_index(vals) >= (min(vals) / max(vals)) ** 2 - 1e-12
    assert jain_index(vals) <= 1.0 + 1e-12


def test_fairpin_zero_oom_and_hbm_capacity_invariant():
    events = generate_deterministic_workload(num_steps=120)
    sim = KVCacheSimulator(policy="fairpin", capacity_blocks=1024, num_tenants=8)
    metrics = sim.run(events)
    assert metrics.oom_rejections == 0
    assert len(sim.blocks) <= 1024


def test_unbounded_pin_suffers_severe_oom_starvation():
    res = run_benchmark(num_steps=160, capacity_blocks=1024)
    pin = res["unbounded_pin"]
    assert pin.oom_rejections > 150
    assert pin.jain_fairness_hit_rate < 0.40
    assert pin.avg_ttft_ms > 200.0


def test_fairpin_prevents_interactive_prefix_thrashing_vs_global_lru():
    res = run_benchmark(num_steps=240, capacity_blocks=1024)
    fp = res["fairpin"]
    lru = res["global_lru"]
    assert fp.interactive_prefix_hit_rate > lru.interactive_prefix_hit_rate + 0.20
    assert fp.interactive_p95_ttft_ms < lru.interactive_p95_ttft_ms
    assert fp.jain_fairness_hit_rate > lru.jain_fairness_hit_rate


def test_fairpin_work_conserving_beats_static_partition():
    res = run_benchmark(num_steps=240, capacity_blocks=1024)
    fp = res["fairpin"]
    stat = res["static_partition"]
    assert fp.avg_hbm_utilization > stat.avg_hbm_utilization + 0.25
    assert fp.elastic_prefix_hit_rate > stat.elastic_prefix_hit_rate + 0.15
    assert fp.overall_prefix_hit_rate > stat.overall_prefix_hit_rate + 0.15
    assert fp.avg_ttft_ms < stat.avg_ttft_ms


def test_determinism_across_repeated_runs():
    r1 = run_benchmark(num_steps=120, capacity_blocks=1024)
    r2 = run_benchmark(num_steps=120, capacity_blocks=1024)
    assert r1 == r2
