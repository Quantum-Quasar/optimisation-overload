"""Unit and invariant tests for `kv-cache-semantic-lsh-routing/`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    SemanticKVRoutingFleetSim,
    exact_prefix_hash,
    generate_semantic_kv_trace,
    semantic_lsh_signature,
)


def test_trace_determinism() -> None:
    t1 = generate_semantic_kv_trace(num_requests=200, seed=7)
    t2 = generate_semantic_kv_trace(num_requests=200, seed=7)
    assert t1 == t2
    assert len(t1) == 200


def test_lsh_invariance_vs_exact_hash() -> None:
    base = tuple(range(100, 124))
    var_a = base + (501, 502, 503, 504, 9001, 9002, 9003, 9004)
    var_b = base + (601, 602, 603, 604, 9101, 9102, 9103, 9104)
    assert exact_prefix_hash(var_a) != exact_prefix_hash(var_b)
    matches = 0
    for cid in range(30):
        sem = tuple(cid * 1000 + i for i in range(24))
        a = sem + tuple(100_000 + cid * 100 + j for j in range(4)) + (1, 2, 3, 4)
        b = sem + tuple(100_000 + cid * 100 + 10 + j for j in range(4)) + (5, 6, 7, 8)
        if semantic_lsh_signature(a) == semantic_lsh_signature(b):
            matches += 1
    assert matches >= 20, f"Expected >=20/30 LSH semantic collisions, got {matches}"


def test_kv_capacity_conservation() -> None:
    trace = generate_semantic_kv_trace(num_requests=400, seed=11)
    sim = SemanticKVRoutingFleetSim(num_replicas=104, kv_capacity_blocks=64)
    for pol in (
        "Semantic-LSH-ConsistentHash",
        "LocalityAware-Po2C-LB",
        "RoundRobin-PrefixBlind",
        "Greedy-ExactHash-NoCap",
        "ExactHash-BoundedLoad",
    ):
        m = sim.run_trace(trace, pol)
        assert m.kv_capacity_invariant_ok
        assert 0.0 <= m.global_prefix_hit_rate <= 1.0


def test_po2c_beats_round_robin_and_greedy() -> None:
    trace = generate_semantic_kv_trace(num_requests=1200, seed=99)
    sim = SemanticKVRoutingFleetSim(num_replicas=128, kv_capacity_blocks=192)
    m_po2c = sim.run_trace(trace, "LocalityAware-Po2C-LB")
    m_rr = sim.run_trace(trace, "RoundRobin-PrefixBlind")
    m_greedy = sim.run_trace(trace, "Greedy-ExactHash-NoCap")
    assert m_po2c.global_prefix_hit_rate > m_rr.global_prefix_hit_rate * 2.5
    assert m_po2c.p99_ttft_ms < m_greedy.p99_ttft_ms


def test_bounded_load_caps_skew() -> None:
    trace = generate_semantic_kv_trace(num_requests=1200, zipf_alpha=1.25, seed=13)
    sim = SemanticKVRoutingFleetSim(num_replicas=128, load_cap_eps=0.35)
    m_lsh = sim.run_trace(trace, "Semantic-LSH-ConsistentHash")
    m_greedy = sim.run_trace(trace, "Greedy-ExactHash-NoCap")
    assert m_lsh.max_to_mean_load_ratio < m_greedy.max_to_mean_load_ratio
    assert m_lsh.max_to_mean_load_ratio <= 2.0
