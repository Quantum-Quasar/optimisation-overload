"""Unit and bound-verification tests for `hierarchical-kv-eviction-heavyhitter/`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    O1BucketHHEvictor,
    generate_realistic_attention_workload,
    run_naive_linear_scan_h2o,
    run_sink_only_streaming,
    run_sliding_window_no_sink,
    run_tiered_shhr_o1,
)


def test_o1_bucket_evictor_capacity_and_constant_ops():
    ev = O1BucketHHEvictor(capacity=64, num_buckets=32, s_min=1e-4)
    for t in range(500):
        ev.insert_and_evict_if_full(t, float((t % 17) + 1) * 0.1)
    assert ev.size == 64
    assert len(ev.active_tokens()) == 64
    # Strictly O(1) per step: <= 5 ops per insertion
    assert ev.ops <= 5 * 500


def test_exact_tvd_identity_and_l2_certificate():
    cum, probs, vals, _, needles = generate_realistic_attention_workload(seq_len=2048, seed=7)
    res = run_tiered_shhr_o1(cum, probs, vals, needles, budget=256, m_sink=4, m_rec=128)
    assert abs(res.tvd - res.evicted_mass) < 1e-13
    assert res.l2_output_err <= res.certified_l2_bound + 1e-12


def test_sinks_and_needles_retained_by_tiered_shhr():
    cum, probs, vals, sinks, needles = generate_realistic_attention_workload(seq_len=4096, seed=13)
    res = run_tiered_shhr_o1(cum, probs, vals, needles, budget=384, m_sink=4, m_rec=192)
    ret_set = set(res.retained_indices.tolist())
    assert all(int(s) in ret_set for s in sinks)
    assert res.needle_recall == 1.0
    assert res.tvd < 0.05


def test_sliding_window_fifo_fails_catastrophically():
    _, probs, vals, _, needles = generate_realistic_attention_workload(seq_len=4096, seed=42)
    fifo = run_sliding_window_no_sink(probs, vals, needles, budget=256)
    assert fifo.tvd > 0.60
    assert fifo.needle_recall == 0.0


def test_sink_only_streaming_misses_distant_needles():
    _, probs, vals, _, needles = generate_realistic_attention_workload(seq_len=4096, seed=42)
    sink_only = run_sink_only_streaming(probs, vals, needles, budget=256, m_sink=4)
    assert sink_only.needle_recall == 0.0
    assert sink_only.tvd > 0.25


def test_o1_bucket_beats_linear_scan_h2o_ops_with_near_parity_mass():
    cum, probs, vals, _, needles = generate_realistic_attention_workload(seq_len=4096, seed=99)
    r_o1 = run_tiered_shhr_o1(cum, probs, vals, needles, budget=512, m_sink=4, m_rec=256)
    r_lin = run_naive_linear_scan_h2o(cum, probs, vals, needles, budget=512, m_sink=4, m_rec=256)
    assert r_lin.metadata_ops / r_o1.metadata_ops > 30.0
    assert abs(r_o1.tvd - r_lin.tvd) < 0.015
