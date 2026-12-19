"""Thorough pytest suite for `sliding-window-sink-hybrid-attn` (`SinkAnchor-StreamKV`)."""

from __future__ import annotations

import pytest

from sim import (
    DEFAULT_HW,
    _simulate_anchor_pool,
    build_streaming_workload,
    evaluate_method,
    run_benchmark_sweep,
)


@pytest.mark.parametrize("T", [2048, 8192, 32768, 131072, 524288])
def test_constant_kv_cache_ceiling(T: int):
    wl = build_streaming_workload(T=T, seed=2026)
    res = evaluate_method(wl, "sink_anchor_streamkv")
    assert res["cache_tokens"] == 2048.0
    assert res["kv_hbm_mb"] == 256.0
    assert res["decode_us"] == pytest.approx(DEFAULT_HW.decode_kv_latency_us(2048), rel=1e-3)


@pytest.mark.parametrize("T", [8192, 32768, 131072, 524288])
def test_sink_anchor_100pct_niah_and_ppl_parity(T: int):
    wl = build_streaming_workload(T=T, seed=2026)
    full = evaluate_method(wl, "full_attention")
    sa = evaluate_method(wl, "sink_anchor_streamkv")
    assert sa["niah_recall"] == 1.0
    assert sa["ppl_proxy"] <= full["ppl_proxy"] * 1.005


def test_512k_hbm_compression_and_decode_speedup():
    wl = build_streaming_workload(T=524288, seed=2026)
    full = evaluate_method(wl, "full_attention")
    sa = evaluate_method(wl, "sink_anchor_streamkv")
    assert full["kv_hbm_mb"] == 65536.0
    assert sa["kv_hbm_mb"] == 256.0
    assert sa["hbm_compression_x"] == 256.0
    assert full["decode_us"] / sa["decode_us"] == pytest.approx(256.0, rel=1e-3)


def test_pure_sliding_window_sink_eviction_ppl_blowup():
    wl = build_streaming_workload(T=32768, seed=2026)
    psw = evaluate_method(wl, "pure_sliding_window")
    assert psw["niah_recall"] == 0.0
    assert psw["ppl_proxy"] > 1000.0


def test_sink_only_streamingllm_stabilizes_ppl_but_misses_needles():
    wl = build_streaming_workload(T=131072, seed=2026)
    sllm = evaluate_method(wl, "sink_only_streamingllm")
    assert sllm["niah_recall"] == 0.0
    assert sllm["local_mse"] < 1e-3
    assert sllm["ppl_proxy"] < 12.0


def test_periodic_only_anchors_miss_off_stride_needles():
    wl = build_streaming_workload(T=524288, seed=2026)
    per = evaluate_method(wl, "periodic_only_anchors")
    assert per["niah_recall"] <= 0.10


def test_fifo_anchor_pool_evicts_early_needles_under_distractors():
    wl = build_streaming_workload(T=524288, seed=2026)
    fifo = evaluate_method(wl, "fifo_anchor_pool")
    assert fifo["niah_recall"] == 0.0


def test_salience_heap_retains_all_needles_strictly_within_capacity():
    wl = build_streaming_workload(T=524288, num_needles=16, num_distractors=1200, seed=2026)
    retained, total_tok = _simulate_anchor_pool(
        wl, S=4, W=1020, A_periodic=256, A_salience=768, eviction_policy="salience_heap"
    )
    assert len(retained) == 16
    assert total_tok <= 2048


def test_benchmark_sweep_determinism():
    r1 = run_benchmark_sweep(lengths=(2048, 32768))
    r2 = run_benchmark_sweep(lengths=(2048, 32768))
    assert r1 == r2
