"""Unit and parity tests for `sliding-window-sink-ring-buffer`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    SwaConfig,
    dead_end_naive_ring_no_sinks_fp64,
    evaluate_config,
    power_of_two_bitmask_ringflash_fp64,
    reference_swa_sink_decode_fp64,
    splitring_sink_window_kv_fp64,
    verify_numerical_parity,
)


def test_exact_fp64_parity_both_algorithms() -> None:
    res = verify_numerical_parity(seed=123)
    assert res["a1_max_err"] < 1e-12
    assert res["a2_max_err"] < 1e-12
    assert res["a1_copies"] == 0
    assert res["a2_copies"] == 0


def test_wraparound_multiple_revolutions() -> None:
    rng = np.random.default_rng(7)
    T, D, S, W = 130, 16, 4, 8  # > 15 full ring revolutions
    q = rng.standard_normal((T, D))
    k = rng.standard_normal((T, D))
    v = rng.standard_normal((T, D))
    ref = reference_swa_sink_decode_fp64(q, k, v, S, W)
    out1, _ = splitring_sink_window_kv_fp64(q, k, v, S, W)
    out2, _ = power_of_two_bitmask_ringflash_fp64(q, k, v, S, W)
    assert np.max(np.abs(out1 - ref)) < 1e-12
    assert np.max(np.abs(out2 - ref)) < 1e-12


def test_dead_end_d3_sink_collapse_falsified() -> None:
    rng = np.random.default_rng(99)
    T, D, S, W = 64, 16, 4, 16
    q = rng.standard_normal((T, D))
    k = rng.standard_normal((T, D))
    v = rng.standard_normal((T, D))
    k[:S] *= 8.0
    v[:S] += 4.0
    ref = reference_swa_sink_decode_fp64(q, k, v, S, W)
    d3 = dead_end_naive_ring_no_sinks_fp64(q, k, v, W)
    assert float(np.max(np.abs(d3[S + W :] - ref[S + W :]))) > 0.2


def test_dead_end_d1_memmove_overhead_falsified() -> None:
    cfg = SwaConfig("Test-64K", seq_len=65536, window_size=4096, sink_tokens=4, num_kv_heads=8, num_q_heads=32, head_dim=128, batch_size=8)
    m = evaluate_config(cfg)
    assert m["alg2"].copy_bytes_per_step == 0
    assert m["d1"].copy_bytes_per_step > 0
    assert m["d1"].step_latency_us / m["alg2"].step_latency_us >= 2.0


def test_dead_end_d2_unbounded_memory_blowup() -> None:
    cfg = SwaConfig("Test-128K", seq_len=131072, window_size=8192, sink_tokens=8, num_kv_heads=8, num_q_heads=64, head_dim=128, batch_size=4)
    m = evaluate_config(cfg)
    assert m["d2"].kv_footprint_bytes / m["alg2"].kv_footprint_bytes > 15.0
    assert m["alg2"].step_latency_us < m["d2"].step_latency_us


def test_non_power_of_two_window_alg1() -> None:
    rng = np.random.default_rng(11)
    T, D, S, W = 50, 16, 3, 10  # non-power-of-two window
    q = rng.standard_normal((T, D))
    k = rng.standard_normal((T, D))
    v = rng.standard_normal((T, D))
    ref = reference_swa_sink_decode_fp64(q, k, v, S, W)
    out1, copies = splitring_sink_window_kv_fp64(q, k, v, S, W)
    assert copies == 0
    assert np.max(np.abs(out1 - ref)) < 1e-12
