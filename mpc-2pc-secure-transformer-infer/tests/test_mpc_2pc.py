"""Unit and cryptographic-parity tests for mpc-2pc-secure-transformer-infer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    MOD,
    WANConfig,
    additive_share,
    evaluate_transformer_2pc,
    gc_relu_2pc,
    matrix_beaver_matmul_2pc,
    reconstruct,
    run_benchmark,
    to_ring,
    verify_crypto_exactness,
)


def test_additive_secret_sharing_exact():
    rng = np.random.default_rng(1)
    x = to_ring(rng.normal(0.0, 2.0, size=(16, 16)))
    x0, x1 = additive_share(x, rng)
    assert np.array_equal(reconstruct(x0, x1), x)


def test_matrix_beaver_matmul_exact_ring_parity():
    rng = np.random.default_rng(2)
    x = to_ring(rng.normal(0.0, 0.5, size=(6, 12)))
    w = to_ring(rng.normal(0.0, 0.5, size=(12, 8)))
    x0, x1 = additive_share(x, rng)
    w0, w1 = additive_share(w, rng)
    y0, y1, rounds, _ = matrix_beaver_matmul_2pc(x0, x1, w0, w1, rng)
    assert rounds == 1
    assert np.array_equal(reconstruct(y0, y1), np.mod(x @ w, MOD))


def test_gc_relu_exact_parity_and_constant_rounds():
    rng = np.random.default_rng(3)
    arr = np.array([-3.5, -0.01, 0.0, 0.25, 4.75])
    xr = to_ring(arr)
    x0, x1 = additive_share(xr, rng)
    y0, y1, rounds, _ = gc_relu_2pc(x0, x1, rng)
    assert rounds == 2
    y_rec = reconstruct(y0, y1)
    expected = to_ring(np.maximum(0.0, arr))
    assert np.array_equal(y_rec, expected)


def test_fused_qkv_exactness_and_3x_input_savings():
    res = verify_crypto_exactness(seed=42)
    assert res["ring_mismatches"] == 0
    assert res["fp64_rel_l2_err"] < 1e-4
    assert res["qkv_input_opening_reduction_x"] == 3.0


def test_wan_latency_beats_gmw_scalar_and_gc_matmul():
    costs = evaluate_transformer_2pc(num_layers=12, seq_len=64, d_model=256, wan=WANConfig(rtt_ms=40.0, bandwidth_mbps=200.0))
    assert costs["hybrid"].total_latency_ms < costs["f1_gmw"].total_latency_ms
    assert costs["hybrid"].total_latency_ms < costs["f2_scalar"].total_latency_ms
    assert costs["hybrid"].online_bytes < costs["f3_gc_matmul"].online_bytes / 1e5


def test_benchmark_deterministic():
    r1 = run_benchmark(seed=42)
    r2 = run_benchmark(seed=42)
    assert r1["exact"] == r2["exact"]
    assert r1["costs"]["hybrid"] == r2["costs"]["hybrid"]
