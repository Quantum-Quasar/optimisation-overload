"""Unit and numerical-parity tests for `zero-copy-pinned-uva-kv-streaming`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    LongCtxShape,
    hybrid_hbm_uva_attention_fp64,
    model_hardware_metrics,
    reference_full_attention_fp64,
    uva_ring_streamed_attention_fp64,
    verify_numerical_parity,
)


def test_exact_fp64_parity_needle_in_haystack():
    p = verify_numerical_parity(seed=73)
    assert p["a1_max_err"] < 1e-13
    assert p["a2_max_err"] < 1e-13


def test_non_divisible_sequence_length_streaming():
    rng = np.random.default_rng(17)
    q = rng.standard_normal(32)
    K = rng.standard_normal((317, 32))
    V = rng.standard_normal((317, 32))
    y_ref = reference_full_attention_fp64(q, K, V)
    y_a1 = uva_ring_streamed_attention_fp64(q, K, V, tile_size=64)
    y_a2, hbm_t, pcie_t = hybrid_hbm_uva_attention_fp64(q, K, V, {0, 4}, tile_size=64)
    assert np.max(np.abs(y_a1 - y_ref)) < 1e-13
    assert np.max(np.abs(y_a2 - y_ref)) < 1e-13
    assert hbm_t == 2 and pcie_t == 3


def test_4m_context_eliminates_192gb_hbm_oom():
    s = LongCtxShape("Test-4M", 4 * 1024 * 1024, 80, 8, 128, 4096, 0.20)
    m = model_hardware_metrics(s)
    assert m["d1"].oom_192gb is True
    assert m["alg1"].oom_192gb is False
    assert m["alg2"].oom_192gb is False
    assert m["alg1"].gpu_hbm_kv_bytes < 1024**3


def test_overlapped_uva_beats_sync_memcpy_dead_end():
    s = LongCtxShape("Test-4M", 4 * 1024 * 1024, 80, 8, 128, 4096, 0.20)
    m = model_hardware_metrics(s)
    assert m["d2"].layer_decode_ms / m["alg1"].layer_decode_ms >= 1.15


def test_pinned_uva_beats_pageable_bounce_by_over_4x():
    s = LongCtxShape("Test-8M", 8 * 1024 * 1024, 80, 8, 128, 4096, 0.15)
    m = model_hardware_metrics(s)
    assert m["d3"].layer_decode_ms / m["alg1"].layer_decode_ms >= 4.0


def test_hybrid_tier_reduces_pcie_traffic_and_latency():
    s = LongCtxShape("Test-4M-Hot50", 4 * 1024 * 1024, 80, 8, 128, 4096, 0.50)
    m = model_hardware_metrics(s)
    assert m["alg2"].pcie_bytes_per_layer < m["alg1"].pcie_bytes_per_layer
    assert m["alg2"].layer_decode_ms < m["alg1"].layer_decode_ms
