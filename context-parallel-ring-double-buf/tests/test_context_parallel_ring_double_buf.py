"""Unit and numerical-parity tests for `context-parallel-ring-double-buf/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulator import (
    RingCPConfig,
    choose_optimal_subchunks,
    exact_full_causal_attention_fp64,
    ring_zigzag_online_softmax_fp64,
    simulate_adaptive_chunk_ring,
    simulate_db_zigzag_ring,
    simulate_naive_contiguous_ring,
    simulate_singlebuf_sync_ring,
)


def test_exact_fp64_parity_db_zigzag():
    rng = np.random.default_rng(101)
    q = rng.standard_normal((128, 32))
    k = rng.standard_normal((128, 32))
    v = rng.standard_normal((128, 32))
    ref = exact_full_causal_attention_fp64(q, k, v)
    out, work = ring_zigzag_online_softmax_fp64(q, k, v, num_ranks=4, sub_chunks=1)
    rel_l2 = np.linalg.norm(out - ref) / np.linalg.norm(ref)
    assert rel_l2 < 1e-13
    assert len(set(work)) == 1


def test_exact_fp64_parity_adaptive_subchunk():
    rng = np.random.default_rng(202)
    q = rng.standard_normal((256, 16))
    k = rng.standard_normal((256, 16))
    v = rng.standard_normal((256, 16))
    ref = exact_full_causal_attention_fp64(q, k, v)
    out, work = ring_zigzag_online_softmax_fp64(q, k, v, num_ranks=8, sub_chunks=4)
    rel_l2 = np.linalg.norm(out - ref) / np.linalg.norm(ref)
    assert rel_l2 < 1e-13
    assert min(work) == max(work)


def test_double_buffer_hides_100pct_ib_latency():
    cfg = RingCPConfig()
    c1 = simulate_db_zigzag_ring(cfg)
    f1 = simulate_singlebuf_sync_ring(cfg)
    assert c1["overlap_efficiency"] == pytest.approx(1.0)
    assert c1["exposed_comm_ms"] == 0.0
    assert f1["overlap_efficiency"] == 0.0
    assert c1["step_ms"] < f1["step_ms"]


def test_contiguous_causal_imbalance_falsified():
    cfg = RingCPConfig(num_ranks=16)
    f2 = simulate_naive_contiguous_ring(cfg)
    c1 = simulate_db_zigzag_ring(cfg)
    assert f2["load_imbalance_x"] == pytest.approx(31.0 / 16.0)
    assert f2["step_ms"] > 1.9 * c1["step_ms"]


def test_adaptive_subchunk_reduces_staging_memory():
    cfg = RingCPConfig()
    c_star = choose_optimal_subchunks(cfg)
    assert c_star >= 4
    c1 = simulate_db_zigzag_ring(cfg)
    c2 = simulate_adaptive_chunk_ring(cfg)
    assert c2["kv_buf_mb"] == pytest.approx(c1["kv_buf_mb"] / c_star)
    assert c2["overlap_efficiency"] == pytest.approx(1.0)


def test_short_context_breaks_at_comm_bound():
    # Regime boundary: very short sequence (8K tokens across 16 ranks = 512 tokens/rank)
    # where IB latency + wire exceeds compute, exposing comm even with double-buffering.
    cfg_short = RingCPConfig(seq_len=8_192)
    c1 = simulate_db_zigzag_ring(cfg_short)
    assert c1["exposed_comm_ms"] > 0.0
    assert c1["overlap_efficiency"] < 1.0
