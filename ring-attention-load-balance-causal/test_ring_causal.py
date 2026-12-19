"""Pytest test suite for `ring-attention-load-balance-causal` (9 thorough tests)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from sim import (  # noqa: E402
    DEFAULT_CLUSTER,
    generate_packed_doc_lengths,
    run_sweep,
    simulate_ring_attention,
)


@pytest.mark.parametrize("n_gpus,seq_len", [(8, 32768), (16, 131072), (64, 524288), (128, 1048576)])
def test_exact_causal_flop_conservation(n_gpus: int, seq_len: int):
    """Total causal FLOPs across all N GPUs must be identical across all partitioning strategies."""
    naive = simulate_ring_attention(n_gpus, seq_len, "naive_contiguous", "single_doc")
    strip = simulate_ring_attention(n_gpus, seq_len, "unpacked_striped", "single_doc")
    zz = simulate_ring_attention(n_gpus, seq_len, "zigzag_ring_causal", "single_doc")

    expected_total = 0.5 * (seq_len * seq_len) * 4.0 * DEFAULT_CLUSTER.num_q_heads * DEFAULT_CLUSTER.head_dim
    assert np.isclose(sum(naive.per_gpu_flops), expected_total, rtol=1e-12)
    assert np.isclose(sum(strip.per_gpu_flops), expected_total, rtol=1e-12)
    assert np.isclose(sum(zz.per_gpu_flops), expected_total, rtol=1e-12)


def test_zigzag_exact_balance_single_doc():
    """ZigZag-RingCausal must achieve exact 1.0000x balance (zero variance across all ranks) on single-doc."""
    for n_gpus, seq_len in [(8, 32768), (32, 262144), (128, 1048576)]:
        zz = simulate_ring_attention(n_gpus, seq_len, "zigzag_ring_causal", "single_doc")
        assert np.isclose(zz.imbalance_ratio, 1.0, atol=1e-12)
        assert max(zz.per_gpu_flops) == pytest.approx(min(zz.per_gpu_flops), rel=1e-12)


def test_naive_contiguous_exact_2_minus_1_over_n_imbalance():
    """Naive contiguous imbalance on single-doc must match exact closed form (2 - 1/N)."""
    for n_gpus in [8, 16, 32, 64, 128]:
        res = simulate_ring_attention(n_gpus, n_gpus * 8192, "naive_contiguous", "single_doc")
        expected_imb = 2.0 - 1.0 / n_gpus
        assert np.isclose(res.imbalance_ratio, expected_imb, rtol=1e-12)
        assert res.per_gpu_flops[-1] / res.per_gpu_flops[0] == pytest.approx(2 * n_gpus - 1, rel=1e-12)


def test_packed_sequence_flop_conservation_and_lpt_balance():
    """On heterogeneous packed sequences, FLOPs are conserved and ZigZag-RingCausal achieves <1.05x imbalance."""
    for n_gpus, seq_len in [(8, 32768), (16, 131072), (64, 524288), (128, 1048576)]:
        naive = simulate_ring_attention(n_gpus, seq_len, "naive_contiguous", "heterogeneous_packed")
        strip = simulate_ring_attention(n_gpus, seq_len, "unpacked_striped", "heterogeneous_packed")
        zz = simulate_ring_attention(n_gpus, seq_len, "zigzag_ring_causal", "heterogeneous_packed")

        assert np.isclose(sum(naive.per_gpu_flops), sum(zz.per_gpu_flops), rtol=1e-10)
        assert np.isclose(sum(strip.per_gpu_flops), sum(zz.per_gpu_flops), rtol=1e-10)
        assert zz.imbalance_ratio < 1.05
        assert naive.imbalance_ratio > 2.2
        assert strip.imbalance_ratio > 1.25


def test_comm_compute_overlap_hides_100pct_single_doc():
    """Double-buffered async overlap hides 100% of KV ring P2P transfers on single-doc and beats non-overlapped."""
    zz_ov = simulate_ring_attention(128, 1048576, "zigzag_ring_causal", "single_doc", overlap_enabled=True)
    zz_no = simulate_ring_attention(128, 1048576, "zigzag_ring_causal", "single_doc", overlap_enabled=False)

    assert zz_ov.comm_hidden_pct == pytest.approx(100.0, abs=1e-9)
    assert zz_no.comm_hidden_pct == 0.0
    assert zz_ov.total_step_ms < zz_no.total_step_ms


def test_zigzag_dominates_naive_and_striped_across_full_sweep():
    """Across N=8..128 and L=32K..1M, ZigZag-RingCausal strictly beats both baselines in latency."""
    sweep = run_sweep()
    for row in sweep["single_doc"]:
        assert row["zz_vs_naive_speedup"] >= 1.85
        assert row["zz_vs_strip_speedup"] >= 1.25
        assert row["zz_comm_hidden_pct"] == pytest.approx(100.0, abs=1e-9)
    for row in sweep["heterogeneous_packed"]:
        assert row["zz_vs_naive_speedup"] >= 2.15
        assert row["zz_vs_strip_speedup"] >= 1.30
        assert row["zz_imb"] < 1.05


def test_heavy_tail_packed_regime_stability():
    """Under adversarial heavy-tail packed batches (60% doc + many 256-2048 docs), ZigZag stays <1.05x."""
    naive = simulate_ring_attention(64, 524288, "naive_contiguous", "heavy_tail_packed")
    zz = simulate_ring_attention(64, 524288, "zigzag_ring_causal", "heavy_tail_packed")
    assert zz.imbalance_ratio < 1.05
    assert naive.imbalance_ratio > 2.5
    assert naive.total_step_ms / zz.total_step_ms > 2.0


def test_fine_grained_overstriping_degrades_latency():
    """Over-striping into S=64 tiny stripes fragments FlashAttention tiles and loses to ZigZag-RingCausal."""
    over_striped = simulate_ring_attention(32, 262144, "unpacked_striped", "single_doc", stripes_per_gpu=64)
    zz = simulate_ring_attention(32, 262144, "zigzag_ring_causal", "single_doc")
    assert over_striped.total_step_ms > zz.total_step_ms * 1.15


def test_packed_doc_generator_determinism():
    """Packed document generator must be bit-deterministic and sum exactly to total_len."""
    d1 = generate_packed_doc_lengths(262144, 32, "heterogeneous_packed", seed=2026)
    d2 = generate_packed_doc_lengths(262144, 32, "heterogeneous_packed", seed=2026)
    assert d1 == d2
    assert sum(d1) == 262144
