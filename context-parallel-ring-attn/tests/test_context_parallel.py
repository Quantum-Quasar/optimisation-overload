"""Deterministic pytest suite for `context-parallel-ring-attn/`."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exact_distributed_attn import (
    make_naive_contiguous_indices,
    make_striped_indices,
    make_varlen_per_doc_zigzag_indices,
    make_zigzag_indices,
    reference_causal_attention,
    ring_attention_naive,
    ring_attention_striped,
    ring_attention_varlen_zigzag,
    ring_attention_zigzag,
    ulysses_attention,
    usp_2d_attention,
)
from roofline_sim import (
    ARCH_GQA8,
    ARCH_MHA,
    ARCH_MLA,
    H100_ANALYTICAL,
    exact_ring_overlap_threshold,
    simulate_ring_roofline,
    simulate_ulysses_roofline,
    simulate_usp_2d_roofline,
)
from run_benchmarks import _fast_load_balance_metrics


@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-12), (np.float32, 1e-6)])
def test_exact_parity_single_doc(dtype, tol):
    rng = np.random.default_rng(101)
    q = rng.standard_normal((1, 8, 96, 16)).astype(dtype)
    k = rng.standard_normal((1, 2, 96, 16)).astype(dtype)
    v = rng.standard_normal((1, 2, 96, 16)).astype(dtype)
    ref = reference_causal_attention(q, k, v)

    for fn_out in [
        ring_attention_naive(q, k, v, cp_size=4)[0],
        ring_attention_zigzag(q, k, v, cp_size=4)[0],
        ring_attention_striped(q, k, v, cp_size=4)[0],
        ulysses_attention(q, k, v, cp_size=2)[0],
        ulysses_attention(q, k, v, cp_size=4)[0],
        usp_2d_attention(q, k, v, ulysses_degree=2, ring_degree=4)[0],
    ]:
        assert float(np.max(np.abs(fn_out - ref))) < tol


def test_exact_parity_varlen_packed():
    rng = np.random.default_rng(202)
    # Front-half skewed: 1 doc of 48 tokens + 6 docs of 8 tokens (all divisible by 2*CP=8)
    cu = [0, 48, 56, 64, 72, 80, 88, 96]
    q = rng.standard_normal((1, 8, 96, 16))
    k = rng.standard_normal((1, 2, 96, 16))
    v = rng.standard_normal((1, 2, 96, 16))
    ref = reference_causal_attention(q, k, v, cu_seqlens=cu)

    o_g, st_g = ring_attention_zigzag(q, k, v, cp_size=4, cu_seqlens=cu)
    o_p, st_p = ring_attention_varlen_zigzag(q, k, v, cp_size=4, cu_seqlens=cu)
    o_u, _ = usp_2d_attention(q, k, v, ulysses_degree=2, ring_degree=4, cu_seqlens=cu)

    assert float(np.max(np.abs(o_g - ref))) < 1e-12
    assert float(np.max(np.abs(o_p - ref))) < 1e-12
    assert float(np.max(np.abs(o_u - ref))) < 1e-12
    assert st_g.max_over_mean_imbalance > 1.5
    assert abs(st_p.max_over_mean_imbalance - 1.0) < 1e-12


@pytest.mark.parametrize("cp", [4, 8, 16, 32, 64])
def test_naive_vs_zigzag_causal_balance(cp):
    L = 4096
    naive = _fast_load_balance_metrics(make_naive_contiguous_indices(L, cp))
    zz = _fast_load_balance_metrics(make_zigzag_indices(L, cp))
    striped = _fast_load_balance_metrics(make_striped_indices(L, cp))

    assert abs(naive["max_over_mean"] - (2.0 - 1.0 / cp)) < 2e-3
    assert abs(zz["max_over_mean"] - 1.0) < 1e-12
    assert zz["step_sync_bubble_pct"] < 1e-12
    assert striped["max_over_mean"] < 1.02


def test_varlen_per_doc_restores_exact_balance():
    L = 16384
    lengths = [4096] + [256] * 48
    cu = [0]
    for ln in lengths:
        cu.append(cu[-1] + ln)

    g_zz = _fast_load_balance_metrics(make_zigzag_indices(L, 16), cu_seqlens=cu)
    p_zz = _fast_load_balance_metrics(make_varlen_per_doc_zigzag_indices(cu, 16), cu_seqlens=cu)
    assert g_zz["max_over_mean"] > 3.0
    assert abs(p_zz["max_over_mean"] - 1.0) < 1e-12


def test_overlap_thresholds_and_roofline():
    s_mha = exact_ring_overlap_threshold(ARCH_MHA, H100_ANALYTICAL, link="rdma", mode="fwd")
    s_gqa = exact_ring_overlap_threshold(ARCH_GQA8, H100_ANALYTICAL, link="rdma", mode="fwd")
    s_mla = exact_ring_overlap_threshold(ARCH_MLA, H100_ANALYTICAL, link="rdma", mode="fwd")
    assert abs(s_mha / s_gqa - 8.0) < 1e-12
    assert s_mla < 400.0

    # GQA-8 short sequence over 400G RDMA: Pure Ring comm-bound, USP 2D > 5x faster
    r_zz = simulate_ring_roofline(32768, 64, ARCH_GQA8, H100_ANALYTICAL, zigzag=True)
    r_usp = simulate_usp_2d_roofline(32768, 64, ARCH_GQA8, H100_ANALYTICAL)
    assert r_zz.is_comm_bound
    assert r_zz.total_ms / r_usp.total_ms > 5.0

    # MLA regime inversion: Pure Zig-Zag Ring hides 100% of RDMA even at 32K/CP=64
    r_mla_zz = simulate_ring_roofline(32768, 64, ARCH_MLA, H100_ANALYTICAL, zigzag=True)
    r_mla_uly = simulate_ulysses_roofline(32768, 64, ARCH_MLA, H100_ANALYTICAL)
    assert r_mla_zz.exposed_comm_ms == 0.0
    assert r_mla_zz.total_ms < r_mla_uly.total_ms * 0.5
