"""Unit and numerical-parity tests for `linear-attn-mamba3-chunk-ssd/`."""

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from ssd_kernels import (
    B200_SPEC,
    H100_SPEC,
    evaluate_associative_recall_capacity,
    gated_deltanet_chunk_wy,
    gated_deltanet_sequential_ref,
    hybrid_kv_allocator_analysis,
    roofline_prefill_comparison,
    simulate_global_cumsum_cancellation,
    ssd_chunk_local_stabilized,
    ssd_sequential_ref,
)


@pytest.mark.parametrize("chunk_size", [16, 32, 64])
def test_ssd_chunk_local_exact_parity(chunk_size: int):
    rng = np.random.default_rng(100 + chunk_size)
    L, d_state, d_v = 256, 16, 20
    X = rng.standard_normal((L, d_v))
    B = rng.standard_normal((L, d_state)) / np.sqrt(d_state)
    C = rng.standard_normal((L, d_state)) / np.sqrt(d_state)
    log_a = rng.uniform(-0.2, -0.002, size=(L,))

    Y_ref, h_ref = ssd_sequential_ref(X, B, C, log_a)
    Y_chk, h_chk = ssd_chunk_local_stabilized(X, B, C, log_a, chunk_size=chunk_size, dtype=np.float64)
    assert np.max(np.abs(Y_chk - Y_ref)) < 1e-13
    assert np.max(np.abs(h_chk - h_ref)) < 1e-13


@pytest.mark.parametrize("chunk_size", [16, 32, 64])
def test_gated_deltanet_chunk_wy_exact_parity(chunk_size: int):
    rng = np.random.default_rng(200 + chunk_size)
    L, d_k, d_v = 192, 16, 20
    Q_in = rng.standard_normal((L, d_k)) / np.sqrt(d_k)
    K_in = rng.standard_normal((L, d_k))
    K_in /= np.linalg.norm(K_in, axis=1, keepdims=True)
    V_in = rng.standard_normal((L, d_v))
    beta = rng.uniform(0.05, 1.9, size=(L,))
    log_a = rng.uniform(-0.15, -0.005, size=(L,))

    O_ref, S_ref = gated_deltanet_sequential_ref(Q_in, K_in, V_in, beta, log_a)
    O_wy, S_wy = gated_deltanet_chunk_wy(Q_in, K_in, V_in, beta, log_a, chunk_size=chunk_size)
    assert np.max(np.abs(O_wy - O_ref)) < 1e-13
    assert np.max(np.abs(S_wy - S_ref)) < 1e-13


def test_global_cumsum_cancellation_at_1m_context():
    res = simulate_global_cumsum_cancellation(context_length=1_048_576, chunk_size=64, seed=42)
    assert res["L_mat_max_err_chunk_local_fp32"] < 1e-6
    assert res["L_mat_max_err_global_fp32"] > 1e-3
    assert res["L_mat_max_err_global_bf16"] > 0.5
    assert res["fp32_error_amplification_vs_local"] > 1000.0


def test_roofline_chunk_ssd_beats_seqscan():
    for gpu in (B200_SPEC, H100_SPEC):
        r = roofline_prefill_comparison(seq_len=1_048_576, chunk_size=128, gpu=gpu)
        assert r["seq_mfu"] < 0.015
        assert r["chunk_ai_flops_per_byte"] > 60.0
        assert r["prefill_speedup_x"] > 60.0
        assert r["wy_fits_sram"] == 1.0


def test_mqar_pure_ssm_falsification_and_hybrid_recovery():
    mqar = evaluate_associative_recall_capacity(d_state=64, needle_counts=(16, 64, 256), seed=7)
    assert mqar["hybrid_acc"][256] == 1.0
    assert mqar["pure_ssm_acc"][16] == 1.0
    assert mqar["pure_ssm_acc"][256] < 0.50


def test_hybrid_kv_allocator_beats_full_softmax_oom():
    kv = hybrid_kv_allocator_analysis(context_length=1_048_576, gpu=B200_SPEC)
    assert kv["Uniform-FullSoftmax-1M"]["fits_b200_192gb"] == 0.0
    assert kv["HybridAlloc-OptKV-1to7"]["fits_b200_192gb"] == 1.0
    assert kv["HybridAlloc-OptKV-1to7"]["memory_reduction_vs_full_x"] > 7.5
    assert kv["HybridAlloc-OptKV-1to15"]["memory_reduction_vs_full_x"] > 14.5
