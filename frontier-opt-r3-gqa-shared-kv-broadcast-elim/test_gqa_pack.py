"""Unit and parity tests for GQA Shared-KV Broadcast Elimination."""

from __future__ import annotations

import numpy as np

import sim


def test_exact_fp64_parity_all_group_sizes():
    rng = np.random.default_rng(11)
    for G in (1, 2, 4, 8, 16):
        B, H_kv, S, d_h = 2, 3, 130, 32
        Q = rng.standard_normal((B, H_kv * G, 1, d_h))
        K = rng.standard_normal((B, H_kv, S, d_h))
        V = rng.standard_normal((B, H_kv, S, d_h))
        o_naive, copy_naive = sim.gqa_naive_repeat_kv(Q, K, V)
        o_packed, copy_packed = sim.gqa_packed_query_group(Q, K, V)
        o_tiled, copy_tiled = sim.gqa_packed_tiled_sram(Q, K, V, block_s=37)  # non-divisible block_s
        assert np.max(np.abs(o_packed - o_naive)) < 1e-13
        assert np.max(np.abs(o_tiled - o_naive)) < 1e-13
        assert copy_packed == 0
        assert copy_tiled == 0
        assert copy_naive == (G - 1) * (K.nbytes + V.nbytes)


def test_speculative_multi_token_decode_packing():
    """Verify exact parity when packing G query heads * T_q speculative decode tokens into M."""
    rng = np.random.default_rng(22)
    B, H_kv, G, T_q, S, d_h = 2, 4, 8, 5, 192, 64
    Q = rng.standard_normal((B, H_kv * G, T_q, d_h))
    K = rng.standard_normal((B, H_kv, S, d_h))
    V = rng.standard_normal((B, H_kv, S, d_h))
    o_naive, _ = sim.gqa_naive_repeat_kv(Q, K, V)
    o_packed, copy_p = sim.gqa_packed_query_group(Q, K, V)
    o_tiled, copy_t = sim.gqa_packed_tiled_sram(Q, K, V, block_s=64)
    assert np.max(np.abs(o_packed - o_naive)) < 1e-13
    assert np.max(np.abs(o_tiled - o_naive)) < 1e-13
    assert copy_p == 0 and copy_t == 0


def test_zero_copy_view_shares_memory():
    """Confirm Q.reshape(B, H_kv, G * T_q, d_h) is a zero-copy view sharing Q's buffer."""
    rng = np.random.default_rng(33)
    Q = rng.standard_normal((2, 64, 1, 128))
    Q_packed = Q.reshape(2, 8, 8, 128)
    assert np.shares_memory(Q, Q_packed)


def test_roofline_exact_g_scaling_kv_and_ai():
    rows = sim.roofline_model_sweep(G_values=(2, 4, 8, 16), H_kv=8, S=4096, d_h=128, dtype_bytes=2)
    for r in rows:
        G = r["G"]
        assert abs(r["kv_reduction_ratio"] - G) < 1e-12
        assert abs(r["ai_boost_kv"] - G) < 1e-12
        assert abs(r["eliminated_kv_MB"] - (G - 1) * r["packed_kv_MB"]) < 1e-12
        assert abs(r["tc_m16_util_packed"] - min(G, 16) / 16.0) < 1e-12


def test_llama3_70b_gqa8_exact_numbers():
    rows = sim.roofline_model_sweep(G_values=(8,), H_kv=8, S=4096, d_h=128, dtype_bytes=2, B=1)
    r = rows[0]
    assert r["H_q"] == 64
    assert abs(r["packed_kv_MB"] - 16.0) < 1e-12
    assert abs(r["naive_kv_MB"] - 128.0) < 1e-12
    assert abs(r["eliminated_kv_MB"] - 112.0) < 1e-12
    assert abs(r["ai_naive_kv"] - 1.0) < 1e-12
    assert abs(r["ai_packed_kv"] - 8.0) < 1e-12
    assert r["h100_roofline_speedup"] > 7.95


def test_extreme_logit_numerical_stability():
    """Large logit magnitudes should not overflow softmax in either packed or tiled-SRAM GQA."""
    rng = np.random.default_rng(44)
    Q = rng.standard_normal((1, 16, 1, 64)) * 20.0
    K = rng.standard_normal((1, 2, 128, 64)) * 20.0
    V = rng.standard_normal((1, 2, 128, 64))
    o_naive, _ = sim.gqa_naive_repeat_kv(Q, K, V)
    o_packed, _ = sim.gqa_packed_query_group(Q, K, V)
    o_tiled, _ = sim.gqa_packed_tiled_sram(Q, K, V, block_s=32)
    assert np.all(np.isfinite(o_packed)) and np.all(np.isfinite(o_tiled))
    assert np.max(np.abs(o_packed - o_naive)) < 1e-12
    assert np.max(np.abs(o_tiled - o_naive)) < 1e-12


def test_deterministic_reproducibility():
    r1 = sim.roofline_model_sweep(G_values=(2, 4, 8, 16))
    r2 = sim.roofline_model_sweep(G_values=(2, 4, 8, 16))
    assert r1 == r2
