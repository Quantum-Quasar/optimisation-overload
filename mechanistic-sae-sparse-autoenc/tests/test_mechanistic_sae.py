"""Unit and numerical-parity tests for mechanistic-sae-sparse-autoenc."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    algo1_fused_tiled_topk_sae,
    algo2_zero_copy_sparse_steering,
    compute_1m_scale_roofline,
    dense_topk_sae_forward_backward,
    normalize_rows,
    run_benchmark,
)


def test_tiled_sparse_sae_exact_fp64_parity():
    rng = np.random.default_rng(7)
    b_sz, d_sz, m_sz, k = 16, 32, 512, 8
    w_dec = normalize_rows(rng.normal(0.0, 1.0, size=(m_sz, d_sz)))
    w_enc = w_dec.T.copy()
    b_enc = rng.normal(0.0, 0.05, size=m_sz)
    x = rng.normal(0.0, 1.0, size=(b_sz, d_sz))

    xh_d, g_d, _ = dense_topk_sae_forward_backward(x, w_enc, b_enc, w_dec, k)
    xh_f, g_f, _, _ = algo1_fused_tiled_topk_sae(x, w_enc, b_enc, w_dec, k, tile_m=64)
    assert np.max(np.abs(xh_f - xh_d)) < 1e-13
    assert np.max(np.abs(g_f - g_d)) < 1e-13


def test_zero_copy_steering_exact_equivalence():
    rng = np.random.default_rng(11)
    b_sz, d_sz, m_sz, k = 8, 32, 256, 6
    w_dec = normalize_rows(rng.normal(0.0, 1.0, size=(m_sz, d_sz)))
    w_enc = w_dec.T.copy()
    b_enc = np.zeros(m_sz)
    x = rng.normal(0.0, 1.0, size=(b_sz, d_sz))
    xh, _, z = dense_topk_sae_forward_backward(x, w_enc, b_enc, w_dec, k)

    s_idx = np.array([3, 19, 100])
    s_del = np.array([2.0, -1.5, 0.75])
    fast = algo2_zero_copy_sparse_steering(x, w_dec, s_idx, s_del)
    z_mod = z.copy()
    z_mod[:, s_idx] += s_del[None, :]
    ref = z_mod @ w_dec + (x - xh)
    assert np.max(np.abs(fast - ref)) < 1e-13


def test_1m_scale_roofline_reductions():
    s = compute_1m_scale_roofline(latent_width_M=1_048_576, batch_B=4096, d_model=2048, active_k=64, tile_TM=4096, steered_S=4)
    assert s.act_memory_reduction_x == 16384.0
    assert s.decoder_flop_reduction_x == 16384.0
    assert s.steering_flop_reduction_x == 262144.0
    assert s.tiled_peak_reduction_x > 250.0


def test_l1_shrinkage_falsified():
    res = run_benchmark(seed=42)
    assert res["l1_cmp"]["f2_mse_degradation_x"] >= 3.0


def test_f3_reencode_steering_injects_drift():
    res = run_benchmark(seed=42)
    assert res["f3_offtarget_drift_l2"] >= 0.5


def test_benchmark_deterministic():
    r1 = run_benchmark(seed=42)
    r2 = run_benchmark(seed=42)
    assert r1["fwd_max_err"] == r2["fwd_max_err"]
    assert r1["l1_cmp"] == r2["l1_cmp"]
