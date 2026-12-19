"""Unit and numerical parity tests for `gla-gated-linear-attn-chunk-bwd`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    GLAConfig,
    eval_alg1_logspace_chunkwise,
    eval_alg2_optimal_chunk_tiler,
    eval_dead_end_d2_token_state_mat,
    eval_dead_end_d3_pure_recurrent,
    gla_recurrent_fwd_bwd_fp64,
    eval_dead_end_d1_cumprod_ratio_fp32,
    verify_exact_gla_fwd_bwd_parity,
)


def test_gla_finite_difference_gradient_check():
    rng = np.random.default_rng(123)
    N, d = 12, 4
    Q = rng.standard_normal((N, d)) * 0.4
    K = rng.standard_normal((N, d)) * 0.4
    V = rng.standard_normal((N, d)) * 0.4
    W = -rng.uniform(0.1, 1.5, size=(N, d))
    dO = rng.standard_normal((N, d)) * 0.4

    O, dQ, dK, dV, dW = gla_recurrent_fwd_bwd_fp64(Q, K, V, W, dO)
    eps = 1e-6
    for idx in [(3, 1), (7, 2), (11, 0)]:
        Wp = W.copy(); Wp[idx] += eps
        Wm = W.copy(); Wm[idx] -= eps
        Op, *_ = gla_recurrent_fwd_bwd_fp64(Q, K, V, Wp, dO)
        Om, *_ = gla_recurrent_fwd_bwd_fp64(Q, K, V, Wm, dO)
        num_grad = np.sum((Op - Om) * dO) / (2 * eps)
        assert abs(num_grad - dW[idx]) < 1e-7


def test_chunkwise_exact_parity_c16():
    p = verify_exact_gla_fwd_bwd_parity(seed=11, seq_len=64, head_dim=12, chunk_size=16)
    for k in ["max_err_O", "max_err_dQ", "max_err_dK", "max_err_dV", "max_err_dW"]:
        assert p[k] < 1e-12


def test_chunkwise_exact_parity_c32():
    p = verify_exact_gla_fwd_bwd_parity(seed=29, seq_len=96, head_dim=8, chunk_size=32)
    for k in ["max_err_O", "max_err_dQ", "max_err_dK", "max_err_dV", "max_err_dW"]:
        assert p[k] < 1e-12
    assert p["ckpt_reduction_x"] == 32.0


def test_d1_cumprod_underflow_nan_falsification():
    res = eval_dead_end_d1_cumprod_ratio_fp32(chunk_size=128, gate_val=0.15)
    assert res["d1_nan_count"] > 1000
    assert res["alg1_nan_count"] == 0.0
    assert res["alg1_fp32_max_err"] < 1e-6


def test_d2_token_state_oom_vs_alg1_64x_savings():
    cfg = GLAConfig("test", batch_size=2, num_heads=16, seq_len=65536, head_dim=128)
    a1 = eval_alg1_logspace_chunkwise(cfg, chunk_size=64)
    d2 = eval_dead_end_d2_token_state_mat(cfg)
    assert d2.oom and not a1.oom
    assert abs(d2.state_ckpt_mem_gb / a1.state_ckpt_mem_gb - 64.0) < 1e-6


def test_alg2_roofline_tiler_beats_d3_recurrent():
    cfg = GLAConfig("test", batch_size=1, num_heads=32, seq_len=131072, head_dim=128)
    a2 = eval_alg2_optimal_chunk_tiler(cfg)
    d3 = eval_dead_end_d3_pure_recurrent(cfg)
    assert not a2.oom
    assert d3.fwd_bwd_latency_ms / a2.fwd_bwd_latency_ms >= 10.0
