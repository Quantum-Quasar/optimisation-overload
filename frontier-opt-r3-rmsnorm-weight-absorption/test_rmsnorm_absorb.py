"""Unit and numerical-parity tests for RMSNorm/LayerNorm weight absorption & scalar postponement."""

import numpy as np
import pytest

from sim import (
    compute_efficiency_metrics,
    fold_layernorm_weights,
    fold_rmsnorm_weights,
    layernorm_linear_folded_postponed,
    layernorm_linear_standard,
    rmsnorm_linear_absorbed,
    rmsnorm_linear_absorbed_postponed,
    rmsnorm_linear_standard,
)


@pytest.mark.parametrize("d_in,d_out", [(256, 64), (512, 128), (1024, 1024)])
def test_rmsnorm_absorbed_and_postponed_exact_parity(d_in: int, d_out: int):
    rng = np.random.default_rng(101 + d_in)
    X = rng.standard_normal((32, d_in), dtype=np.float64) * 3.0
    gamma = rng.uniform(0.25, 4.0, size=(d_in,))
    W = rng.standard_normal((d_out, d_in), dtype=np.float64) / np.sqrt(d_in)
    b = rng.standard_normal((d_out,))

    y_ref = rmsnorm_linear_standard(X, gamma, W, b)
    W_fused = fold_rmsnorm_weights(W, gamma)
    y_abs = rmsnorm_linear_absorbed(X, W_fused, b)
    y_post = rmsnorm_linear_absorbed_postponed(X, W_fused, b)

    rel_abs = np.linalg.norm(y_abs - y_ref) / np.linalg.norm(y_ref)
    rel_post = np.linalg.norm(y_post - y_ref) / np.linalg.norm(y_ref)
    assert rel_abs < 1e-12
    assert rel_post < 1e-12


def test_layernorm_folded_postponed_exact_parity_and_zero_mean_rows():
    rng = np.random.default_rng(202)
    X = rng.standard_normal((48, 512), dtype=np.float64) * 2.0 + 1.5
    gamma = rng.uniform(0.5, 2.5, size=(512,))
    beta = rng.standard_normal((512,)) * 0.5
    W = rng.standard_normal((128, 512), dtype=np.float64) / np.sqrt(512)
    b = rng.standard_normal((128,)) * 0.2

    y_ref = layernorm_linear_standard(X, gamma, beta, W, b)
    W_cent, b_fused = fold_layernorm_weights(W, b, gamma, beta)

    # Every row of W_cent must have exact zero mean (to machine precision)
    assert np.max(np.abs(np.mean(W_cent, axis=1))) < 1e-15

    y_opt = layernorm_linear_folded_postponed(X, W_cent, b_fused)
    rel_err = np.linalg.norm(y_opt - y_ref) / np.linalg.norm(y_ref)
    assert rel_err < 1e-12


def test_gqa_and_moe_router_flop_and_hbm_savings():
    gqa_rms = compute_efficiency_metrics("GQA", 4096, 8192, 1024, "RMSNorm")
    gqa_ln = compute_efficiency_metrics("GQA", 4096, 8192, 1024, "LayerNorm")
    moe_rms = compute_efficiency_metrics("MoE", 4096, 8192, 64, "RMSNorm")
    ep_rms = compute_efficiency_metrics("FP8-Epilogue", 4096, 8192, 8192, "RMSNorm", epilogue_quant_folded=True)

    assert gqa_rms.elem_flops_saved_pct == pytest.approx(93.75)
    assert gqa_ln.elem_flops_saved_pct == pytest.approx(96.875)
    assert moe_rms.elem_flops_saved_pct == pytest.approx(99.609375)
    assert ep_rms.elem_flops_saved_pct == pytest.approx(100.0)
    assert gqa_rms.hbm_bytes_saved_pct > 33.3
    assert gqa_rms.gamma_reads_eliminated_bytes == 8192 * 2


def test_blind_postponement_hurts_when_dout_exceeds_din():
    lm_head = compute_efficiency_metrics("LM-Head", 4096, 8192, 128256, "RMSNorm")
    assert lm_head.opt_elem_flops > lm_head.std_elem_flops
    assert lm_head.elem_flops_saved_pct < -600.0


def test_extreme_dc_offset_catastrophic_cancellation_failure():
    rng = np.random.default_rng(303)
    X = rng.standard_normal((32, 256), dtype=np.float64) + 1e10
    gamma = rng.uniform(0.5, 2.0, size=(256,))
    beta = rng.standard_normal((256,))
    W = rng.standard_normal((64, 256), dtype=np.float64) / np.sqrt(256)
    b = rng.standard_normal((64,))

    y_ref = layernorm_linear_standard(X, gamma, beta, W, b)
    W_cent, b_fused = fold_layernorm_weights(W, b, gamma, beta)
    y_fold = layernorm_linear_folded_postponed(X, W_cent, b_fused, use_naive_var=False)
    rel_err = np.linalg.norm(y_fold - y_ref) / np.linalg.norm(y_ref)
    assert rel_err > 1e-7


def test_naive_single_pass_variance_catastrophic_failure():
    rng = np.random.default_rng(404)
    X = rng.standard_normal((32, 256), dtype=np.float64) + 1e8
    gamma = rng.uniform(0.5, 2.0, size=(256,))
    beta = rng.standard_normal((256,))
    W = rng.standard_normal((64, 256), dtype=np.float64) / np.sqrt(256)
    b = rng.standard_normal((64,))

    y_ref = layernorm_linear_standard(X, gamma, beta, W, b)
    W_cent, b_fused = fold_layernorm_weights(W, b, gamma, beta)
    y_naive = layernorm_linear_folded_postponed(X, W_cent, b_fused, use_naive_var=True)
    rel_err = np.linalg.norm(y_naive - y_ref) / np.linalg.norm(y_ref)
    assert rel_err > 1.0


def test_illegal_folding_across_silu_breaks_parity():
    rng = np.random.default_rng(505)
    X = rng.standard_normal((32, 256), dtype=np.float64) * 2.0
    gamma = rng.uniform(0.5, 2.0, size=(256,))
    W = rng.standard_normal((64, 256), dtype=np.float64) / np.sqrt(256)
    b = rng.standard_normal((64,))

    def silu(z):
        return z / (1.0 + np.exp(-z))

    inv_rms = 1.0 / np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + 1e-6)
    y_true = silu((X * inv_rms) * gamma[None, :]) @ W.T + b[None, :]
    W_fused = fold_rmsnorm_weights(W, gamma)
    y_bad = silu(X * inv_rms) @ W_fused.T + b[None, :]
    rel_err = np.linalg.norm(y_bad - y_true) / np.linalg.norm(y_true)
    assert rel_err > 0.05
