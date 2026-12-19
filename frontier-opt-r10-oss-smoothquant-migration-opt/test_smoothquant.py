"""Pytest suite for SmoothQuant Activation-to-Weight Outlier Migration."""

from __future__ import annotations

import pathlib
import subprocess
import numpy as np

from sim import (
    compute_smoothquant_scales,
    count_runtime_flops,
    fuse_smoothquant_into_layernorm,
    layernorm_forward,
    make_llm_outlier_layer,
    quantize_int8_per_tensor,
    run_smoothquant_benchmark,
    w8a8_int8_linear,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def test_exact_diagonal_algebraic_invariance() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(0.0, 5.0, size=(64, 48))
    W = rng.normal(0.0, 0.2, size=(48, 32))
    s = rng.uniform(0.1, 50.0, size=(48,))
    Y_ref = X @ W
    Y_mig = (X / s[None, :]) @ (s[:, None] * W)
    assert np.max(np.abs(Y_mig - Y_ref)) < 1e-12


def test_layernorm_fusion_fp32_exactness() -> None:
    H, params = make_llm_outlier_layer(tokens=128, d_in=128, d_out=128, seed=11)
    X_base = layernorm_forward(H, params.gamma, params.beta)
    Y_base = X_base @ params.W

    scales = compute_smoothquant_scales(X_base, params.W, alpha=0.5)
    fused = fuse_smoothquant_into_layernorm(params, scales)
    X_fused = layernorm_forward(H, fused.gamma, fused.beta)
    Y_fused = X_fused @ fused.W
    assert np.max(np.abs(Y_fused - Y_base)) < 1e-12


def test_alpha_half_minimax_per_channel_range_balance() -> None:
    H, params = make_llm_outlier_layer(tokens=128, d_in=128, d_out=128, seed=17)
    X = layernorm_forward(H, params.gamma, params.beta)
    s = compute_smoothquant_scales(X, params.W, alpha=0.5)
    rx = np.max(np.abs(X), axis=0)
    rw = np.max(np.abs(params.W), axis=1)
    rx_new = rx / s
    rw_new = rw * s
    geom = np.sqrt(rx * rw)
    assert np.max(np.abs(rx_new - rw_new)) < 1e-12
    assert np.max(np.abs(rx_new - geom)) < 1e-12
    # Strict minimax reduction vs original imbalanced max(rx, rw)
    assert np.all(np.maximum(rx_new, rw_new) < np.maximum(rx, rw))


def test_smoothquant_slashes_w8a8_outlier_mse_over_10x() -> None:
    res = run_smoothquant_benchmark(tokens=512, d_in=512, d_out=512, seed=42)
    m05 = res["alpha05"]
    assert m05.mse_reduction_vs_naive > 10.0
    assert m05.w8a8_rel_l2_err < 0.02
    assert res["naive_rel_l2"] > 0.05


def test_alpha_sweep_u_shaped_optimum_at_half() -> None:
    res = run_smoothquant_benchmark(tokens=256, d_in=256, d_out=256, seed=7)
    by_a = {m.alpha: m.w8a8_mse for m in res["sweep"]}
    assert by_a[0.5] < by_a[0.0]
    assert by_a[0.5] < by_a[0.25]
    assert by_a[0.5] < by_a[0.75]
    assert by_a[0.5] < by_a[1.0]


def test_dead_channel_safety_clamping_prevents_nan_inf() -> None:
    H, params = make_llm_outlier_layer(tokens=32, d_in=32, d_out=32, seed=5)
    X = H.copy()
    X[:, 0] = 0.0
    W = params.W.copy()
    W[3, :] = 0.0
    s = compute_smoothquant_scales(X, W, alpha=0.5, min_scale=1e-5)
    assert np.all(np.isfinite(s)) and np.all(s >= 1e-5)
    fused = fuse_smoothquant_into_layernorm(params, s)
    Y_q = w8a8_int8_linear(layernorm_forward(H, fused.gamma, fused.beta), fused.W)
    assert np.all(np.isfinite(Y_q))


def test_zero_runtime_flop_overhead_after_fusion() -> None:
    base = count_runtime_flops(512, 512, 512, fused=True)
    unfused = count_runtime_flops(512, 512, 512, fused=False)
    assert unfused - base == 512 * 512


def test_per_tensor_int8_quantizer_bounds() -> None:
    rng = np.random.default_rng(3)
    A = rng.normal(0.0, 10.0, size=(32, 32))
    q, scale = quantize_int8_per_tensor(A)
    assert q.dtype == np.int8
    assert int(np.min(q)) >= -127 and int(np.max(q)) <= 127
    assert np.max(np.abs(q.astype(np.float64) * scale - A)) <= 0.5 * scale + 1e-12


def test_lean4_proofs_compile_cleanly() -> None:
    res = subprocess.run(
        [LEAN_BIN, str(LAB_DIR / "proofs.lean")],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean 4 failed:\n{res.stdout}\n{res.stderr}"
