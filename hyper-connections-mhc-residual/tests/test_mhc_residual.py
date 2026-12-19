"""Unit and numerical-parity tests for `hyper-connections-mhc-residual/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    algo2_fused_register_tile_mhc_fwd_bwd,
    residual_hbm_traffic_bytes,
    run_benchmark_suite,
    sinkhorn_log_domain,
    unfused_mhc_layer_fwd_bwd,
)


def test_sinkhorn_birkhoff_closure_under_composition():
    rng = np.random.default_rng(7)
    P_comp = np.eye(6, dtype=np.float64)
    for _ in range(32):
        P, err = sinkhorn_log_domain(rng.standard_normal((6, 6)), tau=0.5, max_iters=500, tol=1e-12)
        assert err < 1e-11
        assert np.all(P >= 0.0)
        P_comp = P @ P_comp
    assert np.max(np.abs(P_comp.sum(axis=1) - 1.0)) < 1e-10
    assert np.max(np.abs(P_comp.sum(axis=0) - 1.0)) < 1e-10
    assert np.linalg.norm(P_comp, 2) <= 1.0 + 1e-10


def test_sinkhorn_sharp_temperature_overflow_immunity():
    rng = np.random.default_rng(11)
    logits = 25.0 * rng.standard_normal((4, 4))
    P, _ = sinkhorn_log_domain(logits, tau=0.02, max_iters=200, tol=1e-10)
    assert np.all(np.isfinite(P))
    assert np.max(np.abs(P.sum(axis=0) - 1.0)) < 1e-10


def test_fused_mhc_forward_backward_exact_parity_and_finite_diff():
    rng = np.random.default_rng(19)
    B, n, d = 4, 4, 8
    X = rng.standard_normal((B, n, d))
    P, _ = sinkhorn_log_domain(rng.standard_normal((n, n)), tau=0.5, max_iters=200)
    H_pre = np.array([0.1, 0.2, 0.3, 0.4])
    H_post = np.array([0.4, 0.3, 0.2, 0.1])
    W_f = rng.standard_normal((d, d)) / np.sqrt(d)
    dY = rng.standard_normal((B, n, d))

    Y_ref, dX_ref, dH_ref = unfused_mhc_layer_fwd_bwd(X, P, H_pre, H_post, W_f, dY)
    Y_f, dX_f, dH_f = algo2_fused_register_tile_mhc_fwd_bwd(X, P, H_pre, H_post, W_f, dY)
    assert np.max(np.abs(Y_f - Y_ref)) < 1e-13
    assert np.max(np.abs(dX_f - dX_ref)) < 1e-13
    assert np.max(np.abs(dH_f - dH_ref)) < 1e-13

    eps = 1e-6
    X_p = X.copy()
    X_m = X.copy()
    X_p[0, 1, 2] += eps
    X_m[0, 1, 2] -= eps
    Y_p, _, _ = algo2_fused_register_tile_mhc_fwd_bwd(X_p, P, H_pre, H_post, W_f, dY)
    Y_m, _, _ = algo2_fused_register_tile_mhc_fwd_bwd(X_m, P, H_pre, H_post, W_f, dY)
    fd_grad = float(np.sum((Y_p - Y_m) * dY) / (2 * eps))
    assert abs(fd_grad - dX_f[0, 1, 2]) < 1e-8


def test_hbm_traffic_exact_3x_fusion_savings():
    fused = residual_hbm_traffic_bytes(B=16, n=4, d=32, num_passes=1)
    unfused = residual_hbm_traffic_bytes(B=16, n=4, d=32, num_passes=3)
    assert unfused == 3 * fused


def test_falsified_dead_ends_confirmed():
    res = run_benchmark_suite()
    assert not res["f1"].numerically_stable and res["f1"].composite_spectral_norm > 1e4
    assert not res["f2"].numerically_stable and res["f2"].max_col_sum > 2.0
    assert res["f3"].hbm_bytes_per_layer == 3 * res["algo2"].hbm_bytes_per_layer
