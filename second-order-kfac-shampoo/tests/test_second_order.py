"""Unit and numerical-parity tests for `second-order-kfac-shampoo`."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from matrix_roots import (
    bf16_round,
    cold_newton_schulz_inv,
    coupled_newton_inv_pth_root,
    exact_inv_pth_root,
    naive_ws_coupled_newton_inv4,
    ws_newton_schulz_inv,
)
from optimizers import (
    AdaFreqSOAPOptimizer,
    AdamWOptimizer,
    KFACOptimizer,
    SOAPOptimizer,
    ShampooOptimizer,
)
from roofline import (
    amortized_step_cost,
    block_factor_stats,
    optimal_amortization_frequency,
    transformer_layer_memory_and_flops,
)
from workloads import (
    IllConditionedMLP,
    IllConditionedQuadratic,
    TransformerBlockWorkload,
    make_spd_with_kappa,
)


def test_exact_inv_pth_root_identity():
    rng = np.random.default_rng(0)
    A, _ = make_spd_with_kappa(16, 1e4, rng)
    X4 = exact_inv_pth_root(A, p=4, eps=1e-10, precision="fp64")
    A_d = A + 1e-10 * np.eye(16)
    reconstructed = X4 @ X4 @ X4 @ X4 @ A_d
    assert np.allclose(reconstructed, np.eye(16), atol=1e-10)


def test_coupled_newton_fp64_and_fp32_parity():
    rng = np.random.default_rng(1)
    A, _ = make_spd_with_kappa(20, 1e4, rng)
    ref = exact_inv_pth_root(A, p=4, eps=1e-6, precision="fp64")
    r64 = coupled_newton_inv_pth_root(A, p=4, eps=1e-6, max_iter=50, tol=1e-11, precision="fp64")
    r32 = coupled_newton_inv_pth_root(A, p=4, eps=1e-6, max_iter=50, tol=1e-5, precision="fp32")
    rsr = coupled_newton_inv_pth_root(A, p=4, eps=1e-6, max_iter=50, tol=1e-5, precision="fp32", use_spectral_scaling=True)
    assert r64.converged
    assert r32.converged
    assert rsr.converged
    assert np.linalg.norm(r64.inv_root - ref) / np.linalg.norm(ref) < 1e-10
    assert np.linalg.norm(r32.inv_root - ref) / np.linalg.norm(ref) < 1e-4
    assert rsr.iterations <= r32.iterations


def test_bf16_coupled_newton_breaks_at_high_kappa():
    rng = np.random.default_rng(2)
    A, _ = make_spd_with_kappa(24, 1e5, rng)
    ref = exact_inv_pth_root(A, p=4, eps=1e-6, precision="fp64")
    rbf = coupled_newton_inv_pth_root(A, p=4, eps=1e-6, max_iter=40, tol=1e-3, precision="bf16")
    err = np.linalg.norm(rbf.inv_root - ref) / np.linalg.norm(ref)
    assert (not rbf.converged) and err > 0.1


def test_ws_newton_schulz_inv_exact_and_faster():
    rng = np.random.default_rng(3)
    A, _ = make_spd_with_kappa(24, 1e3, rng)
    U = rng.standard_normal((24, 4))
    A_next = 0.95 * A + 0.05 * (U @ U.T) / 4.0
    eps = 1e-3
    X_prev = exact_inv_pth_root(A, p=1, eps=eps, precision="fp64")
    ref_next = exact_inv_pth_root(A_next, p=1, eps=eps, precision="fp64")
    cold = cold_newton_schulz_inv(A_next, eps=eps, tol=1e-8, precision="fp64")
    ws = ws_newton_schulz_inv(A_next, X_prev, eps=eps, tol=1e-8, precision="fp64")
    assert ws.converged
    assert np.linalg.norm(ws.inv_root - ref_next) / np.linalg.norm(ref_next) < 1e-7
    assert ws.iterations < cold.iterations


def test_naive_noncommuting_ws_coupled_newton_p4_counterexample():
    rng = np.random.default_rng(4)
    A, _ = make_spd_with_kappa(24, 1e5, rng)
    U = rng.standard_normal((24, 4))
    A_next = 0.95 * A + 0.05 * (U @ U.T) / 4.0 * (np.trace(A) / 24)
    X_prev = exact_inv_pth_root(A, p=4, eps=1e-6, precision="fp64")
    ref_next = exact_inv_pth_root(A_next, p=4, eps=1e-6, precision="fp64")
    res = naive_ws_coupled_newton_inv4(A_next, X_prev, eps=1e-6)
    err = np.linalg.norm(res.inv_root - ref_next) / np.linalg.norm(ref_next)
    assert err > 0.05


def test_adafreq_offdiag_drift_exact_identity():
    rng = np.random.default_rng(5)
    C = rng.standard_normal((20, 20))
    C = 0.5 * (C + C.T)
    fast = AdaFreqSOAPOptimizer.offdiag_drift(C)
    exact = float(np.linalg.norm(C - np.diag(np.diag(C)), "fro") / np.linalg.norm(C, "fro"))
    assert abs(fast - exact) < 1e-14
    assert AdaFreqSOAPOptimizer.offdiag_drift(np.diag(np.arange(1.0, 10.0))) == 0.0


def test_optimizers_reduce_loss_on_all_workloads():
    quad = IllConditionedQuadratic(m=12, n=12, kappa=1e3, seed=10)
    for opt, use_kfac in [
        (AdamWOptimizer(lr=0.05), False),
        (KFACOptimizer(lr=0.05, damping=1e-2, t_inv=5, solver="ws_ns_fp32"), True),
        (ShampooOptimizer(lr=0.05, t_inv=5, solver="sr_cn_fp32"), False),
        (SOAPOptimizer(lr=0.05, t_inv=5), False),
        (AdaFreqSOAPOptimizer(lr=0.05, drift_threshold=0.12, t_min=2, t_max=50), False),
    ]:
        p = quad.init_params()
        l0, _, _ = quad.loss_and_grad(p, step=1)
        for s in range(1, 31):
            l, g, kf = quad.loss_and_grad(p, step=s)
            opt.step(p, g, kfac_factors=kf if use_kfac else None)
        l_end, _, _ = quad.loss_and_grad(p, step=31)
        assert l_end < l0

    tx = TransformerBlockWorkload(d_model=12, d_ff=24, seq_len=6, batch_size=8, seed=11)
    p = tx.init_params()
    l0, _, _ = tx.loss_and_grad(p)
    opt = AdaFreqSOAPOptimizer(lr=0.03, drift_threshold=0.15, t_min=2, t_max=20)
    for _ in range(15):
        _, g, _ = tx.loss_and_grad(p)
        opt.step(p, g)
    l_end, _, _ = tx.loss_and_grad(p)
    assert l_end < l0


def test_roofline_identities():
    # Block-diagonal scaling identity: d = 8192, b = 1024 -> k = 8 -> 8x mem, 64x flops
    _, e_full, f_full = block_factor_stats(8192, None)
    _, e_blk, f_blk = block_factor_stats(8192, 1024)
    assert e_full == 8 * e_blk
    assert pytest.approx(f_full / f_blk, rel=1e-12) == 64.0

    # Optimal T*_inv monotonicity & minimum
    t_star = optimal_amortization_frequency(1.0, 6.0, 0.02)
    assert amortized_step_cost(1.0, 6.0, 10.0) < amortized_step_cost(1.0, 6.0, 5.0)
    assert 15.0 < t_star < 20.0

    # HBM OOM at d=4096 unblocked
    s4096 = transformer_layer_memory_and_flops(4096, n_layers=32, max_precond_dim=None)
    assert s4096["oom_80gb_single_gpu"] == 1.0


def test_bf16_round_special_values():
    arr = np.array([0.0, 1.0, -3.14159265, np.inf, np.nan], dtype=np.float32)
    out = bf16_round(arr)
    assert out[0] == 0.0
    assert out[1] == 1.0
    assert abs(out[2] - (-3.140625)) < 1e-6
    assert np.isinf(out[3])
    assert np.isnan(out[4])
