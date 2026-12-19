"""Pytest suite for GPTQ / OBQ Cholesky-Factored Quantization (`frontier-opt-r10-oss-gptq-obq-cholesky-quant`)."""

from __future__ import annotations

import pathlib
import subprocess

import numpy as np
import pytest

from sim import (
    compute_damped_hessian_cholesky_inv,
    generate_correlated_layer,
    layer_output_mse,
    quantize_gptq_actorder,
    quantize_gptq_blocked,
    quantize_gptq_sequential,
    quantize_rtn,
    run_benchmark,
)


def test_exact_1step_obq_lagrange_optimality() -> None:
    """1-step OBQ update delta* = (err / [H^{-1}]_{qq}) H^{-1} e_q uniquely minimizes 0.5 delta^T H delta."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((16, 16))
    H = A.T @ A + 0.5 * np.eye(16)
    H_inv = np.linalg.inv(H)
    q = 3
    err = 0.42

    # Exact OBQ Lagrange solution
    e_q = np.zeros(16)
    e_q[q] = 1.0
    delta_opt = (err / H_inv[q, q]) * (H_inv @ e_q)
    assert delta_opt[q] == pytest.approx(err, abs=1e-12)

    loss_opt = 0.5 * float(delta_opt @ H @ delta_opt)
    loss_formula = (err * err) / (2.0 * H_inv[q, q])
    assert loss_opt == pytest.approx(loss_formula, abs=1e-12)

    # RTN uncompensated loss is strictly larger
    delta_rtn = err * e_q
    loss_rtn = 0.5 * float(delta_rtn @ H @ delta_rtn)
    assert loss_opt < loss_rtn

    # Any other feasible perturbation delta with delta[q] == err has strictly higher loss
    for _ in range(10):
        perturb = rng.standard_normal(16) * 0.1
        perturb[q] = 0.0
        d_other = delta_opt + perturb
        assert 0.5 * float(d_other @ H @ d_other) > loss_opt


def test_cholesky_upper_factor_exact_inverse_identity() -> None:
    """Upper-triangular Cholesky U satisfies U^T U == H^{-1} and H @ H^{-1} == I."""
    _, X = generate_correlated_layer(d_in=128, d_out=64, n_calib=512, seed=5)
    H, H_inv, U = compute_damped_hessian_cholesky_inv(X, percdamp=0.01)
    assert np.allclose(U, np.triu(U), atol=1e-15)
    assert float(np.max(np.abs(U.T @ U - H_inv))) < 1e-11
    assert float(np.max(np.abs(H @ H_inv - np.eye(128)))) < 1e-10


def test_blocked_equals_sequential_gptq_exact() -> None:
    """Blocked lazy-batch GPTQ matches sequential per-column GPTQ to < 1e-11 across block sizes."""
    W, X = generate_correlated_layer(d_in=128, d_out=128, n_calib=512, seed=11)
    _, _, U = compute_damped_hessian_cholesky_inv(X, percdamp=0.01)

    for bits in (3, 4):
        Q_seq, _ = quantize_gptq_sequential(W, U, bits=bits)
        for bs in (16, 32, 64):
            Q_blk, _ = quantize_gptq_blocked(W, U, bits=bits, block_size=bs)
            assert float(np.max(np.abs(Q_blk - Q_seq))) < 1e-11


def test_gptq_3bit_and_4bit_mse_dominates_rtn() -> None:
    """GPTQ slashes layerwise output MSE by > 5x over RTN at both 3-bit and 4-bit."""
    rows = run_benchmark(d_in=256, d_out=256, n_calib=1024, block_size=64, seed=42)
    for r in rows:
        assert r.max_blk_seq_diff < 1e-11
        assert r.mse_reduction_x >= 5.0


def test_act_order_improves_over_default_column_order() -> None:
    """Act-Order (descending Hessian diagonal) further reduces MSE on outlier-channel layers."""
    W, X = generate_correlated_layer(d_in=256, d_out=256, n_calib=1024, seed=42)
    _, _, U = compute_damped_hessian_cholesky_inv(X, percdamp=0.01)
    for bits in (3, 4):
        Q_blk, _ = quantize_gptq_blocked(W, U, bits=bits, block_size=64)
        Q_act, _ = quantize_gptq_actorder(W, X, bits=bits, block_size=64)
        assert layer_output_mse(W, Q_act, X) < layer_output_mse(W, Q_blk, X)


def test_damping_stabilizes_rank_deficient_hessian() -> None:
    """Without damping, rank-deficient X breaks Cholesky; with 1% damping, Cholesky succeeds cleanly."""
    rng = np.random.default_rng(19)
    X_lowrank = rng.standard_normal((64, 12)) @ rng.standard_normal((12, 128))
    H_undamped = 2.0 * (X_lowrank @ X_lowrank.T) / 128.0
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.cholesky(H_undamped)

    H_d, H_inv_d, U_d = compute_damped_hessian_cholesky_inv(X_lowrank, percdamp=0.01)
    assert np.isfinite(U_d).all()
    assert float(np.max(np.abs(U_d.T @ U_d - H_inv_d))) < 1e-10
    assert float(np.min(np.linalg.eigvalsh(H_d))) > 0.0


def test_blocked_blas3_wall_clock_speedup() -> None:
    """Blocked lazy-batch GPTQ (B=64) achieves >= 2.0x wall-clock speedup over sequential GPTQ at d=512."""
    W, X = generate_correlated_layer(d_in=512, d_out=512, n_calib=1024, seed=42)
    _, _, U = compute_damped_hessian_cholesky_inv(X, percdamp=0.01)
    Q_seq, t_seq = quantize_gptq_sequential(W, U, bits=4)
    Q_blk, t_blk = quantize_gptq_blocked(W, U, bits=4, block_size=64)
    assert float(np.max(np.abs(Q_blk - Q_seq))) < 1e-11
    assert t_seq / max(1e-9, t_blk) >= 2.0


def test_lean4_proofs_compile() -> None:
    """Pure Lean 4 Init proofs compile cleanly with exit code 0."""
    root = pathlib.Path(__file__).resolve().parent
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(root / "proofs.lean")],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
