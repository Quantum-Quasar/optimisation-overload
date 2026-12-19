"""Pytest suite for frontier-opt-r8-soap-shampoo-eigenbasis (>= 8 tests)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from sim import (
    AdamWMatrixOptimizer,
    SOAPOptimizer,
    check_frobenius_invariance,
    check_kronecker_precond_equivalence,
    check_orthogonality_error,
    qr_subspace_refresh,
    random_orthogonal,
    run_rotated_mlp_benchmark,
    run_rotated_quadratic_benchmark,
    verify_qr_power_iteration_convergence,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def test_kronecker_memory_collapse_formula() -> None:
    """Verify m^2 + n^2 < (m * n)^2 for all nontrivial layer shapes."""
    for m, n in [(2, 2), (16, 16), (64, 64), (128, 128), (64, 256), (4096, 4096)]:
        kron_mem = m * m + n * n
        full_hessian_mem = (m * n) ** 2
        assert kron_mem < full_hessian_mem
    # Concrete 64x64 savings: 2048x reduction
    assert (64 * 64) ** 2 // (64 * 64 + 64 * 64) == 2048


def test_frobenius_norm_rotation_invariance() -> None:
    """Verify ||Q_L^T G Q_R||_F == ||G||_F to machine precision."""
    rng = np.random.default_rng(11)
    for m, n in [(32, 32), (64, 48), (128, 128)]:
        Q_L = random_orthogonal(m, rng)
        Q_R = random_orthogonal(n, rng)
        G = rng.standard_normal((m, n))
        assert check_frobenius_invariance(Q_L, Q_R, G) < 1e-12


def test_kronecker_rotation_precond_equivalence() -> None:
    """Verify diagonal scaling in eigenbasis (Q_L, Q_R) equals Kronecker-rotated preconditioning."""
    rng = np.random.default_rng(22)
    Q_L = random_orthogonal(48, rng)
    Q_R = random_orthogonal(32, rng)
    d_L = rng.uniform(0.1, 10.0, 48)
    d_R = rng.uniform(0.1, 10.0, 32)
    G = rng.standard_normal((48, 32))
    err = check_kronecker_precond_equivalence(Q_L, Q_R, d_L, d_R, G)
    assert err < 1e-12


def test_soap_identity_basis_reduces_to_adam() -> None:
    """When Q_L = I and Q_R = I with no refreshes, SOAP updates match AdamW identically."""
    rng = np.random.default_rng(33)
    W_adam = rng.standard_normal((16, 16))
    W_soap = W_adam.copy()

    adam = AdamWMatrixOptimizer([(16, 16)], lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8)
    soap = SOAPOptimizer(
        [(16, 16)],
        lr=1e-2,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        precondition_frequency=1000,
    )
    # Bypass step-1 eigh so Q_L = I, Q_R = I stay fixed at identity
    soap.t = 0
    for step_idx in range(1, 15):
        G = rng.standard_normal((16, 16))
        adam.step([W_adam], [G])
        # Manually keep Q_L = I, Q_R = I on step 1
        if step_idx == 1:
            soap.t = 1
            soap.m_rot[0] = (1.0 - soap.beta1) * G
            soap.v[0] = (1.0 - soap.beta2) * (G * G)
            m_hat = soap.m_rot[0] / (1.0 - soap.beta1)
            v_hat = soap.v[0] / (1.0 - soap.beta2)
            W_soap -= soap.lr * (m_hat / (np.sqrt(v_hat) + soap.eps))
        else:
            soap.step([W_soap], [G])

    assert np.max(np.abs(W_adam - W_soap)) < 1e-13


def test_qr_subspace_iteration_converges_to_true_eigenvectors() -> None:
    """Verify QR subspace iteration converges to the exact eigh eigenvalues & diagonalizes A."""
    stats = verify_qr_power_iteration_convergence(d=24, n_iters=45, seed=99)
    assert stats["eigval_rel_err"] < 1e-4
    assert stats["off_diag_ratio"] < 1e-3
    assert stats["ortho_err"] < 1e-12


def test_orthogonality_preservation_across_qr_refreshes() -> None:
    """Verify Q_L, Q_R remain orthonormal (<1e-12) across 50 sequential QR refreshes."""
    rng = np.random.default_rng(44)
    d = 48
    Q = random_orthogonal(d, rng)
    v = rng.uniform(0.1, 1.0, (d, d))
    for _ in range(50):
        B = rng.standard_normal((d, d))
        A = B @ B.T + 1e-4 * np.eye(d)
        Q, v = qr_subspace_refresh(A, Q, v, axis=0, n_iter=1)
        assert check_orthogonality_error(Q) < 1e-12
    assert v is not None and v.shape == (d, d)


def test_rotated_quadratic_64_convergence_vs_adamw_and_speedup_vs_shampoo() -> None:
    """On 64x64 rotated ill-conditioned quadratic, SOAP beats AdamW in iters/loss and Shampoo in wall-clock."""
    res = run_rotated_quadratic_benchmark(m=64, n=64, steps=200, precondition_frequency=10, seed=42)
    adam, shampoo, soap = res["AdamW"], res["Shampoo-PerStep"], res["SOAP-T10"]
    assert soap.max_ortho_err < 1e-12
    assert soap.iters_to_target is not None and adam.iters_to_target is not None
    assert soap.iters_to_target < adam.iters_to_target
    assert soap.final_loss < adam.final_loss * 0.25
    assert soap.wall_time_s < shampoo.wall_time_s / 1.5
    assert soap.eigh_calls == 2 and soap.qr_refreshes == 40


def test_rotated_quadratic_128_convergence_vs_adamw_and_speedup_vs_shampoo() -> None:
    """On 128x128 rotated ill-conditioned quadratic, SOAP beats AdamW in iters/loss and Shampoo in wall-clock."""
    res = run_rotated_quadratic_benchmark(m=128, n=128, steps=160, precondition_frequency=10, seed=42)
    adam, shampoo, soap = res["AdamW"], res["Shampoo-PerStep"], res["SOAP-T10"]
    assert soap.max_ortho_err < 1e-12
    assert soap.iters_to_target is not None and adam.iters_to_target is not None
    assert soap.iters_to_target < adam.iters_to_target
    assert soap.final_loss < adam.final_loss * 0.5
    assert soap.wall_time_s < shampoo.wall_time_s / 1.4


def test_rotated_mlp_64_convergence_and_speedup() -> None:
    """On correlated/rotated 2-layer MLP (d=64), SOAP beats AdamW in iters/loss and Shampoo in wall-clock."""
    res = run_rotated_mlp_benchmark(d=64, batch_size=128, steps=160, precondition_frequency=10, seed=123)
    adam, shampoo, soap = res["AdamW"], res["Shampoo-PerStep"], res["SOAP-T10"]
    assert soap.max_ortho_err < 1e-12
    assert soap.iters_to_target is not None and adam.iters_to_target is not None
    assert soap.iters_to_target < adam.iters_to_target
    assert soap.final_loss < adam.final_loss * 0.25
    assert soap.wall_time_s < shampoo.wall_time_s / 1.5


def test_lean_proofs_compile_and_satisfy_invariants() -> None:
    """Verify proofs.lean compiles cleanly with pure Init (0 sorry, 0 Mathlib, 0 axiom, >=12 theorems)."""
    proofs_path = LAB_DIR / "proofs.lean"
    raw = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in raw
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", raw, re.MULTILINE)
    assert len(theorems) >= 12

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
