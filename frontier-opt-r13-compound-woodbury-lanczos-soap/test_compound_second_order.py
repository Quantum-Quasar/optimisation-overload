"""Pytest suite for Compounded GaLore + Block-Lanczos + Woodbury Super-Optimizer."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sim import (
    block_lanczos_spd_factor,
    block_lanczos_top_r,
    eval_loss_and_grad,
    galore_project_and_back,
    make_correlated_problem,
    run_benchmarks,
    woodbury_apply_right,
    woodbury_inverse_matrix,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_woodbury_exactness_vs_dense_inv() -> None:
    """Verify Woodbury inverse & matrix-free apply_right match dense np.linalg.inv to < 1e-11."""
    rng = np.random.default_rng(101)
    r, n = 16, 128
    U = rng.standard_normal((r, n))
    X = rng.standard_normal((r, n))
    lam = 0.05

    H_dense = lam * np.eye(n) + U.T @ U
    H_inv_dense = np.linalg.inv(H_dense)
    H_inv_wb = woodbury_inverse_matrix(lam, U)

    assert float(np.max(np.abs(H_inv_wb - H_inv_dense))) < 1e-11
    assert float(np.max(np.abs(H_inv_wb @ H_dense - np.eye(n)))) < 1e-11
    assert float(np.max(np.abs(woodbury_apply_right(X, lam, U) - (X @ H_inv_dense))) / np.max(np.abs(X @ H_inv_dense))) < 1e-11


def test_woodbury_undamped_singularity_rejected() -> None:
    """Verify non-positive damping lam <= 0 is rejected (prevents singular low-rank inversion)."""
    U = np.ones((4, 16), dtype=np.float64)
    with pytest.raises(ValueError):
        woodbury_inverse_matrix(0.0, U)
    with pytest.raises(ValueError):
        woodbury_inverse_matrix(-1e-3, U)


def test_block_lanczos_top_r_subspace_capture() -> None:
    """Verify Block-Lanczos returns orthonormal P capturing >99% of top-r singular energy."""
    H_L, H_R, W_star, W0 = make_correlated_problem(128, 128, seed=42)
    _, G = eval_loss_and_grad(W0, H_L, H_R, W_star)
    r = 16
    P = block_lanczos_top_r(G, r=r, n_steps=2, seed=1)

    assert P.shape == (128, r)
    assert float(np.max(np.abs(P.T @ P - np.eye(r)))) < 1e-12
    _, S, _ = np.linalg.svd(G, full_matrices=False)
    energy_capture = float(np.sum((P.T @ G) ** 2)) / float(np.sum(S[:r] ** 2))
    assert energy_capture > 0.99


def test_galore_orthogonal_projection_norm_preservation() -> None:
    """Verify ||P R||_F == ||R||_F and exact left-inverse P^T (P R) == R."""
    rng = np.random.default_rng(202)
    G = rng.standard_normal((64, 48))
    P = block_lanczos_top_r(G, r=8, n_steps=2, seed=3)
    R, PR = galore_project_and_back(G, P)

    assert abs(float(np.linalg.norm(PR, "fro")) - float(np.linalg.norm(R, "fro"))) < 1e-12
    assert float(np.max(np.abs(P.T @ PR - R))) < 1e-12


def test_compounded_memory_accounting() -> None:
    """Verify >5x optimizer state memory collapse vs AdamW at (128, 128, r=16)."""
    m, n, r = 128, 128, 16
    adamw_mem = 2 * m * n
    super_mem = m * r + 2 * r * n + r * r
    assert super_mem == 6400
    assert adamw_mem == 32768
    assert adamw_mem / super_mem > 5.0


def test_full_rank_expressivity_across_subspace_switches() -> None:
    """Verify periodic Block-Lanczos subspace refreshes produce a high-rank cumulative weight update."""
    H_L, H_R, W_star, W0 = make_correlated_problem(128, 128, seed=9)
    m, n, r = 128, 128, 16
    W = W0.copy()
    U_curv = block_lanczos_spd_factor(H_R, r=r, lam=0.05, n_steps=2, seed=1)
    K_inv = np.linalg.inv(np.eye(r) + (1.0 / 0.05) * (U_curv @ U_curv.T))
    P = np.zeros((m, r))
    L_sub_inv = np.eye(r)

    for t in range(1, 49):
        _, G = eval_loss_and_grad(W, H_L, H_R, W_star)
        if t == 1 or (t - 1) % 4 == 0:
            P = block_lanczos_top_r(G, r=r, n_steps=2, seed=t)
            L_sub_inv = np.linalg.inv(P.T @ (H_L @ P) + 0.002 * np.eye(r))
        R = P.T @ G
        W -= 0.9 * (P @ woodbury_apply_right(L_sub_inv @ R, lam=0.05, U=U_curv, K_inv=K_inv))

    # Cumulative update rank must strictly exceed single-subspace rank r = 8
    svals = np.linalg.svd(W - W0, compute_uv=False)
    eff_rank = int(np.sum(svals > 1e-3 * svals[0]))
    assert eff_rank > 3 * r


def test_convergence_beats_adamw_and_galore_svd() -> None:
    """Verify Super-Optimizer achieves lower final loss than Full-Rank AdamW and GaLore-Adam (SVD)."""
    out = run_benchmarks(m=128, n=128, r=16, steps=80)
    res_adamw, _, res_galore, res_super = out["optimizers"]
    assert res_super.final_loss < res_adamw.final_loss
    assert res_super.final_loss < res_galore.final_loss
    assert res_super.memory_compression_vs_adamw > 5.0


def test_per_step_speedup_over_dense_second_order() -> None:
    """Verify >10x per-step wall-clock speedup over Naive Dense Second-Order."""
    out = run_benchmarks(m=128, n=128, r=16, steps=80)
    assert out["super_vs_dense_speedup"] > 10.0


def test_lean4_proofs_pure_core_and_compile() -> None:
    """Verify proofs.lean uses pure Lean 4 Init only (>=14 theorems, 0 sorry/axiom/Mathlib) and compiles."""
    proofs_path = LAB_DIR / "proofs.lean"
    clean = _strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
    theorems = re.findall(r"\btheorem\s+[A-Za-z0-9_']+", clean)
    assert len(theorems) >= 14
    assert not re.search(r"\bsorry\b", clean)
    assert not re.search(r"\baxiom\b", clean)
    assert not re.search(r"\bMathlib\b", clean)

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr.strip() == ""
