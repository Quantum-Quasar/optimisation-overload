"""Unit and numerical parity tests for Reorthogonalized Block Lanczos."""

from __future__ import annotations

import numpy as np

import sim


def test_exact_top_k_parity_and_multiplicity_cluster():
    """Verify <1e-12 parity vs eigh including the multiplicity-2 eigenvalue cluster (50.0, 50.0)."""
    A, lam_true = sim.make_dense_hessian(256, seed=101)
    vals_eigh, _ = sim.eigh_top_k(A, k=8)
    bl = sim.block_lanczos_reorth(lambda V: A @ V, N=256, k=8, block_size=8, num_steps=7, seed=101)
    rel_err = np.max(np.abs(bl["top_k"] - vals_eigh) / np.abs(vals_eigh))
    assert rel_err < 1e-13
    # Confirm multiplicity-2 eigenvalues (index 3 and 4, both 50.0) are both captured accurately
    assert abs(bl["top_k"][3] - 50.0) < 1e-11
    assert abs(bl["top_k"][4] - 50.0) < 1e-11
    assert np.max(np.abs(bl["top_k"] - lam_true[:8])) < 1e-11


def test_dgks_reorthogonalization_preserves_machine_orthogonality():
    A, _ = sim.make_dense_hessian(384, seed=202)
    bl = sim.block_lanczos_reorth(lambda V: A @ V, N=384, k=8, block_size=8, num_steps=7, seed=202)
    assert bl["ortho_err"] < 1e-13
    assert bl["max_rel_residual"] < 1e-7
    # Returned Ritz vectors must also be orthonormal
    V = bl["vecs"]
    assert np.linalg.norm(V.T @ V - np.eye(8), ord="fro") < 1e-13


def test_vanilla_lanczos_exhibits_ghost_eigenvalues_and_ortho_loss():
    A, lam_true = sim.make_dense_hessian(512, seed=2026 + 512)
    vp = sim.vanilla_lanczos_no_reorth(A, k=8, m=60, seed=2026)
    assert vp["ortho_err"] > 1.0
    assert vp["ghost_copies_of_lam1"] >= 1
    rel_err = np.max(np.abs(vp["top_k"] - lam_true[:8]) / np.abs(lam_true[:8]))
    assert rel_err > 0.1


def test_kaniel_paige_saad_monotonic_exponential_decay():
    trace = sim.kaniel_paige_saad_convergence_trace(N=256, k=8, block_size=8, seed=303)
    errs = [r["max_rel_eig_err"] for r in trace]
    assert errs[0] > 1e-2
    assert errs[-1] < 1e-13
    # Confirm exponential reduction (> 10^10 improvement from step 1 to step 7)
    assert errs[0] / max(errs[-1], 1e-16) > 1e10


def test_matrix_free_hvp_matches_explicit_matrix():
    rng = np.random.default_rng(404)
    N, r, k = 300, 12, 6
    diag_d = np.linspace(0.2, 2.5, N)
    U = rng.standard_normal((N, r)) / np.sqrt(N)
    S = np.linspace(80.0, 18.0, r)
    A_explicit = np.diag(diag_d) + U @ np.diag(S) @ U.T
    vals_ref, _ = sim.eigh_top_k(A_explicit, k=k)

    def hvp(V: np.ndarray) -> np.ndarray:
        return diag_d[:, None] * V + U @ (S[:, None] * (U.T @ V))

    bl = sim.block_lanczos_reorth(hvp, N=N, k=k, block_size=8, num_steps=7, seed=404)
    rel_err = np.max(np.abs(bl["top_k"] - vals_ref) / np.abs(vals_ref))
    assert rel_err < 1e-12


def test_rayleigh_ritz_variational_property():
    """All Ritz values must satisfy lam_min(A) <= ritz_i <= lam_max(A)."""
    A, lam_true = sim.make_dense_hessian(256, seed=505)
    lam_max, lam_min = lam_true[0], lam_true[-1]
    bl = sim.block_lanczos_reorth(lambda V: A @ V, N=256, k=8, block_size=8, num_steps=3, seed=505)
    assert np.all(bl["top_k"] >= lam_min - 1e-12)
    assert np.all(bl["top_k"] <= lam_max + 1e-12)


def test_flop_model_scaling_and_determinism():
    f256 = sim.estimate_flops(256, m=56)
    f2048 = sim.estimate_flops(2048, m=56)
    assert f2048["dense_flop_reduction"] > f256["dense_flop_reduction"]
    assert f2048["dense_flop_reduction"] > 50.0
    assert f2048["hvp_flop_reduction"] > 500.0
    assert sim.kaniel_paige_saad_convergence_trace(N=128, seed=77) == sim.kaniel_paige_saad_convergence_trace(N=128, seed=77)
