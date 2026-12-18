"""Unit and numerical-parity tests for continual-lora-merging-catastrophe."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from merging_algorithms import (
    OrthoMoELoRAMerger,
    OrthoSubspaceLoRAMerger,
    append_orthonormal_basis,
    dare_sparsify,
    eval_accuracy,
    evaluate_method_continual,
    generate_continual_benchmark,
    linear_avg_merge,
    ties_merge,
    unscaled_sum_merge,
)


def test_ortho_subspace_fp64_zero_backward_interference():
    """Null-space projection must yield <1e-13 FP64 drift on base and all prior tasks."""
    suite = generate_continual_benchmark(K=10, d=128, rank=8, seed=123)
    merger = OrthoSubspaceLoRAMerger(d=128, base_basis=suite.base_task.subspace_basis)
    base_ref = suite.base_task.X_test @ suite.W0.T

    prev_outputs = {}
    for task in suite.tasks[:8]:
        eta = merger.merge_adapter(task.delta_w, task.subspace_basis, task.task_id)
        assert eta == pytest.approx(1.0, abs=1e-10)
        W_eff = suite.W0 + merger.delta_w
        assert np.max(np.abs((suite.base_task.X_test @ W_eff.T) - base_ref)) < 1e-13
        for tid, ref in prev_outputs.items():
            prev_task = suite.tasks[tid - 1]
            assert np.max(np.abs((prev_task.X_test @ W_eff.T) - ref)) < 1e-13
        prev_outputs[task.task_id] = task.X_test @ W_eff.T


def test_subspace_saturation_pigeonhole_wall():
    """After filling d=128 with 1 base block (r=8) + 15 task blocks (r=8), null_dim == 0."""
    suite = generate_continual_benchmark(K=18, d=128, rank=8, seed=42)
    merger = OrthoSubspaceLoRAMerger(d=128, base_basis=suite.base_task.subspace_basis)
    for idx in range(15):
        eta = merger.merge_adapter(
            suite.tasks[idx].delta_w, suite.tasks[idx].subspace_basis, idx + 1
        )
        assert eta > 0.999
    assert merger.used_rank == 128
    assert merger.null_dim == 0

    # Any task beyond capacity 16*8 = 128 gets zeroed out completely
    for idx in range(15, 18):
        dw_p, eta = merger.project_to_nullspace(suite.tasks[idx].delta_w)
        assert eta == 0.0
        assert np.all(dw_p == 0.0)


def test_linear_avg_exact_1_over_k_dilution():
    """For pairwise-orthogonal adapters of equal norm S, ||(1/K) sum DW_i||_F = S / sqrt(K)
    and per-task projection norm scales by exact factor 1/K."""
    suite = generate_continual_benchmark(K=8, d=128, rank=8, seed=7)
    deltas = [t.delta_w for t in suite.tasks]
    dw_lin = linear_avg_merge(deltas)
    for t in suite.tasks:
        orig_out = t.X_test @ t.delta_w.T
        lin_out = t.X_test @ dw_lin.T
        ratio = np.linalg.norm(lin_out, "fro") / np.linalg.norm(orig_out, "fro")
        assert ratio == pytest.approx(1.0 / 8.0, rel=1e-6)


def test_ties_sign_election_and_disjoint_merge():
    """TIES resolves sign conflicts by total magnitude mass and averages only aligned entries."""
    a = np.array([[4.0, -1.0], [0.0, 2.0]])
    b = np.array([[2.0, -3.0], [0.0, -5.0]])
    c = np.array([[-1.0, 1.0], [0.0, 1.0]])
    merged = ties_merge([a, b, c], trim_density=1.0, scaling=1.0)
    # (0,0): mass = +5 > 0 -> mean(4, 2) = 3.0
    assert merged[0, 0] == pytest.approx(3.0)
    # (0,1): mass = -3 < 0 -> mean(-1, -3) = -2.0
    assert merged[0, 1] == pytest.approx(-2.0)
    # (1,1): mass = -2 < 0 -> mean(-5) = -5.0
    assert merged[1, 1] == pytest.approx(-5.0)


def test_dare_variance_scaling_matches_theory():
    """Empirical DARE MSE ratio matches exact p / (1 - p) across p in {0.5, 0.9}."""
    rng_mat = np.random.default_rng(11)
    U, _ = np.linalg.qr(rng_mat.standard_normal((64, 8)))
    V, _ = np.linalg.qr(rng_mat.standard_normal((64, 8)))
    dw = U @ V.T
    dw_norm_sq = float(np.linalg.norm(dw, "fro") ** 2)

    for p in [0.5, 0.9]:
        rng = np.random.default_rng(99)
        errs = [
            float(np.linalg.norm(dare_sparsify(dw, p, rng) - dw, "fro") ** 2) / dw_norm_sq
            for _ in range(40)
        ]
        theo = p / (1.0 - p)
        assert np.mean(errs) == pytest.approx(theo, rel=0.15)


def test_ortho_moe_spawns_experts_and_preserves_accuracy_past_saturation():
    """OrthoMoE-LoRA spawns multiple banks past gamma*d and maintains ~100% accuracy & 0 BWT."""
    suite = generate_continual_benchmark(K=24, d=128, rank=8, seed=42)
    metrics = evaluate_method_continual(suite, method="ortho_moe", K=24, gamma=0.75, tau_retain=0.75)
    assert metrics.num_experts >= 3
    assert metrics.num_experts < 24  # Strict compression over unmerged pool
    assert metrics.avg_acc >= 0.99
    assert metrics.base_acc >= 0.999
    assert abs(metrics.bwt) < 1e-12
    assert metrics.router_acc >= 0.99


def test_append_orthonormal_basis_preserves_orthonormality():
    """Two-pass Gram-Schmidt + SVD maintains Q^T Q = I to <1e-14."""
    rng = np.random.default_rng(5)
    Q = np.zeros((64, 0), dtype=np.float64)
    for _ in range(6):
        V = rng.standard_normal((64, 8))
        Q, _ = append_orthonormal_basis(Q, V)
    assert Q.shape == (64, 48)
    gram_err = np.max(np.abs(Q.T @ Q - np.eye(48)))
    assert gram_err < 1e-14


def test_determinism_same_seed():
    """Same seed produces bit-identical metrics."""
    s1 = generate_continual_benchmark(K=8, d=128, rank=8, seed=42)
    s2 = generate_continual_benchmark(K=8, d=128, rank=8, seed=42)
    m1 = evaluate_method_continual(s1, "ortho_moe", K=8, seed=42)
    m2 = evaluate_method_continual(s2, "ortho_moe", K=8, seed=42)
    assert m1.avg_acc == m2.avg_acc
    assert m1.bwt == m2.bwt
    assert m1.spectral_norm_ratio == m2.spectral_norm_ratio
