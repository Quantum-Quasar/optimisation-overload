#!/usr/bin/env python3
"""Pytest suite for Fiedler Laplacian Eigenvector Spectral Graph Bisection."""

import math
import numpy as np

from sim import (
    SparseGraph,
    make_2d_mesh_graph,
    make_sbm_graph,
    partition_contiguous,
    partition_random,
    recursive_spectral_kway,
    sparse_lanczos_fiedler,
    sweep_cut_partition,
)


def test_laplacian_ones_nullspace() -> None:
    g = make_sbm_graph(64, n_blocks=4, p_in=0.3, p_out=0.02, seed=7)
    ones = np.ones(g.n, dtype=np.float64)
    res = g.laplacian_matvec(ones)
    assert float(np.max(np.abs(res))) < 1e-13
    assert abs(g.quad_form(ones)) < 1e-13


def test_laplacian_psd_random_vectors() -> None:
    g = make_2d_mesh_graph(12, seed=11)
    rng = np.random.default_rng(123)
    for _ in range(20):
        x = rng.standard_normal(g.n)
        assert g.quad_form(x) >= -1e-12


def test_exact_four_times_cut_identity() -> None:
    g = make_sbm_graph(128, n_blocks=4, p_in=0.25, p_out=0.01, seed=19)
    rng = np.random.default_rng(55)
    for _ in range(10):
        mask = rng.random(g.n) < 0.5
        x = np.where(mask, 1.0, -1.0)
        cut = g.cut_size(mask.astype(np.int64))
        assert abs(g.quad_form(x) - 4.0 * cut) < 1e-11


def test_disconnected_graph_lambda2_zero() -> None:
    # Two disjoint 16-cliques -> disconnected -> lambda_2 == 0
    edges = []
    for u in range(16):
        for v in range(u + 1, 16):
            edges.append((u, v))
            edges.append((u + 16, v + 16))
    g = SparseGraph(32, edges)
    lam2, v2 = sparse_lanczos_fiedler(g, normalized=False, n_iters=30, seed=5)
    assert lam2 < 1e-11, f"Expected lambda_2 = 0 on disconnected graph, got {lam2}"
    # Fiedler vector must still be orthogonal to 1
    assert abs(float(np.dot(v2, np.ones(g.n)))) < 1e-12


def test_connected_graph_lambda2_positive_and_orthogonal() -> None:
    g = make_2d_mesh_graph(16, seed=3)
    lam2, v2 = sparse_lanczos_fiedler(g, normalized=False, n_iters=80, seed=42)
    # Exact analytical lambda_2 for 16x16 grid is 2 - 2*cos(pi/16) ≈ 0.038429
    expected = 2.0 - 2.0 * math.cos(math.pi / 16.0)
    assert lam2 > 0.0
    assert abs(lam2 - expected) < 1e-4, f"Expected ~{expected:.6f}, got {lam2:.6f}"
    assert abs(float(np.dot(v2, np.ones(g.n)))) < 1e-12


def test_cheeger_inequality_holds() -> None:
    for g in (
        make_sbm_graph(128, n_blocks=4, p_in=0.25, p_out=0.01, seed=21),
        make_2d_mesh_graph(16, seed=31),
    ):
        lam2_n, v2_n = sparse_lanczos_fiedler(g, normalized=True, n_iters=80, seed=9)
        _, phi, _ = sweep_cut_partition(g, v2_n, normalized=True, balance_tol=0.49)
        assert lam2_n / 2.0 - 1e-9 <= phi <= math.sqrt(2.0 * lam2_n) + 1e-9


def test_recursive_4way_partitioning_balanced_and_beats_baselines() -> None:
    g = make_sbm_graph(256, n_blocks=4, p_in=0.22, p_out=0.004, seed=42)
    lbl_spec = recursive_spectral_kway(g, k=4, balance_tol=0.05, seed=1234)
    lbl_con = partition_contiguous(g.n, 4)
    lbl_rnd = partition_random(g.n, 4, seed=99)

    assert len(set(lbl_spec.tolist())) == 4
    counts = [int(np.sum(lbl_spec == p)) for p in range(4)]
    assert min(counts) >= 50 and max(counts) <= 78

    c_spec = g.cut_size(lbl_spec)
    assert g.cut_size(lbl_con) / max(1, c_spec) >= 3.0
    assert g.cut_size(lbl_rnd) / max(1, c_spec) >= 3.0


def test_spectral_mesh_bisection_achieves_large_cut_reduction() -> None:
    g = make_2d_mesh_graph(32, seed=202)
    lbl_spec = recursive_spectral_kway(g, k=2, balance_tol=0.05, seed=1234)
    lbl_con = partition_contiguous(g.n, 2)
    lbl_rnd = partition_random(g.n, 2, seed=101)

    c_spec = g.cut_size(lbl_spec)
    assert g.cut_size(lbl_con) / max(1, c_spec) >= 10.0
    assert g.cut_size(lbl_rnd) / max(1, c_spec) >= 10.0


def test_recursive_8way_partitioning_on_1024_nodes() -> None:
    g = make_sbm_graph(1024, n_blocks=8, p_in=0.10, p_out=0.0008, seed=101)
    lbl_spec = recursive_spectral_kway(g, k=8, balance_tol=0.05, seed=1234)
    assert len(set(lbl_spec.tolist())) == 8
    c_spec = g.cut_size(lbl_spec)
    c_con = g.cut_size(partition_contiguous(g.n, 8))
    assert c_con / max(1, c_spec) >= 5.0
