"""Unit and numerical-parity tests for `equi-gnn-spherical-harmonics-opt/`."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    build_real_gaunt_tensor,
    build_so2_z_aligned_matrix,
    build_wigner_d_blocks,
    block_sparse_gaunt_channel_mix,
    dense_so3_gaunt_tp,
    evaluate_roofline,
    gaunt_fused_so2_tp,
    naive_drop_high_l_baseline,
    random_so3,
    rotation_align_to_z,
    run_all_experiments,
    sph_harm_vector,
)


def test_wigner_d_orthogonality_and_equivariance():
    rng = np.random.default_rng(7)
    l_max = 4
    R = random_so3(rng)
    D = build_wigner_d_blocks(l_max, R)
    # Orthogonal matrix: D^T D = I
    assert np.max(np.abs(D.T @ D - np.eye(D.shape[0]))) < 1e-13
    # D(R) Y(r) = Y(R r)
    r = rng.standard_normal(3)
    r /= np.linalg.norm(r)
    lhs = D @ sph_harm_vector(l_max, r)
    rhs = sph_harm_vector(l_max, R @ r)
    assert np.max(np.abs(lhs - rhs)) < 1e-13


def test_z_alignment_maps_vector_to_north_pole():
    rng = np.random.default_rng(11)
    for _ in range(10):
        r = rng.standard_normal(3)
        r /= np.linalg.norm(r)
        R = rotation_align_to_z(r)
        assert np.max(np.abs(R @ r - np.array([0.0, 0.0, 1.0]))) < 1e-14
        assert abs(np.linalg.det(R) - 1.0) < 1e-14


def test_gaunt_so2_exact_fp64_parity():
    rng = np.random.default_rng(42)
    l_max = 3
    G = build_real_gaunt_tensor(l_max)
    M_z = build_so2_z_aligned_matrix(G, l_max)
    r = rng.standard_normal((8, 3))
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    x = rng.standard_normal((8, 4, (l_max + 1) ** 2))
    ref = dense_so3_gaunt_tp(x, r, G, l_max)
    so2 = gaunt_fused_so2_tp(x, r, M_z, l_max)
    assert np.max(np.abs(ref - so2)) < 1e-13


def test_block_sparse_gaunt_prunes_odd_parity():
    rng = np.random.default_rng(99)
    l_max = 4
    G = build_real_gaunt_tensor(l_max)
    r = rng.standard_normal((4, 3))
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    x = rng.standard_normal((4, 6, (l_max + 1) ** 2))
    rw = rng.standard_normal((4, l_max + 1, 6, 6))
    out, stats = block_sparse_gaunt_channel_mix(x, r, rw, G, l_max)
    assert stats["valid_gaunt_triples"] == 42
    assert stats["pruned_triples"] == 83
    assert out.shape == (4, 6, 25)


def test_truncation_l1_fails_quadrupole():
    rng = np.random.default_rng(123)
    l_max = 3
    G = build_real_gaunt_tensor(l_max)
    r = rng.standard_normal((6, 3))
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    x_quad = np.zeros((6, 4, (l_max + 1) ** 2))
    x_quad[:, :, 4:9] = rng.standard_normal((6, 4, 5))
    ref = dense_so3_gaunt_tp(x_quad, r, G, l_max)
    trunc = naive_drop_high_l_baseline(x_quad, r, G, l_max)
    rel_err = np.linalg.norm(ref - trunc) / np.linalg.norm(ref)
    assert rel_err > 0.999


def test_roofline_scaling_and_full_suite():
    rf4 = evaluate_roofline(E=65536, C=128, L=4)
    rf6 = evaluate_roofline(E=65536, C=128, L=6)
    assert rf4["Dense-Unfused-CG-HBM"].b200_ms / rf4["Gaunt-Fused-SO2-TP"].b200_ms > 25.0
    assert rf6["Dense-Unfused-CG-HBM"].b200_ms / rf6["Gaunt-Fused-SO2-TP"].b200_ms > 49.0
    res = run_all_experiments(seed=42)
    assert res["so2_max_err"] < 1e-13
    assert res["fp16_equiv_err"] > 1e-4
