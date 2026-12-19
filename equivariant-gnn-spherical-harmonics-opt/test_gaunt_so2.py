"""Pytest suite for `equivariant-gnn-spherical-harmonics-opt`."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    random_so3_matrix,
    wigner_D_matrix,
    wigner_D_block_diag,
    apply_wigner_D,
    spherical_harmonics_vector,
    clebsch_gordan,
    exact_flop_counts,
    run_degree_sweep,
    probe_graveyard_failures,
)


@pytest.mark.parametrize("l", [0, 1, 2, 3, 4, 5, 6])
def test_wigner_D_unitarity_and_homomorphism(l: int) -> None:
    rng = np.random.default_rng(100 + l)
    R1 = random_so3_matrix(rng)
    R2 = random_so3_matrix(rng)
    D1 = wigner_D_matrix(l, R1)
    D2 = wigner_D_matrix(l, R2)
    D12 = wigner_D_matrix(l, R1 @ R2)
    # Unitarity: D^H D = I
    assert np.max(np.abs(D1.conj().T @ D1 - np.eye(2 * l + 1))) < 1e-13
    # Group homomorphism: D(R1 R2) = D(R1) D(R2)
    assert np.max(np.abs(D12 - (D1 @ D2))) < 1e-13


def test_spherical_harmonics_exact_equivariance() -> None:
    rng = np.random.default_rng(2026)
    L = 6
    r_hat = rng.standard_normal(3)
    r_hat /= np.linalg.norm(r_hat)
    R = random_so3_matrix(rng)
    D_R = wigner_D_block_diag(L, R)
    y_rot_input = spherical_harmonics_vector(L, R @ r_hat)
    y_rot_output = apply_wigner_D(D_R, spherical_harmonics_vector(L, r_hat), L, adjoint=False)
    assert np.max(np.abs(y_rot_input - y_rot_output)) < 1e-13


def test_clebsch_gordan_orthogonality_and_selection_rules() -> None:
    # Selection rule: m1 + m2 != m3 -> 0
    assert clebsch_gordan(2, 1, 2, 1, 3, 1) == 0.0
    # Triangle rule violation -> 0
    assert clebsch_gordan(1, 0, 1, 0, 3, 0) == 0.0
    # Orthogonality for l1=2, l2=2 -> sum_{m1,m2} |C(2,m1;2,m2|l3,m3)|^2 == 1
    for l3 in range(0, 5):
        for m3 in range(-l3, l3 + 1):
            norm_sq = sum(
                clebsch_gordan(2, m1, 2, m3 - m1, l3, m3) ** 2
                for m1 in range(-2, 3)
                if -2 <= m3 - m1 <= 2
            )
            assert abs(norm_sq - 1.0) < 1e-13


def test_degree_sweep_exact_equivariance_and_parity() -> None:
    rows = run_degree_sweep(max_L=6)
    assert len(rows) == 6
    for r in rows:
        assert r["parity_err"] < 1e-12
        assert r["equiv_err"] < 1e-12
    # L = 6 headline FLOP speedup > 100x
    assert rows[-1]["dense_cg_macs"] == 117649
    assert rows[-1]["so2_total_macs"] == 1141
    assert rows[-1]["flop_speedup_vs_dense"] > 103.0


def test_exact_flop_counts_monotonic_advantage() -> None:
    ratios = [exact_flop_counts(L)["flop_speedup_vs_dense"] for L in range(1, 7)]
    assert all(ratios[i] < ratios[i + 1] for i in range(len(ratios) - 1))


def test_graveyard_failure_modes_quantified() -> None:
    gv = probe_graveyard_failures()
    assert gv["G1_dense_cg_L6_explosion"]["flop_speedup_vs_dense"] > 100.0
    assert gv["G2_m_truncation_equivariance_loss"]["rel_err_vs_exact"] > 0.5
    assert gv["G3_missing_inverse_wigner_rotation"]["equivariance_err"] > 1.0
    assert gv["G4_small_L1_rotation_overhead"]["rot_fraction_of_so2"] > 0.75
