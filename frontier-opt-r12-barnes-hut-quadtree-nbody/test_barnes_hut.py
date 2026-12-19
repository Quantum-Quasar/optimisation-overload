"""Pytest suite for Barnes-Hut O(N log N) Quadtree (`frontier-opt-r12-barnes-hut-quadtree-nbody`)."""

from __future__ import annotations

import pathlib
import subprocess

import numpy as np
import pytest

from sim import (
    barnes_hut_forces,
    build_quadtree,
    exact_nbody_forces,
    generate_clustered_particles,
    relative_l2_error,
)


def test_quadtree_mass_and_center_of_mass_conservation() -> None:
    """Root monopole exactly conserves total mass and center-of-mass across all particles."""
    pos, mass = generate_clustered_particles(500, seed=7)
    tree = build_quadtree(pos, mass)
    tot_m = float(np.sum(mass))
    true_com_x = float(np.sum(mass * pos[:, 0]) / tot_m)
    true_com_y = float(np.sum(mass * pos[:, 1]) / tot_m)

    assert tree.mass[0] == pytest.approx(tot_m, rel=1e-12)
    assert tree.com_x[0] == pytest.approx(true_com_x, rel=1e-12)
    assert tree.com_y[0] == pytest.approx(true_com_y, rel=1e-12)

    # Verify every internal node's mass equals the sum of its children's masses
    for nid in range(tree.cx.shape[0]):
        if not tree.is_leaf[nid]:
            ch = tree.children[nid]
            valid_ch = ch[ch >= 0]
            assert tree.mass[nid] == pytest.approx(float(np.sum(tree.mass[valid_ch])), rel=1e-12)


def test_theta_zero_exact_equivalence_to_all_pairs() -> None:
    """At theta = 0.0, Barnes-Hut visits every leaf and matches exact O(N^2) to < 1e-12."""
    pos, mass = generate_clustered_particles(400, seed=42)
    f_exact, exact_inter, _ = exact_nbody_forces(pos, mass)
    f_bh, bh_inter, _ = barnes_hut_forces(pos, mass, theta=0.0)

    assert bh_inter == exact_inter
    assert relative_l2_error(f_bh, f_exact) < 1e-12


def test_coincident_duplicate_particles_safe_and_exact() -> None:
    """Duplicate/coincident particles terminate cleanly at max_depth without infinite recursion."""
    rng = np.random.default_rng(13)
    pos = rng.standard_normal((60, 2))
    # Inject 6 exact coincident duplicates at (0.5, -0.5)
    pos[:6] = np.array([0.5, -0.5])
    mass = rng.uniform(0.5, 2.0, size=60)

    tree = build_quadtree(pos, mass, max_depth=14)
    assert tree.max_depth_reached <= 14

    f_exact, _, _ = exact_nbody_forces(pos, mass)
    f_bh0, _, _ = barnes_hut_forces(pos, mass, theta=0.0, tree=tree)
    assert relative_l2_error(f_bh0, f_exact) < 1e-12


def test_monotone_error_vs_theta_and_large_theta_breakdown() -> None:
    """Relative error increases monotonically with theta and breaks down at theta = 2.0."""
    pos, mass = generate_clustered_particles(500, seed=42)
    f_exact, _, _ = exact_nbody_forces(pos, mass)

    errs = []
    for th in (0.0, 0.3, 0.5, 0.8, 2.0):
        f_bh, _, _ = barnes_hut_forces(pos, mass, theta=th)
        errs.append(relative_l2_error(f_bh, f_exact))

    assert errs[0] < 1e-12
    assert errs[0] < errs[1] < errs[2] < errs[3] < errs[4]
    assert errs[2] < 0.01    # < 1% at theta=0.5
    assert errs[4] > 0.10    # > 10% breakdown at theta=2.0


def test_interaction_count_subquadratic_nlogn_scaling() -> None:
    """Interaction reduction ratio grows strictly from N=500 -> N=2000 -> N=5000 at theta=0.5."""
    reductions = []
    for n in (500, 2000, 5000):
        pos, mass = generate_clustered_particles(n, seed=42)
        _, bh_inter, _ = barnes_hut_forces(pos, mass, theta=0.5)
        reductions.append((n * (n - 1)) / bh_inter)

    assert reductions[0] < reductions[1] < reductions[2]
    assert reductions[1] > 10.0
    assert reductions[2] > 25.0


def test_geometric_gnn_rbf_kernel_variant() -> None:
    """Geometric-GNN inverse-squared radial kernel matches exact at theta=0 and <1.5% at theta=0.5."""
    pos, mass = generate_clustered_particles(500, seed=21)
    f_exact, _, _ = exact_nbody_forces(pos, mass, kernel="gnn_rbf")
    f_bh0, _, _ = barnes_hut_forces(pos, mass, theta=0.0, kernel="gnn_rbf")
    f_bh05, bh_inter, _ = barnes_hut_forces(pos, mass, theta=0.5, kernel="gnn_rbf")

    assert relative_l2_error(f_bh0, f_exact) < 1e-12
    assert relative_l2_error(f_bh05, f_exact) < 0.015
    assert (500 * 499) / bh_inter > 5.0


def test_wall_clock_speedup_at_N5000() -> None:
    """Level-synchronous Barnes-Hut beats vectorized NumPy O(N^2) at N=5000, theta=0.5."""
    pos, mass = generate_clustered_particles(5000, seed=42)
    f_exact, _, t_exact = exact_nbody_forces(pos, mass)
    f_bh, bh_inter, t_bh = barnes_hut_forces(pos, mass, theta=0.5)

    assert relative_l2_error(f_bh, f_exact) < 0.02
    assert (5000 * 4999) / bh_inter > 25.0
    assert t_exact / max(1e-9, t_bh) >= 1.5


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
