"""Unit & numerical-parity tests for `dft-neural-xc-functional-accel/`."""

import math
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    dft_vs_mlip_scaling,
    falsify_hard_cutoff_mlip,
    falsify_nonconservative_direct_force,
    make_atomic_system,
    mlip_allpairs_reference,
    mlip_cell_linked_half_shell,
    neural_xc_meta_gga_eval,
    verify_force_energy_fd,
)


def test_cell_linked_exact_parity_and_momentum():
    pos, box = make_atomic_system(n_atoms=96, box_len=15.0, seed=13)
    e_ref, f_ref, _ = mlip_allpairs_reference(pos, box, r_c=4.2, smooth=True)
    e_cell, f_cell, _ = mlip_cell_linked_half_shell(pos, box, r_c=4.2, smooth=True)
    assert abs(e_ref - e_cell) < 1e-12
    assert np.max(np.abs(f_ref - f_cell)) < 1e-12
    assert np.linalg.norm(np.sum(f_cell, axis=0)) < 1e-12


def test_conservative_force_finite_difference():
    pos, box = make_atomic_system(n_atoms=64, box_len=14.0, seed=21)
    assert verify_force_energy_fd(pos, box, r_c=4.5, smooth=True, eps=1e-6) < 1e-8


def test_neural_xc_lieb_oxford_and_ueg():
    rng = np.random.default_rng(7)
    weights = {"W1": rng.standard_normal((2, 16)) * 2.0, "W2": rng.standard_normal((16,)) * 2.0}
    rho = rng.uniform(1e-3, 100.0, size=(512,))
    grad_n = rng.uniform(0.0, 50.0, size=(512,))
    tau = (grad_n**2) / (8.0 * rho) + rng.uniform(0.01, 50.0, size=(512,))
    _, _, _, F_xc = neural_xc_meta_gga_eval(rho, grad_n, tau, weights)
    assert np.all(F_xc >= 1.0 - 1e-15)
    assert np.all(F_xc <= 2.273)

    rho_u = np.array([0.5, 3.0])
    tau_u = 0.3 * (3.0 * math.pi**2) ** (2.0 / 3.0) * (rho_u ** (5.0 / 3.0))
    _, _, _, F_u = neural_xc_meta_gga_eval(rho_u, np.zeros(2), tau_u, weights)
    assert np.max(np.abs(F_u - 1.0)) < 1e-15


def test_falsify_nonconservative_direct_force():
    res = falsify_nonconservative_direct_force(seed=42)
    assert res["closed_loop_work_eV"] > 1.0
    assert res["net_momentum_err"] > 1.0


def test_falsify_hard_cutoff_discontinuity():
    res = falsify_hard_cutoff_mlip(r_c=4.5, eps=1e-4)
    assert res["hard_cutoff_fd_err"] > 10.0
    assert res["smooth_cutoff_fd_err"] < 1e-6


def test_thousand_x_dft_scaling():
    by_n = {pt.n_atoms: pt for pt in dft_vs_mlip_scaling((128, 256, 512, 2048))}
    assert by_n[256].speedup_vs_dft > 1000.0
    assert by_n[512].speedup_vs_dft > 10000.0
    assert by_n[2048].speedup_vs_allpairs > 20.0
