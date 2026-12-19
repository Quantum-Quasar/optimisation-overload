"""Unit and numerical-parity tests for `fno-spectral-fft-3d-weather-opt/`."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    aggressive_mode_drop_error,
    evaluate_distributed_weather_cluster,
    full_3d_fno_reference,
    local_halo_conv_pde_failure,
    pruned_pencil_fno_forward,
    run_all_experiments,
    tucker_factorized_spectral_forward,
)


def test_pruned_pencil_exact_fp64_parity():
    rng = np.random.default_rng(13)
    u = rng.standard_normal((12, 14, 16, 4))
    kx, ky, kz = 3, 4, 5
    W = rng.standard_normal((2 * kx, 2 * ky, kz, 4, 6)) + 1j * rng.standard_normal((2 * kx, 2 * ky, kz, 4, 6))
    ref = full_3d_fno_reference(u, W, kx, ky, kz)
    out, stats = pruned_pencil_fno_forward(u, W, kx, ky, kz)
    assert np.max(np.abs(ref - out)) < 1e-13
    assert stats["pruned_t2_elems"] < stats["pruned_t1_elems"] < stats["full_grid_complex_elems"]


def test_tucker_factorized_exact_parity_on_low_rank():
    rng = np.random.default_rng(29)
    u = rng.standard_normal((10, 10, 12, 6))
    kx, ky, kz, r = 3, 3, 4, 2
    U_in = rng.standard_normal((6, r)) + 1j * rng.standard_normal((6, r))
    G_core = rng.standard_normal((2 * kx, 2 * ky, kz, r, r)) + 1j * rng.standard_normal((2 * kx, 2 * ky, kz, r, r))
    U_out = rng.standard_normal((r, 6)) + 1j * rng.standard_normal((r, 6))
    W = np.einsum("cr,xyzrs,sd->xyzcd", U_in, G_core, U_out)
    ref = full_3d_fno_reference(u, W, kx, ky, kz)
    out = tucker_factorized_spectral_forward(u, U_in, G_core, U_out, kx, ky, kz)
    assert np.max(np.abs(ref - out)) < 1e-13


def test_local_halo_conv_receptive_field_barrier():
    err_4 = local_halo_conv_pde_failure(N=32, layers=4)
    err_8 = local_halo_conv_pde_failure(N=32, layers=8)
    assert err_4 > 0.45
    assert err_8 < err_4


def test_aggressive_mode_drop_turbulence_error():
    err_k2 = aggressive_mode_drop_error(N=32, k_keep=2, seed=42)
    err_k8 = aggressive_mode_drop_error(N=32, k_keep=8, seed=42)
    assert err_k2 > 0.50
    assert err_k8 < err_k2


def test_distributed_cluster_slab_vs_pencil_scaling():
    cl = evaluate_distributed_weather_cluster(Nx=512, Ny=512, Nz=64, P=256)
    slab = cl["Slab-1D-Decomp-FullGrid"]
    pruned = cl["Pruned-Pencil-FNO-AllToAll"]
    tucker = cl["Overlap-Factorized-Tucker-FNO"]
    assert slab.active_gpus == 64
    assert pruned.active_gpus == 256
    assert tucker.total_ms < pruned.total_ms < slab.total_ms


def test_full_experiment_suite():
    res = run_all_experiments(seed=42)
    assert res["pruned_max_err"] < 1e-13
    assert res["tucker_max_err"] < 1e-13
    assert res["tucker_param_ratio"] > 60.0
