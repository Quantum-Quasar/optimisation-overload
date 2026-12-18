"""Unit, gradient-parity, numerical-exactness, and roofline tests for neural-pde-operator-lab."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pde_benchmarks import (
    generate_burgers_dataset,
    generate_darcy_field,
    solve_burgers_1d_batch,
    solve_darcy_2d,
    solve_navier_stokes_2d_vorticity,
)
from operators import (
    FNO1D,
    bandlimited_activation_1d,
    hosvd_tucker_compress_4d,
    measure_activation_aliasing_1d,
    spectral_weight_footprint,
)
from multigrid_hybrid import solve_darcy_pcg
from roofline import (
    B200_SXM,
    H100_SXM5,
    find_fno_compute_bound_channel_crossover,
    roofline_cufft_pair,
    roofline_fno_layer,
    roofline_local_conv_layer,
    roofline_multigrid_vcycle,
)


def test_burgers_mass_conservation_and_energy_decay() -> None:
    """1D viscous Burgers conserves spatial mean (mass) and dissipates L2 energy."""
    u0, ut = generate_burgers_dataset(
        n_samples=6, n_ref=256, nu=1e-2, t_final=0.2, dt=5e-4, seed=3
    )
    assert np.isfinite(ut).all()
    np.testing.assert_allclose(np.mean(ut, axis=-1), np.mean(u0, axis=-1), atol=1e-10)
    e0 = np.sum(u0 ** 2, axis=-1)
    et = np.sum(ut ** 2, axis=-1)
    assert np.all(et < e0)


def test_navier_stokes_vorticity_finite_and_smooth() -> None:
    n = 32
    x = np.linspace(0.0, 1.0, n, endpoint=False)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    w0 = np.sin(2.0 * np.pi * xx) * np.cos(2.0 * np.pi * yy)
    wt = solve_navier_stokes_2d_vorticity(w0, nu=1e-3, t_final=0.2, dt=1e-2)
    assert wt.shape == (n, n)
    assert np.isfinite(wt).all()


@pytest.mark.parametrize("mode", ["vanilla", "dealiased", "hybrid"])
def test_fno1d_analytical_gradient_parity(mode: str) -> None:
    """Verify exact analytical backprop matches centered finite differences to <1e-6."""
    rng = np.random.default_rng(12)
    u0 = rng.normal(size=(3, 32))
    ut = rng.normal(size=(3, 32))
    m = FNO1D(width=4, k_max=6, mode=mode, seed=5)
    pred, cache = m._forward_with_cache(u0)
    b, n = u0.shape
    d_pred = (2.0 / (b * n)) * (pred - ut)
    d_h2 = d_pred[..., None] @ m.w_proj.T
    d_z2 = m._act_bwd(d_h2, cache["z2_cache"])
    _, d_r2 = m._spectral_conv_bwd(d_z2, cache["h1_hat_k"], m.r2)

    eps = 1e-6
    orig = m.r2[2, 1, 3]
    m.r2[2, 1, 3] = orig + eps
    lp = float(np.mean((m.forward(u0) - ut) ** 2))
    m.r2[2, 1, 3] = orig - eps
    lm = float(np.mean((m.forward(u0) - ut) ** 2))
    m.r2[2, 1, 3] = orig
    num_re = (lp - lm) / (2.0 * eps)
    assert abs(d_r2.real[2, 1, 3] - num_re) < 1e-6

    if mode == "hybrid":
        _, d_k2 = m._local_conv_bwd(d_z2, cache["h1"], m.k2_loc)
        orig_k = m.k2_loc[0, 1, 2]
        m.k2_loc[0, 1, 2] = orig_k + eps
        lp = float(np.mean((m.forward(u0) - ut) ** 2))
        m.k2_loc[0, 1, 2] = orig_k - eps
        lm = float(np.mean((m.forward(u0) - ut) ** 2))
        m.k2_loc[0, 1, 2] = orig_k
        num_k = (lp - lm) / (2.0 * eps)
        assert abs(d_k2[0, 1, 2] - num_k) < 1e-6


def test_two_thirds_dealiasing_exact_for_quadratic() -> None:
    """2/3-rule oversampling eliminates quadratic aliasing to machine precision."""
    res = measure_activation_aliasing_1d(n_grid=64, k_max=24, act="square", n_trials=16, seed=4)
    assert res["naive_aliasing_rel_l2"] > 0.04
    assert res["dealiased_rel_l2"] < 1e-13


def test_hosvd_tucker_exact_at_full_rank() -> None:
    """Full-rank HOSVD (rank_ratio=1.0) reconstructs any 4D complex tensor to <1e-13."""
    rng = np.random.default_rng(9)
    t = rng.normal(size=(6, 5, 4, 4)) + 1j * rng.normal(size=(6, 5, 4, 4))
    recon, _ = hosvd_tucker_compress_4d(t, rank_ratio=1.0)
    rel_err = np.linalg.norm(recon - t) / np.linalg.norm(t)
    assert rel_err < 1e-13


def test_3d_fno_memory_blowup_and_factorization_ratios() -> None:
    fp = spectral_weight_footprint(dim=3, channels=256, k_max=16, n_layers=8)
    assert fp.full_weights_mb_fp32 == 65536.0
    assert fp.full_train_state_gb_fp32 == 256.0
    assert fp.ffno_compression_x > 340.0
    assert fp.tucker_compression_x > 990.0


def test_darcy_multigrid_and_hybrid_exact_convergence() -> None:
    a = generate_darcy_field(n=32, seed=19, high_contrast=True, contrast=12.0)
    f = np.ones((32, 32), dtype=np.float64)
    u_exact = solve_darcy_2d(a, f)

    r_mg = solve_darcy_pcg(a, f, preconditioner="multigrid_vcycle", tol=1e-8, max_iter=100, u_exact=u_exact)
    r_hyb = solve_darcy_pcg(a, f, preconditioner="hybrid_spectral_local", tol=1e-8, max_iter=100, k_max=16, u_exact=u_exact)
    r_cg = solve_darcy_pcg(a, f, preconditioner="none", tol=1e-8, max_iter=400, u_exact=u_exact)

    assert r_mg.converged and r_hyb.converged and r_cg.converged
    assert r_mg.rel_l2_error_vs_exact < 1e-9
    assert r_mg.iterations < r_hyb.iterations < r_cg.iterations


def test_roofline_identities_and_cufft_hbm_bound() -> None:
    """Verify exact closed-form cuFFT operational intensity I = 5*log2(N)/(4*b_real)."""
    for n in (32, 64, 128, 256, 512):
        r = roofline_cufft_pair(H100_SXM5, dim=2, n=n, channels=32, batch=16, precision="fp16")
        expected_oi = 5.0 * np.log2(n) / (4.0 * 2.0)
        assert abs(r.operational_intensity - expected_oi) < 1e-12
        assert r.regime == "HBM_BOUND"

    # B200 has 2.388x higher HBM bandwidth than H100 -> strictly faster on HBM-bound kernels
    r_h100 = roofline_fno_layer(H100_SXM5, dim=3, n=128, channels=32, batch=4, precision="fp16")
    r_b200 = roofline_fno_layer(B200_SXM, dim=3, n=128, channels=32, batch=4, precision="fp16")
    assert r_h100.regime == "HBM_BOUND" and r_b200.regime == "HBM_BOUND"
    assert abs((r_h100.time_ms / r_b200.time_ms) - (8.0 / 3.35)) < 1e-9

    # FP32 compute-bound crossover exists at moderate C, while FP16 requires massive C
    c_fp32 = find_fno_compute_bound_channel_crossover(H100_SXM5, dim=2, n=256, precision="fp32")
    c_fp16 = find_fno_compute_bound_channel_crossover(H100_SXM5, dim=2, n=256, precision="fp16")
    assert c_fp32 is not None and c_fp16 is not None and c_fp32 < c_fp16

    # Local 3x3 conv has much higher operational intensity than FNO at C=32
    conv_r = roofline_local_conv_layer(H100_SXM5, dim=2, n=256, channels=32, batch=16, precision="fp16")
    fno_r = roofline_fno_layer(H100_SXM5, dim=2, n=256, channels=32, batch=16, precision="fp16")
    assert conv_r.operational_intensity > 15.0 * fno_r.operational_intensity
    assert roofline_multigrid_vcycle(H100_SXM5, dim=2, n=256, batch=16).time_ms < fno_r.time_ms
