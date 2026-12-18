"""Deterministic experiment suite for neural-pde-operator-lab.

Runs all five core experiments and returns structured, JSON-serializable metrics:
  1. Spectral Aliasing & Zero-Shot Super-Resolution (1D Burgers, N=64 -> 512)
  2. Sharp Shock Gibbs Ringing (1D Burgers shock, Vanilla FNO vs. FNO+LocalConv)
  3. 2D/3D Spectral Weight Factorization (Full FNO vs. F-FNO vs. Tucker-FNO)
  4. 2D High-Contrast Darcy Elliptic PDE (Standalone Spectral vs. CG vs.
     Spectral-Only PCG vs. Hybrid Spectral+Local PCG vs. Multigrid V-Cycle PCG)
  5. H100-SXM5 & B200-SXM Hardware Roofline & Exact Crossover Points
"""

from __future__ import annotations

import time
from dataclasses import asdict
import numpy as np

from pde_benchmarks import (
    generate_burgers_dataset,
    generate_darcy_field,
    generate_navier_stokes_dataset,
    solve_burgers_1d_batch,
    solve_darcy_2d,
    spectral_downsample_1d,
)
from operators import (
    FNO1D,
    benchmark_2d_factorization_retention,
    gibbs_overshoot_metric,
    measure_activation_aliasing_1d,
    relative_l2_error,
    spectral_weight_footprint,
)
from multigrid_hybrid import (
    evaluate_standalone_spectral_surrogate,
    solve_darcy_pcg,
)
from roofline import (
    B200_SXM,
    H100_SXM5,
    find_fno_compute_bound_channel_crossover,
    find_grid_crossover_fno_vs_conv,
    roofline_cufft_pair,
    roofline_fno_layer,
    roofline_local_conv_layer,
    roofline_multigrid_vcycle,
)


def run_exp1_aliasing_and_superres() -> dict:
    """Experiment 1: Activation spectral aliasing + zero-shot super-resolution."""
    # k_max=24 on N=64 exceeds N/3 = 21.33, triggering exact quadratic + GeLU/ReLU aliasing
    aliasing = {
        act: measure_activation_aliasing_1d(n_grid=64, k_max=24, act=act, n_trials=48, seed=11)
        for act in ("gelu", "relu", "square")
    }

    # Generate 1D smooth Burgers on N_ref=512 (48 train at N=64, 16 test across N=64..512)
    u0_fine, ut_fine = generate_burgers_dataset(
        n_samples=64, n_ref=512, nu=1.5e-2, t_final=0.20, dt=5e-4, seed=42, shock_amp=0.8
    )
    u0_tr_64 = spectral_downsample_1d(u0_fine[:48], 64)
    ut_tr_64 = spectral_downsample_1d(ut_fine[:48], 64)

    # Vanilla FNO (k_max=28 near Nyquist, no dealiasing) vs. 2/3-Rule Dealiased FNO
    fno_van = FNO1D(width=12, k_max=28, mode="vanilla", seed=101)
    fno_van.fit(u0_tr_64, ut_tr_64, epochs=110, lr=2.2e-2, weight_decay=5e-4)

    fno_de = FNO1D(width=12, k_max=20, mode="dealiased", seed=101)
    fno_de.fit(u0_tr_64, ut_tr_64, epochs=110, lr=2.2e-2, weight_decay=5e-4)

    resolutions = (64, 128, 256, 512)
    van_errs: dict[str, float] = {}
    de_errs: dict[str, float] = {}
    for n in resolutions:
        u0_te = spectral_downsample_1d(u0_fine[48:], n)
        ut_te = spectral_downsample_1d(ut_fine[48:], n)
        van_errs[str(n)] = relative_l2_error(fno_van.forward(u0_te), ut_te)
        de_errs[str(n)] = relative_l2_error(fno_de.forward(u0_te), ut_te)

    return {
        "activation_aliasing": aliasing,
        "superres_vanilla_rel_l2": van_errs,
        "superres_dealiased_rel_l2": de_errs,
        "vanilla_drift_64_to_512": van_errs["512"] - van_errs["64"],
        "dealiased_drift_64_to_512": de_errs["512"] - de_errs["64"],
        "dealiased_gain_at_512_pct": 100.0 * (van_errs["512"] - de_errs["512"]) / van_errs["512"],
    }


def run_exp2_burgers_shock_gibbs() -> dict:
    """Experiment 2: Sharp Burgers shock propagation & Gibbs ringing cure."""
    # Evolve to shock formation (t=0.15) then predict shock propagation step (dt=0.015)
    _, u_mid = generate_burgers_dataset(
        n_samples=64, n_ref=256, nu=1.5e-3, t_final=0.15, dt=4e-4, seed=77, shock_amp=1.0
    )
    u_end = solve_burgers_1d_batch(u_mid, nu=1.5e-3, t_final=0.015, dt=4e-4)

    n_grid = 128
    k_max = 10
    x_tr = spectral_downsample_1d(u_mid[:48], n_grid)
    y_tr = spectral_downsample_1d(u_end[:48], n_grid)
    x_te = spectral_downsample_1d(u_mid[48:], n_grid)
    y_te = spectral_downsample_1d(u_end[48:], n_grid)

    # Pure spectral projection floor (Wilbraham-Gibbs barrier at k_max=10)
    y_hat = np.fft.rfft(y_te, axis=-1)
    y_trunc = np.fft.irfft(
        np.where(np.arange(n_grid // 2 + 1)[None, :] <= k_max, y_hat, 0.0),
        n=n_grid,
        axis=-1,
    )
    spec_floor_l2 = relative_l2_error(y_trunc, y_te)
    spec_floor_linf = gibbs_overshoot_metric(y_trunc, y_te)

    fno_van = FNO1D(width=12, k_max=k_max, mode="vanilla", seed=202)
    fno_van.fit(x_tr, y_tr, epochs=180, lr=1.5e-2, weight_decay=2e-3)

    fno_hyb = FNO1D(width=12, k_max=k_max, mode="hybrid", seed=202)
    fno_hyb.fit(x_tr, y_tr, epochs=180, lr=1.5e-2, weight_decay=2e-3)

    pred_van = fno_van.forward(x_te)
    pred_hyb = fno_hyb.forward(x_te)

    van_l2 = relative_l2_error(pred_van, y_te)
    hyb_l2 = relative_l2_error(pred_hyb, y_te)
    van_gibbs = gibbs_overshoot_metric(pred_van, y_te)
    hyb_gibbs = gibbs_overshoot_metric(pred_hyb, y_te)

    return {
        "grid_n": n_grid,
        "k_max": k_max,
        "spectral_truncation_floor_rel_l2": spec_floor_l2,
        "spectral_truncation_floor_gibbs_linf": spec_floor_linf,
        "vanilla_fno_rel_l2": van_l2,
        "hybrid_fno_local_rel_l2": hyb_l2,
        "l2_error_reduction_x": van_l2 / max(hyb_l2, 1e-12),
        "vanilla_fno_gibbs_linf": van_gibbs,
        "hybrid_fno_local_gibbs_linf": hyb_gibbs,
        "gibbs_linf_reduction_x": van_gibbs / max(hyb_gibbs, 1e-12),
    }


def run_exp3_factorization_and_3d_blowup() -> dict:
    """Experiment 3: 2D/3D spectral weight memory blowup & 2D Navier-Stokes retention."""
    footprints = {
        "2d_c64_k16_l4": asdict(spectral_weight_footprint(dim=2, channels=64, k_max=16, n_layers=4)),
        "3d_c128_k16_l4": asdict(spectral_weight_footprint(dim=3, channels=128, k_max=16, n_layers=4)),
        "3d_c256_k16_l8": asdict(spectral_weight_footprint(dim=3, channels=256, k_max=16, n_layers=8)),
    }

    w0_all, wt_all = generate_navier_stokes_dataset(
        n_samples=22, n=64, nu=1e-3, t_final=0.35, dt=1e-2, seed=123
    )
    ns_bench = benchmark_2d_factorization_retention(
        w0_train=w0_all[:16],
        wt_train=wt_all[:16],
        w0_test=w0_all[16:],
        wt_test=wt_all[16:],
        k_max=10,
        channels=8,
        rank_ratios=(0.25, 0.50),
        reg=1e-2,
        seed=7,
    )
    return {
        "weight_footprints": footprints,
        "navier_stokes_2d_retention": ns_bench,
    }


def run_exp4_darcy_multigrid_hybrid() -> dict:
    """Experiment 4: 2D High-Contrast Darcy across N in {32, 64, 128, 256}."""
    resolutions = (32, 64, 128, 256)
    records: dict[str, dict] = {}
    for n in resolutions:
        a = generate_darcy_field(n=n, seed=19, high_contrast=True, contrast=12.0)
        f = np.ones((n, n), dtype=np.float64)
        u_exact = solve_darcy_2d(a, f)

        standalone = evaluate_standalone_spectral_surrogate(a, f, u_exact, k_max=16)
        max_cg = 1200 if n <= 128 else 200
        max_sp = 500 if n <= 128 else 150
        cg_none = solve_darcy_pcg(a, f, preconditioner="none", tol=1e-8, max_iter=max_cg, u_exact=u_exact)
        cg_spec = solve_darcy_pcg(
            a, f, preconditioner="spectral_only", tol=1e-8, max_iter=max_sp, k_max=16, u_exact=u_exact
        )
        cg_hyb = solve_darcy_pcg(
            a, f, preconditioner="hybrid_spectral_local", tol=1e-8, max_iter=400, k_max=16, u_exact=u_exact
        )
        cg_mg = solve_darcy_pcg(
            a, f, preconditioner="multigrid_vcycle", tol=1e-8, max_iter=200, u_exact=u_exact
        )

        records[str(n)] = {
            "standalone_spectral": standalone,
            "cg_unpreconditioned": asdict(cg_none),
            "pcg_spectral_only": asdict(cg_spec),
            "pcg_hybrid_spectral_local": asdict(cg_hyb),
            "pcg_multigrid_vcycle": asdict(cg_mg),
        }
    return {"darcy_2d_scaling": records}


def run_exp5_hardware_roofline() -> dict:
    """Experiment 5: H100-SXM5 & B200-SXM roofline for cuFFT, FNO, F-FNO, Conv3x3, MG."""
    gpus = (H100_SXM5, B200_SXM)
    grid_sweep_2d = []
    for n in (32, 64, 128, 256, 512):
        for gpu in gpus:
            fft_r = roofline_cufft_pair(gpu, dim=2, n=n, channels=32, batch=16, precision="fp16")
            fno_r = roofline_fno_layer(gpu, dim=2, n=n, channels=32, batch=16, k_max=16, precision="fp16")
            conv_r = roofline_local_conv_layer(gpu, dim=2, n=n, channels=32, batch=16, precision="fp16")
            mg_r = roofline_multigrid_vcycle(gpu, dim=2, n=n, batch=16, precision="fp32")
            grid_sweep_2d.append({
                "gpu": gpu.name,
                "n": n,
                "cufft_oi": fft_r.operational_intensity,
                "cufft_time_ms": fft_r.time_ms,
                "fno_c32_oi": fno_r.operational_intensity,
                "fno_c32_util_pct": fno_r.compute_utilization_pct,
                "fno_c32_fft_byte_share_pct": fno_r.fft_byte_share_pct,
                "fno_c32_time_ms": fno_r.time_ms,
                "conv3x3_c32_oi": conv_r.operational_intensity,
                "conv3x3_c32_time_ms": conv_r.time_ms,
                "mg_vcycle_time_ms": mg_r.time_ms,
            })

    fno_3d_h100_c32_n128 = asdict(
        roofline_fno_layer(H100_SXM5, dim=3, n=128, channels=32, batch=4, k_max=16, precision="fp16")
    )
    fno_3d_b200_c32_n128 = asdict(
        roofline_fno_layer(B200_SXM, dim=3, n=128, channels=32, batch=4, k_max=16, precision="fp16")
    )
    ffno_3d_h100_c128_n64 = asdict(
        roofline_fno_layer(
            H100_SXM5, dim=3, n=64, channels=128, batch=4, k_max=16, precision="fp16", factorized=True
        )
    )
    fno_3d_h100_c128_n64 = asdict(
        roofline_fno_layer(
            H100_SXM5, dim=3, n=64, channels=128, batch=4, k_max=16, precision="fp16", factorized=False
        )
    )

    crossovers = {
        "h100_fp16_ridge_point": H100_SXM5.ridge_point("fp16"),
        "b200_fp16_ridge_point": B200_SXM.ridge_point("fp16"),
        "h100_fp32_ridge_point": H100_SXM5.ridge_point("fp32"),
        "b200_fp32_ridge_point": B200_SXM.ridge_point("fp32"),
        "h100_2d_n64_fp16_c_star_compute_bound": find_fno_compute_bound_channel_crossover(
            H100_SXM5, dim=2, n=64, batch=16, k_max=16, precision="fp16"
        ),
        "h100_2d_n256_fp16_c_star_compute_bound": find_fno_compute_bound_channel_crossover(
            H100_SXM5, dim=2, n=256, batch=16, k_max=16, precision="fp16"
        ),
        "h100_2d_n256_fp32_c_star_compute_bound": find_fno_compute_bound_channel_crossover(
            H100_SXM5, dim=2, n=256, batch=16, k_max=16, precision="fp32"
        ),
        "b200_2d_n64_fp16_c_star_compute_bound": find_fno_compute_bound_channel_crossover(
            B200_SXM, dim=2, n=64, batch=16, k_max=16, precision="fp16"
        ),
        "b200_2d_n256_fp32_c_star_compute_bound": find_fno_compute_bound_channel_crossover(
            B200_SXM, dim=2, n=256, batch=16, k_max=16, precision="fp32"
        ),
        "h100_2d_c32_fp16_n_star_fno_slower_than_conv3x3": find_grid_crossover_fno_vs_conv(
            H100_SXM5, dim=2, channels=32, batch=16, k_max=16, precision="fp16"
        ),
        "h100_2d_c64_fp16_n_star_fno_slower_than_conv3x3": find_grid_crossover_fno_vs_conv(
            H100_SXM5, dim=2, channels=64, batch=16, k_max=16, precision="fp16"
        ),
        "b200_2d_c64_fp16_n_star_fno_slower_than_conv3x3": find_grid_crossover_fno_vs_conv(
            B200_SXM, dim=2, channels=64, batch=16, k_max=16, precision="fp16"
        ),
    }

    return {
        "grid_sweep_2d": grid_sweep_2d,
        "fno_3d_h100_c32_n128": fno_3d_h100_c32_n128,
        "fno_3d_b200_c32_n128": fno_3d_b200_c32_n128,
        "fno_3d_h100_c128_n64": fno_3d_h100_c128_n64,
        "ffno_3d_h100_c128_n64": ffno_3d_h100_c128_n64,
        "crossovers": crossovers,
    }


def run_all_experiments() -> dict:
    t0 = time.perf_counter()
    res = {
        "exp1_aliasing_superres": run_exp1_aliasing_and_superres(),
        "exp2_burgers_shock_gibbs": run_exp2_burgers_shock_gibbs(),
        "exp3_factorization_3d": run_exp3_factorization_and_3d_blowup(),
        "exp4_darcy_multigrid": run_exp4_darcy_multigrid_hybrid(),
        "exp5_roofline": run_exp5_hardware_roofline(),
    }
    res["elapsed_seconds"] = time.perf_counter() - t0
    return res


if __name__ == "__main__":
    import json
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    out = run_all_experiments()
    print(json.dumps(out, indent=2))
