"""Thorough pytest suite for `diffusion-dit-tea-cache-reuse` (Wave 29)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    TOTAL_STEPS,
    build_dit_model,
    denoise_trajectory,
    fit_poly_delta_estimator,
    run_cfg_sweep,
    run_threshold_sweep,
)


def test_poly_delta_estimator_high_correlation() -> None:
    """Degree-3 polynomial timestep-embedding delta estimator correlates tightly with DiT drift."""
    model = build_dit_model(seed=42)
    _, r2 = fit_poly_delta_estimator(model, total_steps=TOTAL_STEPS, seed=42)
    assert r2 > 0.85


def test_endpoint_pinning_always_executes_first_and_last_steps() -> None:
    """TeaCache-DiTBound always computes t=0 and final boundary steps (k=48, 49)."""
    model = build_dit_model(seed=42)
    coeffs, _ = fit_poly_delta_estimator(model, total_steps=TOTAL_STEPS, seed=42)
    rng = np.random.default_rng(11)
    x0 = rng.standard_normal(model.latent_dim)
    cond = rng.standard_normal(model.latent_dim) * 0.8

    _, n_exec, idxs = denoise_trajectory(
        model, x0, cond, "teacache_ditbound", cfg_scale=7.5, poly_coeffs=coeffs
    )
    assert 0 in idxs
    assert (TOTAL_STEPS - 2) in idxs and (TOTAL_STEPS - 1) in idxs
    assert 2 <= n_exec < TOTAL_STEPS


def test_teacache_concentrates_compute_on_high_curvature_boundaries() -> None:
    """Under U-shaped ODE curvature, TeaCache allocates more compute to boundaries than Fixed-Every-2."""
    res, _ = run_cfg_sweep(cfg_scales=(7.5, 12.0), num_samples=16, seed=42)
    for cfg in (7.5, 12.0):
        tea = res[cfg]["teacache_ditbound"]
        fix = res[cfg]["fixed_every2"]
        assert tea.early_exec_ratio > fix.early_exec_ratio
        assert tea.late_exec_ratio > fix.late_exec_ratio


def test_simultaneous_speed_and_quality_dominance_over_fixed_every2() -> None:
    """At tau=0.145 (CFG=7.5), TeaCache-DiTBound beats Fixed-Every-2 on BOTH speedup and FID/PSNR/L2."""
    res, _ = run_cfg_sweep(cfg_scales=(7.5,), num_samples=32, seed=42)
    fix = res[7.5]["fixed_every2"]
    sw = run_threshold_sweep(taus=(0.145,), cfg_scale=7.5, num_samples=32, seed=42)
    tea = sw[0.145]
    assert tea.e2e_speedup > fix.e2e_speedup
    assert tea.rel_l2_error < fix.rel_l2_error
    assert tea.psnr_db > fix.psnr_db
    assert tea.fid_proxy < fix.fid_proxy


def test_cfg_scaling_tightens_budget_and_prevents_high_cfg_fid_blowup() -> None:
    """Higher CFG scale triggers tighter error budgeting in TeaCache while Naive Aggressive blows up."""
    res, _ = run_cfg_sweep(cfg_scales=(3.0, 7.5, 12.0), num_samples=24, seed=42)
    assert res[12.0]["teacache_ditbound"].mean_exec_steps > res[3.0]["teacache_ditbound"].mean_exec_steps
    assert res[12.0]["teacache_ditbound"].fid_proxy < res[12.0]["fixed_every2"].fid_proxy * 0.35
    assert res[12.0]["naive_aggressive"].fid_proxy > 0.70


def test_threshold_sweep_monotonic_speedup_quality_tradeoff() -> None:
    """Increasing cumulative error threshold tau monotonically increases speedup and L2 error."""
    sw = run_threshold_sweep(taus=(0.06, 0.125, 0.25, 0.45), cfg_scale=7.5, num_samples=16, seed=42)
    taus = (0.06, 0.125, 0.25, 0.45)
    spds = [sw[t].e2e_speedup for t in taus]
    l2s = [sw[t].rel_l2_error for t in taus]
    assert all(spds[i] < spds[i + 1] for i in range(len(spds) - 1))
    assert all(l2s[i] < l2s[i + 1] for i in range(len(l2s) - 1))


def test_full_50step_reference_has_zero_error() -> None:
    """Full 50-step baseline has exact 0.0 L2 error, 0.0 FID proxy, and 1.00x speedup."""
    res, _ = run_cfg_sweep(cfg_scales=(7.5,), num_samples=8, seed=42)
    full = res[7.5]["full_50step"]
    assert full.rel_l2_error == 0.0
    assert full.fid_proxy == 0.0
    assert full.e2e_speedup == 1.0
    assert full.mean_exec_steps == TOTAL_STEPS
