"""Deterministic pytest verification suite for diffusion-caching-step-distill."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dit_flow_env import MultiModalDiTFlow, compute_fid_proxy
from caching import (
    calibrate_teacache_poly,
    run_taylorseer,
    theoretical_fd_noise_amplification,
)
from benchmark import run_all_benchmarks


@pytest.fixture(scope="module")
def report() -> dict:
    return run_all_benchmarks(n_test=512, n_train=1024)


def _get(rows: list[dict], name: str) -> dict:
    for r in rows:
        if r["method"] == name:
            return r
    raise KeyError(name)


def test_analytic_fm_boundary_exactness() -> None:
    """Analytic GMM Flow-Matching velocity is finite and exact at t=0 and t=1."""
    flow = MultiModalDiTFlow()
    x0 = flow.sample_prior(64, seed=11)
    v0 = flow.analytic_fm_velocity(x0, 0.0)
    v1 = flow.analytic_fm_velocity(x0, 1.0)
    assert np.all(np.isfinite(v0)) and np.all(np.isfinite(v1))
    # At t=1, E[x1 - x0 | x1] = x1 identically for any x1 (since x0 ~ N(0, I) independent of x1)
    np.testing.assert_allclose(v1, x0, atol=1e-10)
    # FID proxy of identical distributions is 0
    assert compute_fid_proxy(x0, x0) < 1e-8


def test_u_shaped_curvature_profile(report: dict) -> None:
    """Curvature ||dv/dt||_2 is strongly U-shaped: early > interior and late HF >> interior HF."""
    cs = report["curvature_summary"]
    assert cs["early_total_curv"] > 1.5 * cs["mid_total_curv"]
    assert cs["late_total_curv"] > 5.0 * cs["mid_total_curv"]
    assert cs["late_hf_curv"] > 10.0 * cs["mid_hf_curv"]


def test_second_order_solvers_dominate_euler(report: dict) -> None:
    """DPM-Solver++ 2M-50 and Heun-25 beat Euler-50 by >20x L2 at matched 50 NFE."""
    euler50 = _get(report["solvers"], "Euler-50")
    heun25 = _get(report["solvers"], "Heun-25")
    dpm50 = _get(report["solvers"], "DPM-Solver++2M-50")
    assert euler50["nfe"] == heun25["nfe"] == dpm50["nfe"] == 50
    assert euler50["l2_rmse"] / dpm50["l2_rmse"] > 20.0
    assert euler50["l2_rmse"] / heun25["l2_rmse"] > 20.0
    assert dpm50["fid_proxy"] < 0.0005


def test_taylorseer_m2_dominates_uniform_and_teacache(report: dict) -> None:
    """At matched 13 NFE (~3.8x), TaylorSeer(m=2, N=4) cuts L2 and FID by >2x vs Uniform and TeaCache."""
    ts = _get(report["caching"], "TaylorSeer(m=2,N=4,dpm2m)")
    us = _get(report["caching"], "UniformStride(S=4,dpm2m)")
    tc = _get(report["caching"], "TeaCache(delta=0.28,dpm2m)")
    assert ts["nfe"] == us["nfe"] == tc["nfe"] == 13
    assert us["l2_rmse"] / ts["l2_rmse"] > 2.2
    assert us["fid_proxy"] / ts["fid_proxy"] > 2.2
    assert tc["l2_rmse"] / ts["l2_rmse"] > 2.2
    assert tc["fid_proxy"] / ts["fid_proxy"] > 2.8


def test_curvature_protected_taylorseer_pareto(report: dict) -> None:
    """Curvature-Protected Stride-Aligned TaylorSeer achieves >3.5x lower FID than TeaCache/Uniform."""
    cp = _get(report["caching"], "CurvProtTaylorSeer(m=2,N=6,w=7,t=7,dpm2m)")
    tc = _get(report["caching"], "TeaCache(delta=0.18,dpm2m)")
    us = _get(report["caching"], "UniformStride(S=3,dpm2m)")
    assert cp["fid_proxy"] < 0.004
    assert tc["fid_proxy"] / cp["fid_proxy"] > 4.0
    assert us["fid_proxy"] / cp["fid_proxy"] > 3.5


def test_dead_end_aggressive_uniform_stride(report: dict) -> None:
    """[NOT PROMISING] Aggressive Uniform Stride (S=5) destroys FID and HF detail."""
    us5 = _get(report["caching"], "UniformStride(S=5,dpm2m)")
    dpm50 = _get(report["solvers"], "DPM-Solver++2M-50")
    assert us5["fid_proxy"] > 0.12
    assert us5["fid_proxy"] / max(dpm50["fid_proxy"], 1e-6) > 500.0
    assert us5["hf_rmse"] > 0.60


def test_dead_end_high_order_taylorseer_instability(report: dict) -> None:
    """[NOT PROMISING] High-order TaylorSeer (m>=3) degrades at N>=4 and blows up under unaligned BF16 jitter."""
    ts_m2 = _get(report["caching"], "TaylorSeer(m=2,N=4,dpm2m)")
    ts_m3 = _get(report["caching"], "TaylorSeer(m=3,N=4,dpm2m)")
    ts_m4 = _get(report["caching"], "TaylorSeer(m=4,N=4,dpm2m)")
    assert ts_m3["l2_rmse"] > ts_m2["l2_rmse"] * 1.15
    assert ts_m4["l2_rmse"] >= ts_m3["l2_rmse"]

    bf16_m1 = _get(report["bf16_stress"], "UnalignedTaylor-BF16(m=1,N=5)")
    bf16_m4 = _get(report["bf16_stress"], "UnalignedTaylor-BF16(m=4,N=5)")
    assert bf16_m4["l2_rmse"] > bf16_m1["l2_rmse"] * 1.70
    assert theoretical_fd_noise_amplification(3, 4.0) == pytest.approx(126.33333333333333)
    assert theoretical_fd_noise_amplification(4, 4.0) == pytest.approx(297.0)


def test_distillation_and_hybrid_reflow_taylorseer(report: dict) -> None:
    """Consistency Distillation beats caching at >=6x; 2-Reflow straightens >3.5x and composes with TaylorSeer."""
    c4 = _get(report["distillation"], "ConsistencyDistill(S=4)")
    c8 = _get(report["distillation"], "ConsistencyDistill(S=8)")
    tc_13 = _get(report["caching"], "TeaCache(delta=0.28,dpm2m)")
    r12 = _get(report["distillation"], "Reflow2(S=12)")
    hr_m2 = _get(report["hybrid"], "HybridReflow2(S=12)+TaylorSeer(m=2,N=2)")

    assert c4["nfe"] == 4 and c4["fid_proxy"] < tc_13["fid_proxy"]
    assert c8["nfe"] == 8 and c8["fid_proxy"] < 0.008
    assert report["reflow_curv_reduction_x"] > 3.5
    assert hr_m2["nfe"] == 8 and hr_m2["skipped"] == 4
    assert hr_m2["fid_proxy"] <= r12["fid_proxy"] * 1.02


def test_dead_end_teacache_on_4step_distilled(report: dict) -> None:
    """[NOT PROMISING] TeaCache on 4-step distilled model either skips 0 (slowdown) or wrecks FID."""
    c4 = _get(report["distillation"], "ConsistencyDistill(S=4)")
    c2 = _get(report["distillation"], "ConsistencyDistill(S=2)")
    c1 = _get(report["distillation"], "ConsistencyDistill(S=1)")

    tc05 = _get(report["hybrid"], "Distill(S=4)+TeaCache(d=0.05)")
    tc18 = _get(report["hybrid"], "Distill(S=4)+TeaCache(d=0.18)")
    tc45 = _get(report["hybrid"], "Distill(S=4)+TeaCache(d=0.45)")
    tc90 = _get(report["hybrid"], "Distill(S=4)+TeaCache(d=0.90)")

    # Tight delta: zero skips -> pure overhead slowdown
    assert tc05["skipped"] == 0 and tc05["nfe"] == 4
    assert tc05["speedup"] < c4["speedup"]

    # Loose deltas: forced skips are strictly Pareto-dominated by native fewer-step distillation
    assert tc18["nfe"] == 3 and tc18["fid_proxy"] > c2["fid_proxy"]
    assert tc45["nfe"] == 2 and tc45["fid_proxy"] > 12.0 * c2["fid_proxy"]
    assert tc90["nfe"] == 1 and tc90["fid_proxy"] > 30.0 * c1["fid_proxy"]
