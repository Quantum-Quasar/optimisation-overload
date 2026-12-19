"""Unit and parity tests for `tts-flow-matching-ode-step-opt`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    FlowMatchingTtsProblem,
    make_curvature_grid,
    make_sway_grid,
    make_uniform_grid,
    run_all_benchmarks,
    run_tts_workload,
    solve_fsal_heun,
    solve_midpoint_rk2,
    verify_affine_flow_exactness,
)


def test_affine_flow_1step_exact_fp64():
    aff = verify_affine_flow_exactness(seed=42)
    assert aff["midpoint_affine_max_err"] < 1e-13
    assert aff["fsal_heun_affine_max_err"] < 1e-13


def test_fsal_heun_nfe_equals_k_plus_1():
    prob = FlowMatchingTtsProblem(n_frames=16, n_mel=80, seed=7)
    _, nfe = solve_fsal_heun(prob, make_curvature_grid(15))
    assert nfe == 16
    _, nfe_mid = solve_midpoint_rk2(prob, make_sway_grid(8))
    assert nfe_mid == 16


def test_sway_and_curvature_grids_strictly_monotone():
    g_sway = make_sway_grid(8, sway_coef=-0.35)
    g_curv = make_curvature_grid(15, power=1.65)
    assert g_sway[0] == 0.0 and g_sway[-1] == 1.0
    assert g_curv[0] == 0.0 and g_curv[-1] == 1.0
    assert all(g_sway[i] < g_sway[i + 1] for i in range(len(g_sway) - 1))
    assert all(g_curv[i] < g_curv[i + 1] for i in range(len(g_curv) - 1))


def test_pareto_dominance_over_equal_nfe_euler():
    r = run_tts_workload("Expressive-Prosody", curvature_scale=1.2, stiffness=2.0, seed=42)
    assert r["alg1"].nfe == r["d3"].nfe == 16
    assert r["alg2"].nfe == r["d3"].nfe == 16
    assert r["alg1"].mcd_db < r["d3"].mcd_db / 3.0
    assert r["alg2"].mcd_db < r["d1"].mcd_db  # Beats 64-NFE Euler at 4x lower NFE


def test_dead_end_d2_low_nfe_euler_fails_mcd():
    r = run_tts_workload("RapidFormant-Singing", curvature_scale=1.6, stiffness=2.5, seed=42)
    assert r["d2"].nfe == 4
    assert r["d2"].mcd_db > 5.0


def test_all_benchmarks_pass_contracts():
    rows = run_all_benchmarks(seed=42)
    assert len(rows) == 3
    for r in rows:
        assert r["alg1"].mcd_db < 1.5
        assert r["alg2"].mcd_db < 1.0
        assert r["alg1"].nfe_speedup_vs_64 == 4.0
        assert r["alg2"].nfe_speedup_vs_64 == 4.0
