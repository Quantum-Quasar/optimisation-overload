"""Unit and numerical-parity tests for `awq-smoothquant-channel-scale-opt`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    baseline_aggressive_alpha10,
    baseline_rtn_nosmooth,
    baseline_uniform_alpha05,
    evaluate_scales,
    generate_outlier_workload,
    quantize_fp4_e2m1,
    quantize_int4_per_tensor_or_token,
    run_all_benchmarks,
    solve_awq_smoothquant_joint_coord,
    solve_logconvex_alpha_star,
)


def test_diagonal_scaling_exact_invariance() -> None:
    X, W = generate_outlier_workload(seed=7, n_tokens=32, n_in=128, n_out=64)
    s = solve_logconvex_alpha_star(X, W, fmt="INT4")
    res = evaluate_scales("check", X, W, s, "INT4")
    assert res.exact_scale_invariance_err < 1e-11


def test_int4_and_fp4_quantizers_bound_range() -> None:
    rng = np.random.default_rng(42)
    A = rng.standard_normal((16, 64)) * 10.0
    Aq_i4 = quantize_int4_per_tensor_or_token(A, axis=1)
    Aq_f4 = quantize_fp4_e2m1(A, axis=1)
    assert Aq_i4.shape == A.shape
    assert Aq_f4.shape == A.shape
    assert np.all(np.isfinite(Aq_i4))
    assert np.all(np.isfinite(Aq_f4))


def test_logconvex_eliminates_rtn_outlier_cliff() -> None:
    X, W = generate_outlier_workload(seed=11, outlier_scale=60.0)
    r_d1 = evaluate_scales("D1", X, W, baseline_rtn_nosmooth(X.shape[1]), "INT4")
    r_a1 = evaluate_scales("A1", X, W, solve_logconvex_alpha_star(X, W, "INT4"), "INT4")
    assert r_a1.sqnr_db >= r_d1.sqnr_db + 13.0
    assert r_a1.mse < r_d1.mse * 0.05


def test_joint_coord_improves_over_alpha05_and_alpha10() -> None:
    X, W = generate_outlier_workload(seed=23, outlier_scale=65.0)
    r_b1 = evaluate_scales("B1", X, W, baseline_uniform_alpha05(X, W), "FP4")
    r_d2 = evaluate_scales("D2", X, W, baseline_aggressive_alpha10(X), "FP4")
    r_a2 = evaluate_scales("A2", X, W, solve_awq_smoothquant_joint_coord(X, W, "FP4"), "FP4")
    assert r_a2.mse <= r_b1.mse + 1e-12
    assert r_a2.sqnr_db > r_d2.sqnr_db + 1.5


def test_joint_coord_monotone_vs_logconvex_init() -> None:
    X, W = generate_outlier_workload(seed=99, outlier_scale=50.0)
    for fmt in ("INT4", "FP4"):
        r_a1 = evaluate_scales("A1", X, W, solve_logconvex_alpha_star(X, W, fmt), fmt)
        r_a2 = evaluate_scales("A2", X, W, solve_awq_smoothquant_joint_coord(X, W, fmt), fmt)
        assert r_a2.mse <= r_a1.mse + 1e-12


def test_benchmark_suite_deterministic() -> None:
    rows1 = run_all_benchmarks()
    rows2 = run_all_benchmarks()
    assert len(rows1) == 4
    for r1, r2 in zip(rows1, rows2):
        assert r1["alg2"].mse == r2["alg2"].mse
        assert r1["alg1"].sqnr_db == r2["alg1"].sqnr_db
