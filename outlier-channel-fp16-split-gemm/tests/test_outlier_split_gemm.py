"""Unit and numerical-parity tests for `outlier-channel-fp16-split-gemm`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    generate_split_workload,
    run_all_benchmarks,
    run_split_gemm,
    select_dynamic_knee_outliers,
    select_fixed_1pct_outliers,
)


def test_exact_column_split_identity() -> None:
    X, W = generate_split_workload(seed=7, true_outlier_pct=0.015, outlier_scale=60.0)
    idx = select_dynamic_knee_outliers(X)
    res = run_split_gemm("check", X, W, idx, "FP4", True, True)
    assert res.exact_split_err < 1e-11


def test_dynamic_knee_detects_2pct_outliers_missed_by_fixed_1pct() -> None:
    X, W = generate_split_workload(seed=19, true_outlier_pct=0.02, outlier_scale=70.0)
    idx_1pct = select_fixed_1pct_outliers(X)
    idx_dyn = select_dynamic_knee_outliers(X)
    r1 = run_split_gemm("A1", X, W, idx_1pct, "INT4", True, True)
    r2 = run_split_gemm("A2", X, W, idx_dyn, "FP4", True, True)
    assert len(idx_dyn) > len(idx_1pct)
    assert r2.sqnr_db > r1.sqnr_db + 5.0


def test_split_eliminates_uniform_int4_cliff() -> None:
    X, W = generate_split_workload(seed=29, true_outlier_pct=0.01, outlier_scale=60.0)
    idx = select_fixed_1pct_outliers(X)
    r_split = run_split_gemm("A1", X, W, idx, "INT4", True, True)
    r_unif = run_split_gemm("D1", X, W, np.array([], dtype=np.int64), "INT4", True, True)
    assert r_split.sqnr_db >= r_unif.sqnr_db + 14.0
    assert r_unif.mse > r_split.mse * 20.0


def test_fused_epilogue_beats_unfused_and_unaligned() -> None:
    X, W = generate_split_workload(seed=37, true_outlier_pct=0.015, outlier_scale=60.0)
    idx = select_dynamic_knee_outliers(X)
    r_fused = run_split_gemm("A2", X, W, idx, "FP4", True, True, m_hw=256)
    r_unfused = run_split_gemm("D2", X, W, idx, "INT4", False, True, m_hw=256)
    r_scatter = run_split_gemm("D3", X, W, idx, "INT4", True, False, m_hw=256)
    assert r_fused.hbm_bytes_total < r_unfused.hbm_bytes_total
    assert r_fused.hbm_bytes_total < r_scatter.hbm_bytes_total
    assert r_fused.speedup_vs_fp16 > r_unfused.speedup_vs_fp16 * 1.35
    assert r_fused.speedup_vs_fp16 > r_scatter.speedup_vs_fp16 * 1.25


def test_effective_bpw_formula() -> None:
    X, W = generate_split_workload(seed=51, k_in=500, true_outlier_pct=0.01)
    idx = select_fixed_1pct_outliers(X)
    r = run_split_gemm("A1", X, W, idx, "INT4", True, True)
    assert abs(r.eff_bpw - 4.12) < 1e-9


def test_benchmarks_deterministic() -> None:
    r1 = run_all_benchmarks()
    r2 = run_all_benchmarks()
    assert len(r1) == 3
    for a, b in zip(r1, r2):
        assert a["alg2"].sqnr_db == b["alg2"].sqnr_db
        assert a["alg2"].hbm_bytes_total == b["alg2"].hbm_bytes_total
