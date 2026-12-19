"""Unit and numerical-parity tests for `auto-fusion-epilogue-codegen-ir`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    EpilogueShape,
    H100_MAX_REGS_PER_THREAD,
    eval_epilogue_strategy,
    run_all_benchmarks,
    verify_numerical_parity,
)


def test_exact_fp64_and_fp8_numerical_parity():
    max_err, fp8_mm = verify_numerical_parity(seed=123)
    assert max_err < 1e-13
    assert fp8_mm == 0


def test_zero_intermediate_hbm_bytes_for_both_novel_algorithms():
    for row in run_all_benchmarks():
        assert row["alg1"].intermediate_hbm_bytes == 0
        assert row["alg1"].spill_hbm_bytes == 0
        assert row["alg2"].intermediate_hbm_bytes == 0
        assert row["alg2"].spill_hbm_bytes == 0


def test_epilogue_speedup_over_unfused_and_pointwise_only():
    for row in run_all_benchmarks():
        sp_d1 = row["d1"].epilogue_time_us / row["alg1"].epilogue_time_us
        sp_d2 = row["d2"].epilogue_time_us / row["alg1"].epilogue_time_us
        assert sp_d1 >= 20.0
        assert sp_d2 >= 10.0


def test_d3_full_row_reg_fusion_spills_at_wide_n():
    wide = EpilogueShape("Wide-16K", m=1024, n=16384, k=4096)
    d3 = eval_epilogue_strategy(wide, "D3-Naive-FullRow-RegFuse-Spill")
    a2 = eval_epilogue_strategy(wide, "TileSplit-SMEM-Fuse")
    assert d3.regs_per_thread > H100_MAX_REGS_PER_THREAD
    assert d3.spill_hbm_bytes > 0
    assert a2.regs_per_thread <= 64
    assert a2.spill_hbm_bytes == 0
    assert a2.epilogue_time_us < d3.epilogue_time_us


def test_pointwise_only_retains_half_of_unfused_intermediate_traffic():
    sh = EpilogueShape("Test-4K", m=1024, n=4096, k=4096)
    d1 = eval_epilogue_strategy(sh, "D1-Unfused-Eager-HBM")
    d2 = eval_epilogue_strategy(sh, "D2-PointwiseOnly-Fusion-NoReduce")
    assert d1.intermediate_hbm_bytes == 2 * d2.intermediate_hbm_bytes
    assert d2.intermediate_hbm_bytes == 4 * sh.m * sh.n * 2


def test_base_hbm_bytes_monotone_ordering():
    for row in run_all_benchmarks():
        assert row["alg1"].total_hbm_bytes == row["alg1"].base_hbm_bytes
        assert row["alg1"].total_hbm_bytes < row["d2"].total_hbm_bytes < row["d1"].total_hbm_bytes
