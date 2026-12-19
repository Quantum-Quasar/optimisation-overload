"""Unit and numerical-parity tests for deterministic-floating-point-replay."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from simulator import (
    batch_adaptive_tile_gemm,
    dynamic_atomicadd_splitk_gemm,
    fixed_splitk_binary_tree_gemm,
    fp32_ulp_distance,
    make_adversarial_workload,
    run_benchmark_suite,
    two_level_kulisch_block_gemm,
)


def test_fixed_splitk_tree_is_bitwise_batch_invariant() -> None:
    A, B = make_adversarial_workload(M=32, K=256, N=16, seed=7)
    out_b1 = fixed_splitk_binary_tree_gemm(A[:1], B, k_tile=32)
    out_b16 = fixed_splitk_binary_tree_gemm(A[:16], B, k_tile=32)
    out_b32 = fixed_splitk_binary_tree_gemm(A[:32], B, k_tile=32)
    assert np.array_equal(out_b1[0].view(np.uint32), out_b16[0].view(np.uint32))
    assert np.array_equal(out_b1[0].view(np.uint32), out_b32[0].view(np.uint32))


def test_kulisch_block_accumulator_is_bitwise_batch_invariant() -> None:
    A, B = make_adversarial_workload(M=32, K=256, N=16, seed=11)
    out_b1 = two_level_kulisch_block_gemm(A[:1], B, k_tile=32)
    out_b8 = two_level_kulisch_block_gemm(A[:8], B, k_tile=32)
    out_b32 = two_level_kulisch_block_gemm(A[:32], B, k_tile=32)
    assert int(np.max(fp32_ulp_distance(out_b1[0], out_b8[0]))) == 0
    assert int(np.max(fp32_ulp_distance(out_b1[0], out_b32[0]))) == 0


def test_kulisch_reduces_cancellation_error_vs_fp32_tree() -> None:
    A, B = make_adversarial_workload(M=16, K=256, N=8, seed=42)
    ref = A.astype(np.float64) @ B.astype(np.float64)
    out_tree = fixed_splitk_binary_tree_gemm(A, B, k_tile=32)
    out_kulisch = two_level_kulisch_block_gemm(A, B, k_tile=32)
    err_tree = float(np.max(np.abs(out_tree.astype(np.float64) - ref)))
    err_kulisch = float(np.max(np.abs(out_kulisch.astype(np.float64) - ref)))
    assert err_kulisch < err_tree


def test_dynamic_atomicadd_produces_run_drift() -> None:
    A, B = make_adversarial_workload(M=16, K=256, N=8, seed=42)
    r1 = dynamic_atomicadd_splitk_gemm(A, B, k_tile=32, rng=np.random.default_rng(1))
    r2 = dynamic_atomicadd_splitk_gemm(A, B, k_tile=32, rng=np.random.default_rng(2))
    assert int(np.max(fp32_ulp_distance(r1, r2))) > 0


def test_batch_adaptive_scheduler_breaks_batch_invariance() -> None:
    A, B = make_adversarial_workload(M=32, K=256, N=8, seed=42)
    out_b1 = batch_adaptive_tile_gemm(A[:1], B)
    out_b32 = batch_adaptive_tile_gemm(A[:32], B)
    assert int(np.max(fp32_ulp_distance(out_b1[0], out_b32[0]))) > 0


def test_full_suite_contract() -> None:
    res = run_benchmark_suite(seed=42)
    assert res["Fixed-SplitK-Binary-Tree-GEMM"].max_ulp_across_batches == 0
    assert res["Two-Level-Kulisch-Block-Accumulator"].max_ulp_across_batches == 0
    assert res["Full-Software-FP128-Serial-Reduction"].overhead_ratio > 10.0
