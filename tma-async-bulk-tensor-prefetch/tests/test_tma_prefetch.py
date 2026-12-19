"""Unit and parity tests for `tma-async-bulk-tensor-prefetch`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    TMAWorkload,
    eval_alg1_little_law_optimal_depth,
    eval_alg2_asymmetric_ab_split_ring,
    eval_d1_sync_single_stage,
    eval_d2_static_double_buffer,
    eval_d3_overprovisioned_deep_ring,
    run_all_benchmarks,
    verify_circular_ring_gemm_parity,
)


def test_exact_fp64_circular_ring_parity() -> None:
    p = verify_circular_ring_gemm_parity(seed=123)
    assert p["alg1_max_err"] < 1e-13
    assert p["alg2_max_err"] < 1e-13


def test_little_law_hides_hbm_latency() -> None:
    for r in run_all_benchmarks():
        a1 = r["alg1"]
        d1 = r["d1"]
        assert a1.exposed_stall_cycles < d1.exposed_stall_cycles * 0.05
        assert a1.tensor_core_util >= 0.85


def test_double_buffer_insufficient_for_fp8_fp4() -> None:
    for r in run_all_benchmarks():
        a1 = r["alg1"]
        d2 = r["d2"]
        assert d2.total_cycles / a1.total_cycles >= 1.8


def test_overprovisioned_ring_overflows_smem() -> None:
    for r in run_all_benchmarks():
        a1 = r["alg1"]
        d3 = r["d3"]
        assert not a1.smem_overflow
        assert d3.smem_overflow
        assert d3.total_cycles / a1.total_cycles >= 2.0


def test_asymmetric_ring_respects_smem_cap() -> None:
    w = TMAWorkload(
        name="Asym-Test",
        tile_m=64, tile_n=256, tile_k=64, elem_bytes=2.0, k_total=4096,
        hbm_latency_cycles=400, tma_issue_cycles=12, mma_cycles_per_stage=100,
    )
    a1 = eval_alg1_little_law_optimal_depth(w)
    a2 = eval_alg2_asymmetric_ab_split_ring(w)
    assert not a2.smem_overflow
    assert a2.smem_used_bytes <= w.usable_smem_bytes
    assert a2.total_cycles <= a1.total_cycles + 1e-9


def test_d1_single_stage_exposes_full_latency() -> None:
    w = TMAWorkload(
        name="SingleStage-Test",
        tile_m=128, tile_n=128, tile_k=64, elem_bytes=1.0, k_total=1024,
        hbm_latency_cycles=400, tma_issue_cycles=12, mma_cycles_per_stage=96,
    )
    d1 = eval_d1_sync_single_stage(w)
    a1 = eval_alg1_little_law_optimal_depth(w)
    assert d1.total_cycles / a1.total_cycles >= 3.5
