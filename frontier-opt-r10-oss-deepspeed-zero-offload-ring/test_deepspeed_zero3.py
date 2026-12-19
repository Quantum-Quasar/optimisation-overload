"""Pytest suite for DeepSpeed ZeRO-3 Partitioned Parameter Gather-Compute-Release & Reduce-Scatter."""

from __future__ import annotations

import pathlib
import sys
import numpy as np
import pytest

LAB_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    all_gather_shards,
    analytical_stage_table,
    build_default_workload,
    fp16_no_master_underflow_ablation,
    reduce_scatter_grads,
    ring_all_reduce,
    ring_comm_elements,
    run_ddp_training,
    run_zero3_training,
    shard_tensor,
)
from verify import check_lean_proofs  # noqa: E402


def test_lean_proofs_compile_and_hygiene() -> None:
    """Pure Lean 4 Init-only proofs compile cleanly with >= 12 theorems and zero sorry/axiom."""
    assert check_lean_proofs() >= 12


@pytest.mark.parametrize("n,world_size", [(17, 4), (103, 8), (64, 8), (1, 4), (257 * 131, 8)])
def test_sharding_and_allgather_with_non_divisible_padding(n: int, world_size: int) -> None:
    """Sharding with zero-padding and AllGather trimming recovers the exact original vector."""
    rng = np.random.default_rng(n + world_size)
    vec = rng.standard_normal(n).astype(np.float64)
    shards, orig_n = shard_tensor(vec, world_size)
    assert len(shards) == world_size
    assert all(s.shape == shards[0].shape for s in shards)
    reconstructed = all_gather_shards(shards, orig_n)
    assert np.array_equal(reconstructed, vec)


@pytest.mark.parametrize("world_size", [4, 8])
def test_reduce_scatter_then_allgather_equals_allreduce(world_size: int) -> None:
    """ReduceScatter followed by AllGather matches global Ring AllReduce to < 1e-14."""
    rng = np.random.default_rng(77 + world_size)
    n = 1003  # intentionally non-divisible by 4 and 8
    per_rank_grads = [rng.standard_normal(n).astype(np.float64) for _ in range(world_size)]

    ar = ring_all_reduce(per_rank_grads, average=True)
    rs_shards = reduce_scatter_grads(per_rank_grads, world_size, average=True)
    rs_gathered = all_gather_shards(rs_shards, n)

    assert np.max(np.abs(ar - rs_gathered)) < 1e-14


@pytest.mark.parametrize("world_size", [4, 8])
def test_multistep_adamw_exact_equivalence_ddp_vs_zero3(world_size: int) -> None:
    """5 full AdamW steps of ZeRO-3 match Replicated DDP to < 1e-12 on weights and losses."""
    specs, init_p, batches = build_default_workload(world_size=world_size, num_steps=5, seed=42)
    ddp = run_ddp_training(specs, init_p, batches, world_size=world_size)
    z3 = run_zero3_training(specs, init_p, batches, world_size=world_size)

    for l_ddp, l_z3 in zip(ddp.losses, z3.losses):
        assert abs(l_ddp - l_z3) < 1e-12
    for p_ddp, p_z3 in zip(ddp.final_params, z3.final_params):
        assert np.max(np.abs(p_ddp - p_z3)) < 1e-12


def test_stage_0_1_2_3_memory_formulas_and_monotonicity() -> None:
    """Verify exact 16*Psi, (4+12/N_d)*Psi, (2+14/N_d)*Psi, (16/N_d)*Psi formulas."""
    psi = 10_000_000
    for nd in (2, 4, 8, 64):
        tbl = analytical_stage_table(psi, nd)
        m0, _ = tbl["Stage 0 (DDP)"]
        m1, _ = tbl["Stage 1 (ZeRO-1)"]
        m2, _ = tbl["Stage 2 (ZeRO-2)"]
        m3, _ = tbl["Stage 3 (ZeRO-3)"]

        assert m0 == pytest.approx(16.0 * psi)
        assert m1 == pytest.approx((4.0 + 12.0 / nd) * psi)
        assert m2 == pytest.approx((2.0 + 14.0 / nd) * psi)
        assert m3 == pytest.approx((16.0 / nd) * psi)
        assert m3 < m2 < m1 < m0


def test_ring_comm_volume_exact_1_5x_ratio_independent_of_Nd() -> None:
    """ZeRO-3 comm (2 AllGather + 1 ReduceScatter) is strictly 1.5x DDP AllReduce for any N_d >= 2."""
    psi = 500_000
    for nd in (2, 4, 8, 16, 64, 256):
        c_ddp = ring_comm_elements(psi, nd, "all_reduce")
        c_z3 = (
            2.0 * ring_comm_elements(psi, nd, "all_gather")
            + ring_comm_elements(psi, nd, "reduce_scatter")
        )
        assert c_z3 / c_ddp == pytest.approx(1.5, rel=1e-12)


def test_zero3_peak_memory_and_prefetch_overlap_speedup() -> None:
    """ZeRO-3 achieves >5x peak memory reduction at N_d=8 and async prefetch beats blocking."""
    specs, init_p, batches = build_default_workload(world_size=8, num_steps=3, seed=9)
    ddp = run_ddp_training(specs, init_p, batches, world_size=8)
    z3 = run_zero3_training(specs, init_p, batches, world_size=8)

    assert ddp.persistent_mem_bytes_per_rank / z3.persistent_mem_bytes_per_rank == pytest.approx(8.0, abs=0.01)
    assert ddp.peak_mem_bytes_per_rank / z3.peak_mem_bytes_per_rank > 5.0
    assert z3.prefetched_step_ms < z3.blocking_step_ms


def test_graveyard_fp16_no_master_underflow() -> None:
    """Without an FP32 sharded master copy, FP16 updates at lr=1e-4 stall completely."""
    moved_fp16, moved_fp32 = fp16_no_master_underflow_ablation(lr=1e-4, steps=100)
    assert moved_fp16 == 0.0
    assert moved_fp32 == pytest.approx(0.005, rel=1e-2)
