"""Unit, hardware-cliff, soundness, and parity tests for `mlir-triton-autotune-search/`."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from algorithms import (  # noqa: E402
    hardware_cliff_pareto_pruner,
    run_exhaustive_oracle,
    run_feasible_roofline_bo,
    run_flops_only_analytical,
    run_static_default,
    run_unconstrained_blackbox_bo,
    run_unconstrained_random_search,
)
from benchmarks import build_workloads  # noqa: E402
from hw_sim import (  # noqa: E402
    B200_SXM,
    H100_SXM5,
    WorkloadSpec,
    build_schedule_space,
    compute_hardware_resources,
    evaluate_ground_truth_space,
)


def test_schedule_space_cardinality_and_uniqueness() -> None:
    space = build_schedule_space()
    assert space.size == 70000
    # Verify round-trip find_index for static default
    idx = space.find_index(128, 128, 64, 8, 3, 1, 1)
    assert space.config_tuple(idx) == (128, 128, 64, 8, 3, 1, 1)


def test_hardware_cliffs_smem_and_hopper168_and_wgmma() -> None:
    space = build_schedule_space()
    wl_h100 = WorkloadSpec(
        name="H100_test",
        kernel_type="gemm",
        gpu=H100_SXM5,
        dtype="fp16",
        M=4096,
        N=4096,
        K=4096,
    )
    res = compute_hardware_resources(space, wl_h100)

    # 228 KB SMEM cliff: any smem_bytes > 233472 must be unlaunchable (occ == 0)
    over_smem = res["smem_bytes"] > 228 * 1024
    assert np.any(over_smem)
    assert np.all(res["occ"][over_smem] == 0)

    # WGMMA 4-warp rule: num_warps == 2 must be invalid
    two_warp = space.num_warps == 2
    assert np.all(~res["strictly_valid"][two_warp])

    # Hopper 168-reg cliff: warps >= 12 with regs > 168 flagged and excluded from strictly_valid
    assert np.any(res["hopper_168_cliff"])
    assert np.all(~res["strictly_valid"][res["hopper_168_cliff"]])

    # Blackwell TMEM offloads accumulators so Hopper 168-reg cliff is inactive on B200
    wl_b200 = WorkloadSpec(
        name="B200_test",
        kernel_type="gemm",
        gpu=B200_SXM,
        dtype="fp16",
        M=4096,
        N=4096,
        K=4096,
    )
    res_b200 = compute_hardware_resources(space, wl_b200)
    assert not np.any(res_b200["hopper_168_cliff"])
    assert np.any(~res_b200["tmem_valid"])


@pytest.mark.parametrize("wl", build_workloads(), ids=lambda w: w.name)
def test_pruner_soundness_and_oracle_retention(wl: WorkloadSpec) -> None:
    space = build_schedule_space()
    gt = evaluate_ground_truth_space(space, wl)
    prune = hardware_cliff_pareto_pruner(space, wl)

    # >95% pruned
    assert prune.pruned_fraction >= 0.95
    assert prune.frontier_indices.size > 0
    # Zero invalid or cliff configs in frontier
    assert np.all(gt["strictly_valid"][prune.frontier_indices])
    # Exact global oracle survives inside the pruned frontier
    oracle_idx = int(np.argmax(gt["true_tflops"]))
    assert np.any(prune.frontier_indices == oracle_idx)


@pytest.mark.parametrize("wl", build_workloads(), ids=lambda w: w.name)
def test_feasible_roofline_bo_hits_98pct_in_under_15_evals(wl: WorkloadSpec) -> None:
    space = build_schedule_space()
    gt = evaluate_ground_truth_space(space, wl)
    res = run_feasible_roofline_bo(space, wl, gt, budget=14)

    assert res.evaluations <= 14
    assert res.invalid_or_cliff_evals == 0
    assert res.oracle_ratio >= 0.98


def test_dead_end_falsifications_on_representative_workloads() -> None:
    space = build_schedule_space()
    wls = {w.name: w for w in build_workloads()}

    # D1: Unconstrained search hits heavy cliff failures on FA3
    wl_fa3 = wls["H100_FA3_DecodeAdj_Q64_KV8K_FP16"]
    gt_fa3 = evaluate_ground_truth_space(space, wl_fa3)
    rand_res = run_unconstrained_random_search(space, gt_fa3, budget=15, seed=7)
    bb_res = run_unconstrained_blackbox_bo(space, gt_fa3, budget=15, seed=7)
    assert rand_res.invalid_or_cliff_rate >= 0.70
    assert bb_res.invalid_or_cliff_rate >= 0.70

    # D2 & D3: Skinny decode GEMM exposes FLOPs-only & static default failures
    wl_skinny = wls["B200_GEMM_SkinnyDecode_16x8192_FP16"]
    gt_skinny = evaluate_ground_truth_space(space, wl_skinny)
    oracle = run_exhaustive_oracle(space, gt_skinny)
    flops_only = run_flops_only_analytical(space, gt_skinny)
    static_def = run_static_default(space, gt_skinny)
    assert flops_only.oracle_ratio < 0.30
    assert oracle.best_tflops / static_def.best_tflops >= 2.5
