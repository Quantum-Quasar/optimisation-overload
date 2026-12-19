"""Unit and convergence tests for cuda-kernel-occupancy-autotune-bo."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    KernelConfig,
    SMEM_MAX_BYTES,
    build_search_space,
    config_smem_bytes,
    is_hardware_feasible,
    is_pruned_candidate,
    run_benchmark_suite,
    true_kernel_tflops,
)


def test_smem_feasibility_rejects_oversized_tile() -> None:
    huge = KernelConfig(block_m=256, block_n=256, block_k=128, num_warps=8, num_stages=5)
    assert config_smem_bytes(huge) > SMEM_MAX_BYTES
    assert not is_hardware_feasible(huge)
    assert true_kernel_tflops(huge) == 0.0


def test_pruning_eliminates_over_80_percent_without_losing_oracle() -> None:
    full = build_search_space()
    pruned = [c for c in full if is_pruned_candidate(c)]
    assert len(full) == 2400
    assert len(pruned) <= 480
    assert max(true_kernel_tflops(c) for c in full) == max(true_kernel_tflops(c) for c in pruned)


def test_pruned_gp_ei_converges_under_25_evals() -> None:
    res = run_benchmark_suite(seed=42)
    r = res["HW-Constraint-Pruned-GP-EI"]
    assert r.evaluations_used < 25
    assert r.infeasible_evals == 0
    assert r.pct_of_oracle >= 96.0


def test_roofline_prior_bo_converges_in_15_evals() -> None:
    res = run_benchmark_suite(seed=42)
    r = res["Roofline-Prior-MultiFidelity-BO"]
    assert r.evaluations_used <= 15
    assert r.infeasible_evals == 0
    assert r.pct_of_oracle >= 98.0


def test_dead_ends_falsified_on_budget_and_infeasibility() -> None:
    res = run_benchmark_suite(seed=42)
    assert res["Exhaustive-Grid-Search"].evaluations_used == 2400
    assert res["Unpruned-Random-Search-25"].infeasible_evals > 0
    assert res["Unpruned-Vanilla-BO-ZeroPrior"].infeasible_evals > 0
