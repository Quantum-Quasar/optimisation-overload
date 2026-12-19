"""Unit, monotonicity, edge-case, and speedup tests for Divide-and-Conquer Monotone-Optima DP."""

import numpy as np
import pytest

from sim import (
    evaluate_partition_cost,
    make_heterogeneous_llm_layers,
    partition_dp_dc,
    partition_dp_naive,
    partition_greedy_equal_sum,
    validate_partition,
    verify_split_monotonicity,
)


@pytest.mark.parametrize("dist", ["uniform", "skewed", "bimodal"])
def test_exact_cost_agreement_across_layer_distributions(dist: str):
    rng = np.random.default_rng(100)
    N, K = 96, 8
    if dist == "uniform":
        w = np.ones(N, dtype=np.float64) * 2.0
    elif dist == "skewed":
        w = np.exp(rng.uniform(0.0, 2.5, size=N))
    else:
        w = np.array([1.0] * 72 + [8.0] * 24, dtype=np.float64)

    res_n = partition_dp_naive(w, K, cost_mode="l2", record_opt=True)
    res_d = partition_dp_dc(w, K, cost_mode="l2")

    assert abs(res_n.optimal_cost - res_d.optimal_cost) < 1e-11
    assert validate_partition(res_d.boundaries, K, N)
    assert abs(evaluate_partition_cost(w, res_d.boundaries, "l2") - res_d.optimal_cost) < 1e-11
    assert res_n.opt_table is not None
    is_mono, viol = verify_split_monotonicity(res_n.opt_table, K, N)
    assert is_mono and viol == 0


def test_boundary_case_k_equals_1():
    w = np.array([2.0, 5.0, 1.0, 4.0, 3.0], dtype=np.float64)
    res_n = partition_dp_naive(w, 1)
    res_d = partition_dp_dc(w, 1)
    assert res_n.boundaries == (0, 5)
    assert res_d.boundaries == (0, 5)
    assert abs(res_d.optimal_cost - 225.0) < 1e-12
    assert abs(res_n.optimal_cost - res_d.optimal_cost) < 1e-12


def test_boundary_case_k_equals_n():
    w = np.array([2.0, 5.0, 1.0, 4.0, 3.0], dtype=np.float64)
    res_n = partition_dp_naive(w, 5)
    res_d = partition_dp_dc(w, 5)
    assert res_n.boundaries == (0, 1, 2, 3, 4, 5)
    assert res_d.boundaries == (0, 1, 2, 3, 4, 5)
    expected = float(np.sum(w * w))
    assert abs(res_d.optimal_cost - expected) < 1e-12
    assert abs(res_n.optimal_cost - expected) < 1e-12


def test_quadratic_plus_linear_comm_cost_exact_parity():
    w = make_heterogeneous_llm_layers(128, seed=7)
    res_n = partition_dp_naive(w, 8, cost_mode="l2_comm", alpha=1.5, beta=4.0, record_opt=True)
    res_d = partition_dp_dc(w, 8, cost_mode="l2_comm", alpha=1.5, beta=4.0)

    assert abs(res_n.optimal_cost - res_d.optimal_cost) < 1e-11
    assert validate_partition(res_d.boundaries, 8, 128)
    assert res_n.opt_table is not None
    is_mono, _ = verify_split_monotonicity(res_n.opt_table, 8, 128)
    assert is_mono


def test_transition_collapse_and_wall_speedup_on_n512():
    w = make_heterogeneous_llm_layers(512, seed=42)
    res_n = partition_dp_naive(w, 16, cost_mode="l2")
    res_d = partition_dp_dc(w, 16, cost_mode="l2")
    assert abs(res_n.optimal_cost - res_d.optimal_cost) < 1e-11
    assert res_n.transitions / res_d.transitions > 25.0
    assert res_n.elapsed_ms / max(res_d.elapsed_ms, 1e-9) > 8.0


def test_greedy_heuristic_is_strictly_suboptimal_on_bimodal_layers():
    w = np.array([1.0] * 56 + [12.0] * 8, dtype=np.float64)
    opt = partition_dp_dc(w, 8, cost_mode="l2")
    greedy = partition_greedy_equal_sum(w, 8, cost_mode="l2")
    assert greedy.optimal_cost > opt.optimal_cost * 1.10


def test_concave_non_quadrangle_cost_violates_monotonicity():
    rng = np.random.default_rng(7)
    w = rng.uniform(1.0, 5.0, size=48)
    naive = partition_dp_naive(w, 6, cost_mode="concave_cap", cap=12.0, record_opt=True)
    dc = partition_dp_dc(w, 6, cost_mode="concave_cap", cap=12.0)
    assert naive.opt_table is not None
    is_mono, viol = verify_split_monotonicity(naive.opt_table, 6, 48)
    assert not is_mono and viol > 0
    assert dc.optimal_cost > naive.optimal_cost
