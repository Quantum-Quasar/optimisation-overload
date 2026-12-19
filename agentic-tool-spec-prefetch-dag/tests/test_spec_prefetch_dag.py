"""Unit and numerical parity tests for Lab 2: agentic-tool-spec-prefetch-dag."""

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from conformal_dag_prefetch import (
    compute_dag_critical_slack,
    generate_agentic_dag_stream,
    simulate_dag_policy,
)
from kv_branch_cow import (
    CoWKVBranchPool,
    compare_cow_vs_deepcopy_memory,
    exact_fp64_attention,
    run_kv_rollback_parity_and_corruption_test,
)


@pytest.mark.parametrize("outlier_scale", [0.0, 12.0])
def test_cow_kv_rollback_and_commit_exact_zero_error(outlier_scale: float) -> None:
    res = run_kv_rollback_parity_and_corruption_test(outlier_scale=outlier_scale, seed=101)
    assert res["rollback_max_err"] == 0.0
    assert res["commit_max_err"] == 0.0
    assert res["leaked_pages_rollback"] == 0.0
    assert res["leaked_pages_commit"] == 0.0
    assert res["prefix_page_copies"] == 0.0
    assert res["inplace_corrupt_err"] > 1e-3


def test_cow_partial_tail_page_clone_isolation() -> None:
    """Appending to a forked branch with an unaligned prefix clones only the tail page."""
    rng = np.random.default_rng(5)
    pool = CoWKVBranchPool(page_size=16, d_head=32)
    # 20 tokens -> 1 full page (16) + 1 partial tail page (4)
    K0 = rng.standard_normal((20, 32))
    V0 = rng.standard_normal((20, 32))
    pool.append_tokens(0, K0, V0)
    b1 = pool.fork_branch(0)
    pool.append_tokens(b1, rng.standard_normal((6, 32)), rng.standard_normal((6, 32)))
    assert pool.total_page_copies == 1  # only the 1 partial tail page cloned
    pool.rollback_branch(b1)
    K_rb, V_rb = pool.materialize_kv(0)
    assert np.array_equal(K_rb, K0)
    assert np.array_equal(V_rb, V0)
    assert pool.live_pages == 2


def test_cow_vs_deepcopy_memory_dominance() -> None:
    mem = compare_cow_vs_deepcopy_memory(4096, 128, 4, 16)
    assert mem["cow_extra_pages"] == 32.0
    assert mem["deepcopy_extra_pages"] == 1056.0
    assert mem["extra_memory_reduction_x"] == 33.0


def test_dag_critical_slack_identifies_non_critical_node() -> None:
    dags = generate_agentic_dag_stream(num_dags=5, shift_at=3, seed=7)
    _, slack = compute_dag_critical_slack(dags[0].nodes)
    assert slack[0] == 0.0
    assert slack[5] == 0.0
    # Node 2 is the fast side-check branch and must have strictly positive slack
    assert slack[2] > 100.0


def test_conformal_gating_controls_ood_miss_rate_vs_dead_ends() -> None:
    dags = generate_agentic_dag_stream(num_dags=300, shift_at=150, seed=2026)
    base = simulate_dag_policy(dags, "NonSpec-Parallel-DAG")
    conf = simulate_dag_policy(dags, "Conformal-DAG-SpecPrefetch", nonspec_mean_ms=base.mean_makespan_ms)
    stat = simulate_dag_policy(dags, "Static-Confidence-NoConformal", nonspec_mean_ms=base.mean_makespan_ms)
    alw = simulate_dag_policy(dags, "Always-Speculate-AllBranches", nonspec_mean_ms=base.mean_makespan_ms)

    assert conf.speedup_vs_nonspec > 1.25
    assert conf.ood_miss_rate <= 0.11
    assert stat.ood_miss_rate > 3.0 * conf.ood_miss_rate
    assert alw.ood_miss_rate > 4.0 * conf.ood_miss_rate
    assert conf.non_critical_wasted_launches == 0
    assert alw.non_critical_wasted_launches == 600
    assert conf.side_effect_violations == 0
    assert exact_fp64_attention(np.ones(4), np.ones((2, 4)), np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])).shape == (4,)
