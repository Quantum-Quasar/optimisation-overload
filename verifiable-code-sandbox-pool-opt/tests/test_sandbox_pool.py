"""Unit and exactness tests for `verifiable-code-sandbox-pool-opt/`."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    UnitTestSpec,
    content_hash_deps,
    evaluate_dep_cache_and_smiths_fail_fast,
    evaluate_isolation_vs_shared_exec_f2,
    evaluate_microvm_pool_throughput,
    execute_test_suite_exact,
    order_tests_smiths_rule,
)


def test_content_hash_order_invariant():
    h1 = content_hash_deps(["pytest==8.0", "numpy==1.26", "scipy==1.12"])
    h2 = content_hash_deps(["scipy==1.12", "pytest==8.0", "numpy==1.26"])
    h3 = content_hash_deps(["pytest==8.0", "numpy==1.25", "scipy==1.12"])
    assert h1 == h2
    assert h1 != h3


def test_smiths_rule_ordering():
    tests = [
        UnitTestSpec("slow_rare", 40.0, 0.1),
        UnitTestSpec("fast_common", 2.0, 0.5),
        UnitTestSpec("mid", 10.0, 0.5),
    ]
    ordered = order_tests_smiths_rule(tests)
    assert [t.name for t in ordered] == ["fast_common", "mid", "slow_rare"]


def test_fail_fast_exact_verdict_parity():
    costs = [5.0, 10.0, 20.0, 30.0]
    for mask in range(16):
        outcomes = [bool((mask >> i) & 1) for i in range(4)]
        v_ff, c_ff = execute_test_suite_exact(outcomes, costs, fail_fast=True)
        v_full, c_full = execute_test_suite_exact(outcomes, costs, fail_fast=False)
        assert v_ff == v_full
        assert c_ff <= c_full


def test_microvm_pool_hits_100k_rpm_and_beats_cold_f1():
    pool = evaluate_microvm_pool_throughput()
    assert pool["algo1_meets_100k_target"]
    assert pool["algo1_sustained_rpm"] >= 100_000.0
    assert pool["algo1_vs_f1_throughput_gain_x"] > 15.0
    assert pool["cow_mem_savings_x"] > 10.0


def test_isolation_zero_contamination_vs_f2():
    iso = evaluate_isolation_vs_shared_exec_f2(seed=4711)
    assert iso["algo1_microvm_contamination_rate"] == 0.0
    assert iso["f2_shared_exec_contamination_rate"] > 0.10


def test_dep_cache_and_smiths_fail_fast_zero_mismatches():
    ex = evaluate_dep_cache_and_smiths_fail_fast(seed=4712)
    assert ex["verdict_mismatches"] == 0
    assert ex["algo2_vs_f3_speedup_x"] > 5.0
