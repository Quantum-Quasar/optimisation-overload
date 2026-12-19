"""Unit and formal soundness tests for formal-smt-tensor-shape-verifier."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    TensorView,
    build_dynamic_graph_suite,
    check_inplace_safe_polyhedral,
    check_inplace_safe_storage_id_only,
    check_inplace_safe_zero_stride_only,
    check_pairwise_aliasing_polyhedral,
    check_self_aliasing_polyhedral,
    run_full_benchmark,
    verify_graph_concrete_fuzz,
    verify_graph_smt,
)


def test_smt_proves_all_safe_dynamic_graphs() -> None:
    dom, suite = build_dynamic_graph_suite()
    for name, ops, gt_safe in suite:
        if gt_safe:
            res = verify_graph_smt(name, ops, dom)
            assert res.is_safe, f"False positive on {name}: {res.reason}"


def test_smt_refutes_all_buggy_dynamic_graphs_with_witness() -> None:
    dom, suite = build_dynamic_graph_suite()
    for name, ops, gt_safe in suite:
        if not gt_safe:
            res = verify_graph_smt(name, ops, dom)
            assert not res.is_safe
            assert res.counterexample is not None
            concrete_check = verify_graph_concrete_fuzz(name, ops, [res.counterexample])
            assert not concrete_check.is_safe


def test_concrete_sampling_misses_dynamic_bugs() -> None:
    _, suite = build_dynamic_graph_suite()
    sample_env = [{"B": 1, "S": 16, "H": 8}]
    missed = 0
    for name, ops, gt_safe in suite:
        if not gt_safe and verify_graph_concrete_fuzz(name, ops, sample_env).is_safe:
            missed += 1
    assert missed == 5


def test_polyhedral_gcd_proves_even_odd_slices_disjoint() -> None:
    even = TensorView("even", 1, 0, (16,), (2,))
    odd = TensorView("odd", 1, 1, (16,), (2,))
    aliases, reason = check_pairwise_aliasing_polyhedral(even, odd)
    assert not aliases
    assert "gcd_lattice" in reason


def test_polyhedral_catches_positive_stride_sliding_window_self_alias() -> None:
    win = TensorView("win", 3, 0, (4, 3), (1, 1))
    self_alias, reason = check_self_aliasing_polyhedral(win)
    assert self_alias
    assert "overlapping_strided_window" in reason
    assert check_inplace_safe_zero_stride_only(win, []) is True


def test_storage_id_only_falsely_blocks_disjoint_split() -> None:
    left = TensorView("left", 1, 0, (4, 8), (8, 1))
    right = TensorView("right", 1, 32, (4, 8), (8, 1))
    safe_poly, _ = check_inplace_safe_polyhedral(left, [right])
    assert safe_poly is True
    assert check_inplace_safe_storage_id_only(left, [right]) is False


def test_full_benchmark_zero_fn_zero_fp() -> None:
    res = run_full_benchmark()
    assert res["algo1_smt_recall_pct"] == 100.0
    assert res["algo2_poly_false_negatives"] == 0
    assert res["algo2_poly_false_positives"] == 0
