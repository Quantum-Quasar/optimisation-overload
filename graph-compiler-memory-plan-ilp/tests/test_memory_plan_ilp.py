"""Unit and zero-overlap verification tests for `graph-compiler-memory-plan-ilp`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    TensorInterval,
    compute_peak_live_lower_bound,
    plan_exact_bnb_ilp,
    run_all_benchmarks,
    verify_plan_zero_overlap,
)


def test_clique_lower_bound_exact() -> None:
    ts = [
        TensorInterval(0, "a", 0, 2, 10),
        TensorInterval(1, "b", 1, 3, 15),
        TensorInterval(2, "c", 3, 4, 12),
    ]
    assert compute_peak_live_lower_bound(ts) == 27


def test_overlap_detector_catches_collision() -> None:
    ts = [
        TensorInterval(0, "a", 0, 2, 10),
        TensorInterval(1, "b", 1, 3, 10),
    ]
    _, viol_bad = verify_plan_zero_overlap(ts, [0, 5])
    _, viol_ok = verify_plan_zero_overlap(ts, [0, 10])
    assert viol_bad == 1
    assert viol_ok == 0


def test_exact_bnb_hits_optimal_on_non_overlapping_reuse() -> None:
    ts = [
        TensorInterval(0, "a", 0, 1, 20),
        TensorInterval(1, "b", 2, 3, 25),
        TensorInterval(2, "c", 4, 5, 15),
    ]
    res = plan_exact_bnb_ilp(ts, "disjoint")
    assert res.peak_mem == 25
    assert res.overlap_violations == 0


def test_all_benchmarks_zero_overlap_and_dominance() -> None:
    for row in run_all_benchmarks():
        for k in ("alg1", "alg2", "d1", "d2", "d3"):
            assert row[k].overlap_violations == 0
            assert row[k].peak_mem >= row[k].lower_bound
        assert row["alg1"].peak_mem <= row["alg2"].peak_mem < row["d2"].peak_mem
        assert row["alg1"].peak_mem * 2.4 <= row["d1"].peak_mem


def test_pow2_buddy_d3_high_fragmentation() -> None:
    for row in run_all_benchmarks():
        assert row["d3"].peak_mem >= row["alg1"].peak_mem * 1.25
