"""Unit and soundness tests for `formal-lean4-quant-dot-error`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import run_all_benchmarks


def test_all_certified_algorithms_100pct_sound() -> None:
    for r in run_all_benchmarks():
        assert r["alg1"].sound
        assert r["alg2"].sound
        assert r["d2"].sound
        assert not r["alg1"].int16_overflowed
        assert not r["alg2"].int16_overflowed


def test_block_scaled_tighter_than_global_on_outliers() -> None:
    rows = {r["workload"]: r for r in run_all_benchmarks()}
    ht = rows["HeavyTail_12sigma_Outliers_d512"]
    assert ht["d2"].certified_bound / ht["alg1"].certified_bound >= 2.0


def test_outlier_split_tightest_certificate() -> None:
    rows = {r["workload"]: r for r in run_all_benchmarks()}
    ht = rows["HeavyTail_12sigma_Outliers_d512"]
    assert ht["d2"].certified_bound / ht["alg2"].certified_bound >= 3.5
    assert ht["alg2"].certified_bound < ht["alg1"].certified_bound


def test_dead_end_d1_int16_overflows_silently() -> None:
    rows = {r["workload"]: r for r in run_all_benchmarks()}
    adv = rows["Adversarial_SignAligned_d512"]
    assert adv["d1"].int16_overflowed
    assert not adv["d1"].sound


def test_dead_end_d3_heuristic_sqrtn_unsound_on_aligned() -> None:
    rows = {r["workload"]: r for r in run_all_benchmarks()}
    adv = rows["Adversarial_SignAligned_d512"]
    assert not adv["d3"].sound
    assert adv["d3"].actual_abs_err > 5.0 * adv["d3"].certified_bound


def test_alg2_never_looser_than_alg1() -> None:
    for r in run_all_benchmarks():
        assert r["alg2"].certified_bound <= r["alg1"].certified_bound + 1e-9
