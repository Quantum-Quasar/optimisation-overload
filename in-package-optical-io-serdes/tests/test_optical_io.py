"""Unit and parity tests for `in-package-optical-io-serdes`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    DEFAULT_DOMAINS,
    copper_serdes_pj_per_bit,
    evaluate_io_policy,
    in_package_optical_pj_per_bit,
    run_all_benchmarks,
    verify_exact_pareto_optimality,
)


def test_copper_crossover_and_retimer_wall() -> None:
    pj_short, hops_short = copper_serdes_pj_per_bit(0.08)
    pj_mid, hops_mid = copper_serdes_pj_per_bit(1.50)
    pj_long, hops_long = copper_serdes_pj_per_bit(15.0)
    assert hops_short == 0 and pj_short < 0.50
    assert hops_mid == 0 and pj_mid > 7.0
    assert hops_long >= 10 and pj_long > 50.0


def test_sub_1pj_in_package_optics() -> None:
    pj_fixed = in_package_optical_pj_per_bit(15.0, adaptive_mrm=False, utilization=0.65)
    pj_adapt = in_package_optical_pj_per_bit(15.0, adaptive_mrm=True, utilization=0.65)
    assert pj_fixed < 1.0
    assert pj_adapt < 0.70
    assert pj_adapt < pj_fixed


def test_exact_pareto_optimality_all_domains() -> None:
    for dom in DEFAULT_DOMAINS:
        gaps = verify_exact_pareto_optimality(dom)
        assert gaps["alg1_gap"] < 1e-13
        assert gaps["alg2_gap"] < 1e-13


def test_hybrid_beats_fixed_cpo_on_short_reach() -> None:
    dom = DEFAULT_DOMAINS[0]
    a1 = evaluate_io_policy(dom, "Pareto-Reach-Hybrid-Cu-Opt")
    d3 = evaluate_io_policy(dom, "Unoptimized-FixedLaser-CPO-ShortReach")
    assert a1.tier_choices[0] == "Passive-Cu"
    assert a1.short_reach_pj < 0.50 * d3.short_reach_pj
    assert a1.avg_pj_per_bit < d3.avg_pj_per_bit


def test_1024gpu_power_savings_vs_osfp_and_copper() -> None:
    dom = DEFAULT_DOMAINS[0]
    a2 = evaluate_io_policy(dom, "Thermal-Adaptive-WDM-MRM-Opt")
    d1 = evaluate_io_policy(dom, "All-Copper-224G-RetimerChain")
    d2 = evaluate_io_policy(dom, "Pluggable-OSFP-FrontPanel")
    assert a2.total_io_power_kw < 10.0
    assert d1.total_io_power_kw > 250.0
    assert d2.total_io_power_kw > 200.0


def test_run_all_benchmarks_strict_ordering() -> None:
    rows = run_all_benchmarks()
    assert len(rows) == 3
    for r in rows:
        assert r["alg2"].avg_pj_per_bit < r["alg1"].avg_pj_per_bit < r["d3"].avg_pj_per_bit
        assert r["d3"].avg_pj_per_bit < r["d2"].avg_pj_per_bit
