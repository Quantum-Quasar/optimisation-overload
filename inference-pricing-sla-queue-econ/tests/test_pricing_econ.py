"""Unit and parity tests for inference-pricing-sla-queue-econ."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulator import DatacenterSpec, check_ic_constraints, simulate_all


def test_deterministic_reproducibility():
    assert simulate_all(168, 20261218) == simulate_all(168, 20261218)


def test_ic_constraints_hold_for_default_prices():
    assert check_ic_constraints(DatacenterSpec())


def test_powershadow_vcg_beats_f1_and_f2():
    res = simulate_all()
    a1 = res["algo1_powershadow_vcg"]
    f1 = res["f1_flat_fifo"]
    f2 = res["f2_static_partition"]
    assert a1.rt_slo_compliance_pct >= 99.5
    assert a1.revenue_per_provisioned_kw_hr > f1.revenue_per_provisioned_kw_hr * 2.5
    assert a1.revenue_per_provisioned_kw_hr > f2.revenue_per_provisioned_kw_hr * 1.08


def test_valleyfill_dp_strictly_dominates_all_pathways():
    res = simulate_all()
    a1 = res["algo1_powershadow_vcg"]
    a2 = res["algo2_valleyfill_dp"]
    assert a2.revenue_per_provisioned_kw_hr > a1.revenue_per_provisioned_kw_hr
    assert a2.net_revenue_usd > a1.net_revenue_usd
    assert a2.avg_power_util_pct > 94.0


def test_f1_flat_fifo_suffers_hol_slo_violations_and_zero_batch():
    res = simulate_all()
    f1 = res["f1_flat_fifo"]
    assert f1.rt_slo_compliance_pct < 92.5
    assert f1.batch_served_btok == 0.0
    assert not f1.ic_verified


def test_f2_static_partition_drops_peak_rt_and_underutilizes_power():
    res = simulate_all()
    f2 = res["f2_static_partition"]
    a2 = res["algo2_valleyfill_dp"]
    assert f2.rt_slo_compliance_pct < 95.0
    assert f2.avg_power_util_pct < a2.avg_power_util_pct - 8.0
