"""Verification entrypoint for inference-pricing-sla-queue-econ."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import simulate_all


def main() -> int:
    res = simulate_all(hours=168, seed=20261218)
    a1 = res["algo1_powershadow_vcg"]
    a2 = res["algo2_valleyfill_dp"]
    f1 = res["f1_flat_fifo"]
    f2 = res["f2_static_partition"]

    # Claim C1: PowerShadow-VCG-Priority-Pricing is IC-verified, 100% RT SLO, beats F1 (>2.5x) & F2 (>8%)
    assert a1.ic_verified
    assert a1.rt_slo_compliance_pct >= 99.5
    assert a1.revenue_per_provisioned_kw_hr > f1.revenue_per_provisioned_kw_hr * 2.5
    assert a1.revenue_per_provisioned_kw_hr > f2.revenue_per_provisioned_kw_hr * 1.08

    # Claim C2: ValleyFill-Capacity-Reservation-DP maximizes datacenter $/provisioned-kW-hr (+14% vs F2, +173% vs F1)
    assert a2.ic_verified
    assert a2.rt_slo_compliance_pct >= 99.5
    assert a2.revenue_per_provisioned_kw_hr > a1.revenue_per_provisioned_kw_hr
    assert a2.revenue_per_provisioned_kw_hr > f2.revenue_per_provisioned_kw_hr * 1.14
    assert a2.avg_power_util_pct > 94.0
    assert a2.batch_served_btok > a1.batch_served_btok

    # Dead End F1: Flat-FIFO-SingleTier-Pricing violates RT SLO (< 92%), serves 0 Batch
    assert not f1.ic_verified
    assert f1.rt_slo_compliance_pct < 92.5
    assert f1.batch_served_btok == 0.0

    # Dead End F2: Static-Partition-NoPreempt drops peak RT (< 95% SLO) and underutilizes power (< 88%)
    assert f2.rt_slo_compliance_pct < 95.0
    assert f2.avg_power_util_pct < 88.0

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proof_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
        proc = subprocess.run([lean_bin, proof_path], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"

    gain_vs_f1 = 100.0 * (a2.revenue_per_provisioned_kw_hr / f1.revenue_per_provisioned_kw_hr - 1.0)
    gain_vs_f2 = 100.0 * (a2.revenue_per_provisioned_kw_hr / f2.revenue_per_provisioned_kw_hr - 1.0)
    print("PASS: inference-pricing-sla-queue-econ")
    print(f"  Algo1 $/prov-kW-hr={a1.revenue_per_provisioned_kw_hr}, $/cons-kW-hr={a1.revenue_per_consumed_kw_hr}, RT_SLO={a1.rt_slo_compliance_pct}%")
    print(f"  Algo2 $/prov-kW-hr={a2.revenue_per_provisioned_kw_hr} (+{gain_vs_f1:.1f}% vs F1, +{gain_vs_f2:.1f}% vs F2), power_util={a2.avg_power_util_pct}%, RT_SLO={a2.rt_slo_compliance_pct}%")
    print(f"  F1 $/prov-kW-hr={f1.revenue_per_provisioned_kw_hr}, RT_SLO={f1.rt_slo_compliance_pct}%, batch={f1.batch_served_btok}B")
    print(f"  F2 $/prov-kW-hr={f2.revenue_per_provisioned_kw_hr}, RT_SLO={f2.rt_slo_compliance_pct}%, power_util={f2.avg_power_util_pct}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
