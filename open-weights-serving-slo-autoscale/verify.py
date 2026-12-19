"""Verification entrypoint for open-weights-serving-slo-autoscale."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import simulate_all


def main() -> int:
    res = simulate_all(seconds=3600, seed=20261218)
    a1 = res["algo1_layerstream_rdma"]
    a2 = res["algo2_predictive_mpc"]
    f1 = res["f1_reactive_s3"]
    f2 = res["f2_static_peak_hotpool"]

    # Claim C1: LayerStream-RDMA-NVMe-Restore achieves > 25x cold-start speedup & < 0.5% SLO violations
    assert res["cold_start_speedup_x"] > 25.0, f"Speedup too low: {res['cold_start_speedup_x']}"
    assert a1.slo_violation_pct < 0.5, f"Algo1 SLO viol too high: {a1.slo_violation_pct}"
    assert a1.gpu_hours_consumed < f2.gpu_hours_consumed * 0.55

    # Claim C2: Predictive-LeadTime-MPC-Autoscale achieves 0.0% SLO violations & > 55% GPU-hour savings vs F2
    assert a2.slo_violation_pct == 0.0, f"Algo2 had SLO violations: {a2.slo_violation_pct}%"
    assert a2.slo_violations == 0
    gpu_savings_vs_f2 = 100.0 * (1.0 - a2.gpu_hours_consumed / f2.gpu_hours_consumed)
    assert gpu_savings_vs_f2 > 55.0, f"Algo2 GPU savings vs F2 too low: {gpu_savings_vs_f2:.2f}%"

    # Dead End F1: Reactive-HPA-S3-ColdStart suffers > 10% SLO violations across bursty spikes
    assert f1.cold_start_sec >= 45.0
    assert f1.slo_violation_pct > 10.0, f"F1 SLO violations unexpectedly low: {f1.slo_violation_pct}"

    # Dead End F2: Static-Peak-HotPool burns > 70% idle GPU waste
    assert f2.idle_gpu_waste_pct > 70.0, f"F2 idle waste unexpectedly low: {f2.idle_gpu_waste_pct}"

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proof_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
        proc = subprocess.run([lean_bin, proof_path], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: open-weights-serving-slo-autoscale")
    print(f"  Cold-start speedup: {res['cold_start_speedup_x']}x ({res['cold_start_times']})")
    print(f"  Algo1 SLO_viol={a1.slo_violation_pct}%, gpu_hrs={a1.gpu_hours_consumed}, idle={a1.idle_gpu_waste_pct}%")
    print(f"  Algo2 SLO_viol={a2.slo_violation_pct}% (0 violations), gpu_hrs={a2.gpu_hours_consumed} (-{gpu_savings_vs_f2:.1f}% vs F2), idle={a2.idle_gpu_waste_pct}%")
    print(f"  F1 SLO_viol={f1.slo_violation_pct}%, cold_start={f1.cold_start_sec}s, gpu_hrs={f1.gpu_hours_consumed}")
    print(f"  F2 SLO_viol={f2.slo_violation_pct}%, gpu_hrs={f2.gpu_hours_consumed}, idle={f2.idle_gpu_waste_pct}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
