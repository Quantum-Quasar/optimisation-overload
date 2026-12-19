#!/usr/bin/env python3
"""Deterministic verification contract for immersion-two-phase-cooling-opt."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import TankConfig, optimize_subcool_flow_pareto, place_vapor_plume_aware, run_full_benchmark, nominal_workload_powers_w


def main() -> int:
    cfg = TankConfig()
    res = run_full_benchmark(cfg)

    a1 = res["algo1"]
    a2 = res["algo2"]
    f1 = res["f1"]
    f2 = res["f2"]
    f3 = res["f3"]

    # Gate 1: F1 (CHF-blind top-heavy placement) triggers CHF safety violations / dryout
    assert f1.max_chf_ratio > 0.90, f"Expected F1 severe CHF overload, got {f1.max_chf_ratio:.4f}"
    assert f1.margin_violations >= 4, f"Expected >=4 margin violations for F1, got {f1.margin_violations}"

    # Gate 2: Algo 1 eliminates all dryout & margin violations at nominal flow with 100% throughput
    assert a1.dryout_slots == 0, f"Algo 1 had dryout slots: {a1.dryout_slots}"
    assert a1.margin_violations == 0, f"Algo 1 had margin violations: {a1.margin_violations}"
    assert a1.max_chf_ratio <= 0.80, f"Algo 1 exceeded 0.80 CHF limit: {a1.max_chf_ratio:.4f}"
    assert a1.max_chf_ratio < f1.max_chf_ratio - 0.15, "Algo 1 did not substantially beat F1 CHF ratio"
    assert a1.effective_throughput_ratio == 1.0

    # Gate 3: Algo 2 cuts cooling power dramatically vs F2 overpumping while keeping 0 violations
    assert a2.dryout_slots == 0 and a2.margin_violations == 0
    cool_savings_vs_f2 = 1.0 - (a2.total_cooling_w / f2.total_cooling_w)
    pump_ratio_f2_vs_a2 = f2.pump_power_w / a2.pump_power_w
    assert cool_savings_vs_f2 >= 0.55, f"Expected >=55% cooling savings vs F2, got {cool_savings_vs_f2:.4f}"
    assert pump_ratio_f2_vs_a2 >= 5.0, f"Expected >=5x pump power reduction vs F2, got {pump_ratio_f2_vs_a2:.2f}x"
    assert a2.ppue < f2.ppue - 0.10

    # Gate 4: F3 reactive throttling incurs severe straggler throughput loss
    assert f3.effective_throughput_ratio < 0.85, (
        f"Expected F3 severe straggler throttle, got {f3.effective_throughput_ratio:.4f}"
    )

    # Gate 5: Pareto frontier is strictly monotonic in (max_chf_ratio, total_cooling_w)
    aware_cols = place_vapor_plume_aware(nominal_workload_powers_w(), cfg)
    _, pareto = optimize_subcool_flow_pareto(aware_cols, cfg)
    assert len(pareto) >= 10
    for idx in range(1, len(pareto)):
        assert pareto[idx].max_chf_ratio >= pareto[idx - 1].max_chf_ratio
        assert pareto[idx].total_cooling_w < pareto[idx - 1].total_cooling_w

    # Gate 6: Verify Lean 4 proofs if lean binary is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run(
            [lean_bin, str(LAB_DIR / "proofs.lean")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stderr}\n{proc.stdout}"

    summary = {
        "status": "PASS",
        "algo1_max_chf_ratio": round(a1.max_chf_ratio, 4),
        "algo1_ppue": round(a1.ppue, 4),
        "algo2_max_chf_ratio": round(a2.max_chf_ratio, 4),
        "algo2_flow_ratio": round(a2.flow_ratio, 4),
        "algo2_subcool_c": round(a2.subcool_c, 4),
        "algo2_total_cooling_w": round(a2.total_cooling_w, 2),
        "algo2_pump_w": round(a2.pump_power_w, 2),
        "algo2_ppue": round(a2.ppue, 4),
        "f1_max_chf_ratio": round(f1.max_chf_ratio, 4),
        "f1_dryout_slots": f1.dryout_slots,
        "f1_margin_violations": f1.margin_violations,
        "f2_total_cooling_w": round(f2.total_cooling_w, 2),
        "f2_pump_w": round(f2.pump_power_w, 2),
        "f2_ppue": round(f2.ppue, 4),
        "f3_throughput_ratio": round(f3.effective_throughput_ratio, 4),
        "cooling_savings_vs_f2_pct": round(cool_savings_vs_f2 * 100.0, 2),
        "pump_reduction_vs_f2_x": round(pump_ratio_f2_vs_a2, 2),
        "pareto_points": len(pareto),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
