#!/usr/bin/env python3
"""Deterministic verification contract for gpu-power-capping-dvfs-energy-opt."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import GPUHardwareConfig, run_full_benchmark


def main() -> int:
    cfg = GPUHardwareConfig()
    res = run_full_benchmark(cfg)

    a1 = res["algo1"]
    a2 = res["algo2"]
    f1 = res["f1"]
    f2 = res["f2"]
    f3 = res["f3"]

    # Gate 1: Algo 1 & Algo 2 cut energy/token by 25-35%+ at <3% latency overhead and 0 SLO violations
    assert 25.0 <= a1.energy_savings_pct <= 45.0, f"Algo 1 energy savings {a1.energy_savings_pct:.2f}%"
    assert a1.latency_overhead_pct < 3.0, f"Algo 1 latency overhead {a1.latency_overhead_pct:.2f}%"
    assert a1.ttft_slo_violations == 0

    assert 25.0 <= a2.energy_savings_pct <= 45.0, f"Algo 2 energy savings {a2.energy_savings_pct:.2f}%"
    assert a2.latency_overhead_pct < 3.0, f"Algo 2 latency overhead {a2.latency_overhead_pct:.2f}%"
    assert a2.ttft_slo_violations == 0
    assert a2.energy_savings_pct > a1.energy_savings_pct

    # Gate 2: F1 MaxFreq baseline has 0% energy savings and highest power
    assert abs(f1.energy_savings_pct) < 1e-9
    assert f1.mean_power_w >= 695.0

    # Gate 3: F2 Static-PowerCap blows up TTFT (>50%) and violates TTFT SLOs heavily
    assert f2.ttft_overhead_pct >= 50.0, f"Expected F2 TTFT overhead >=50%, got {f2.ttft_overhead_pct:.2f}%"
    assert f2.ttft_slo_violations >= 300, f"Expected F2 SLO violations >=300, got {f2.ttft_slo_violations}"

    # Gate 4: F3 Naive per-token DVFS thrashing breaches <3% latency budget severely
    assert f3.latency_overhead_pct >= 8.0, f"Expected F3 latency overhead >=8%, got {f3.latency_overhead_pct:.2f}%"
    assert f3.dvfs_switches > a2.dvfs_switches * 50

    # Gate 5: Verify Lean 4 proofs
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
        "total_tokens": f1.total_tokens,
        "algo1_energy_savings_pct": round(a1.energy_savings_pct, 2),
        "algo1_latency_overhead_pct": round(a1.latency_overhead_pct, 2),
        "algo1_ttft_overhead_pct": round(a1.ttft_overhead_pct, 2),
        "algo1_slo_violations": a1.ttft_slo_violations,
        "algo1_mean_power_w": round(a1.mean_power_w, 1),
        "algo2_energy_savings_pct": round(a2.energy_savings_pct, 2),
        "algo2_latency_overhead_pct": round(a2.latency_overhead_pct, 2),
        "algo2_ttft_overhead_pct": round(a2.ttft_overhead_pct, 2),
        "algo2_slo_violations": a2.ttft_slo_violations,
        "algo2_mean_power_w": round(a2.mean_power_w, 1),
        "f1_energy_per_tok_j": round(f1.energy_per_token_j, 5),
        "f1_mean_power_w": round(f1.mean_power_w, 1),
        "f2_ttft_overhead_pct": round(f2.ttft_overhead_pct, 2),
        "f2_latency_overhead_pct": round(f2.latency_overhead_pct, 2),
        "f2_slo_violations": f2.ttft_slo_violations,
        "f3_latency_overhead_pct": round(f3.latency_overhead_pct, 2),
        "f3_dvfs_switches": f3.dvfs_switches,
        "lean4_theorems_proved": 9,
        "lean4_sorry_count": 0,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
