#!/usr/bin/env python3
"""Deterministic verification contract for battery-bess-peak-shaving-ai."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import CampusConfig, run_full_benchmark


def main() -> int:
    cfg = CampusConfig()
    res = run_full_benchmark(cfg)

    a1 = res["algo1"]
    a2 = res["algo2"]
    f1 = res["f1"]
    f2 = res["f2"]
    f3 = res["f3"]

    # Gate 1: Algo 2 achieves 0 DR violations, 0 ramp violations, peak <= 100 MW, >94% throughput
    assert a2.dr_violations == 0, f"Algo 2 had DR violations: {a2.dr_violations}"
    assert a2.ramp_violations == 0, f"Algo 2 had ramp violations: {a2.ramp_violations}"
    assert a2.peak_grid_mw <= cfg.grid_contract_cap_mw + 1e-6, f"Algo 2 peak {a2.peak_grid_mw}"
    assert a2.throughput_retention_pct >= 94.0, f"Algo 2 retention {a2.throughput_retention_pct}"
    assert a2.min_soc >= cfg.soc_min - 1e-9

    # Gate 2: Algo 1 achieves 0 ramp violations and beats F2 peak/cost substantially
    assert a1.ramp_violations == 0, f"Algo 1 had ramp violations: {a1.ramp_violations}"
    assert a1.peak_grid_mw < f2.peak_grid_mw - 10.0

    # Gate 3: F1 myopic threshold hits SoC cliff during DR and spikes grid to 128 MW
    assert f1.dr_violations >= 4, f"Expected F1 DR violations >=4, got {f1.dr_violations}"
    assert f1.peak_grid_mw >= 120.0, f"Expected F1 unshaved spike >=120 MW, got {f1.peak_grid_mw}"

    # Gate 4: F2 no-BESS suffers severe ramp violations and full 128 MW peak
    assert f2.ramp_violations >= 5, f"Expected F2 ramp violations >=5, got {f2.ramp_violations}"
    assert f2.peak_grid_mw >= 127.0
    assert f2.dr_violations == 12

    # Gate 5: F3 over-cycled arbitrage incurs >= 3x battery wear cost vs Algo 2
    wear_ratio = f3.wear_cost_usd / a2.wear_cost_usd
    assert wear_ratio >= 3.0, f"Expected F3 wear >=3x Algo 2, got {wear_ratio:.2f}x"

    # Gate 6: Algo 2 achieves substantial daily net cost savings vs F2
    cost_savings_vs_f2_pct = 100.0 * (1.0 - a2.net_daily_cost_usd / f2.net_daily_cost_usd)
    peak_reduction_pct = 100.0 * (1.0 - a2.peak_grid_mw / f2.peak_grid_mw)
    assert cost_savings_vs_f2_pct >= 15.0, f"Expected >=15% net cost savings, got {cost_savings_vs_f2_pct:.2f}%"
    assert peak_reduction_pct >= 20.0, f"Expected >=20% peak reduction, got {peak_reduction_pct:.2f}%"

    # Gate 7: Verify Lean 4 proofs if available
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
        "algo1_peak_mw": round(a1.peak_grid_mw, 2),
        "algo1_ramp_violations": a1.ramp_violations,
        "algo1_dr_violations": a1.dr_violations,
        "algo1_net_cost_usd": round(a1.net_daily_cost_usd, 2),
        "algo2_peak_mw": round(a2.peak_grid_mw, 2),
        "algo2_ramp_violations": a2.ramp_violations,
        "algo2_dr_violations": a2.dr_violations,
        "algo2_wear_cost_usd": round(a2.wear_cost_usd, 2),
        "algo2_net_cost_usd": round(a2.net_daily_cost_usd, 2),
        "algo2_throughput_retention_pct": round(a2.throughput_retention_pct, 2),
        "f1_peak_mw": round(f1.peak_grid_mw, 2),
        "f1_dr_violations": f1.dr_violations,
        "f1_net_cost_usd": round(f1.net_daily_cost_usd, 2),
        "f2_peak_mw": round(f2.peak_grid_mw, 2),
        "f2_ramp_violations": f2.ramp_violations,
        "f2_max_ramp_mw": round(f2.max_ramp_mw, 2),
        "f2_net_cost_usd": round(f2.net_daily_cost_usd, 2),
        "f3_wear_cost_usd": round(f3.wear_cost_usd, 2),
        "f3_vs_algo2_wear_ratio_x": round(wear_ratio, 2),
        "algo2_peak_reduction_vs_f2_pct": round(peak_reduction_pct, 2),
        "algo2_net_cost_savings_vs_f2_pct": round(cost_savings_vs_f2_pct, 2),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
