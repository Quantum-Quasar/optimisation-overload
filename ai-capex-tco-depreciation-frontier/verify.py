"""Deterministic verification script for `ai-capex-tco-depreciation-frontier/`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from simulator import run_full_benchmark


def main() -> int:
    res = run_full_benchmark()

    # Hardware perf/MW density certificate
    assert abs(res.h100_to_rubin_perf_per_mw_x - 4.25) < 1e-6

    # C1: Algo 1 PowerEnvelope-Replacement-DP strictly beats F1 (6yr hold) and F2 (12mo churn)
    assert res.algo1_tco_per_btok_usd < res.f1_hold6yr_tco_per_btok_usd
    assert res.algo1_tco_per_btok_usd < res.f2_churn12mo_tco_per_btok_usd
    assert res.algo1_savings_vs_f1_pct >= 25.0, (
        f"Expected Algo 1 savings vs F1 >= 25%, got {res.algo1_savings_vs_f1_pct:.2f}%"
    )
    assert res.algo1_savings_vs_f2_pct >= 25.0, (
        f"Expected Algo 1 savings vs F2 >= 25%, got {res.algo1_savings_vs_f2_pct:.2f}%"
    )
    assert len(res.algo1_refresh_months) >= 1

    # C2: Algo 2 Cascaded-Tier-Migration strictly improves on Algo 1 single-tier resale
    assert res.algo2_cascade_tco_per_btok_usd < res.algo1_tco_per_btok_usd
    assert res.algo2_extra_savings_vs_algo1_pct >= 2.0, (
        f"Expected Algo 2 extra savings >= 2%, got {res.algo2_extra_savings_vs_algo1_pct:.2f}%"
    )

    # F1 & F2 sanity checks
    assert res.algo1_total_btok > res.f1_hold6yr_total_btok * 2.0

    # Machine-checked Lean 4 verification
    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    if lean_bin:
        lean_file = os.path.join(HERE, "proofs.lean")
        proc = subprocess.run([lean_bin, lean_file], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof check failed:\n{proc.stdout}\n{proc.stderr}"

    print(
        json.dumps(
            {
                "status": "PASS",
                "h100_to_rubin_perf_per_mw_x": round(res.h100_to_rubin_perf_per_mw_x, 4),
                "algo1_tco_per_btok_usd": round(res.algo1_tco_per_btok_usd, 4),
                "algo1_total_btok": round(res.algo1_total_btok, 2),
                "algo1_refresh_months": res.algo1_refresh_months,
                "algo2_cascade_tco_per_btok_usd": round(res.algo2_cascade_tco_per_btok_usd, 4),
                "algo2_extra_savings_vs_algo1_pct": round(res.algo2_extra_savings_vs_algo1_pct, 2),
                "f1_hold6yr_tco_per_btok_usd": round(res.f1_hold6yr_tco_per_btok_usd, 4),
                "f1_hold6yr_total_btok": round(res.f1_hold6yr_total_btok, 2),
                "f2_churn12mo_tco_per_btok_usd": round(res.f2_churn12mo_tco_per_btok_usd, 4),
                "algo1_savings_vs_f1_pct": round(res.algo1_savings_vs_f1_pct, 2),
                "algo1_savings_vs_f2_pct": round(res.algo1_savings_vs_f2_pct, 2),
                "lean4_verified": bool(lean_bin),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
