"""Deterministic verification script for `multi-cloud-gpu-arbitrage-sched/`."""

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
    res = run_full_benchmark(seed=20261218)

    # C1: Algo 1 Bellman DP & Online Hysteresis beat F1 Greedy and F2 Static Peak
    assert res.algo1_bellman_cost_per_mtok <= res.algo1_online_cost_per_mtok + 1e-9
    assert res.algo1_online_cost_per_mtok < res.f1_greedy_cost_per_mtok
    assert res.algo1_online_cost_per_mtok < res.f2_static_peak_cost_per_mtok
    assert res.algo1_savings_vs_f1_pct >= 40.0, (
        f"Expected Algo 1 savings vs F1 >= 40%, got {res.algo1_savings_vs_f1_pct:.2f}%"
    )
    assert res.algo1_online_migrations < res.f1_greedy_migrations // 5

    # C2: Algo 2 ReservedBase-SpotBurst finds interior R* > 0 and beats both F1 and F2
    assert res.algo2_optimal_reserved_gpus > 0
    assert res.algo2_portfolio_cost_per_mtok < res.f1_greedy_cost_per_mtok
    assert res.algo2_savings_vs_f2_pct >= 50.0, (
        f"Expected Algo 2 savings vs F2 >= 50%, got {res.algo2_savings_vs_f2_pct:.2f}%"
    )

    # F1: Greedy spot chasing thrashes (>= 50 migrations) and burns > 50% of bill on egress
    assert res.f1_greedy_migrations >= 50, f"Expected F1 thrashing >= 50, got {res.f1_greedy_migrations}"
    assert res.f1_greedy_egress_share_pct >= 50.0, (
        f"Expected F1 egress share >= 50%, got {res.f1_greedy_egress_share_pct:.2f}%"
    )

    # F2: Static peak reserved burns >= 35% idle GPU-hours
    assert res.f2_static_peak_idle_pct >= 35.0, (
        f"Expected F2 idle >= 35%, got {res.f2_static_peak_idle_pct:.2f}%"
    )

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
                "total_million_tokens": round(res.total_million_tokens, 2),
                "algo1_bellman_cost_per_mtok": round(res.algo1_bellman_cost_per_mtok, 5),
                "algo1_bellman_migrations": res.algo1_bellman_migrations,
                "algo1_online_cost_per_mtok": round(res.algo1_online_cost_per_mtok, 5),
                "algo1_online_migrations": res.algo1_online_migrations,
                "algo2_portfolio_cost_per_mtok": round(res.algo2_portfolio_cost_per_mtok, 5),
                "algo2_optimal_reserved_gpus": res.algo2_optimal_reserved_gpus,
                "f1_greedy_cost_per_mtok": round(res.f1_greedy_cost_per_mtok, 5),
                "f1_greedy_migrations": res.f1_greedy_migrations,
                "f1_greedy_egress_share_pct": round(res.f1_greedy_egress_share_pct, 2),
                "f2_static_peak_cost_per_mtok": round(res.f2_static_peak_cost_per_mtok, 5),
                "f2_static_peak_idle_pct": round(res.f2_static_peak_idle_pct, 2),
                "algo1_savings_vs_f1_pct": round(res.algo1_savings_vs_f1_pct, 2),
                "algo2_savings_vs_f2_pct": round(res.algo2_savings_vs_f2_pct, 2),
                "lean4_verified": bool(lean_bin),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
