"""Benchmark runner for `vla-robotics-realtime-control` (Wave 20 — 7-Loop Extension 3/7)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulator import SCENARIOS, run_horizon_starvation_ablation, simulate_method

METHODS = [
    "async_rtc_flow_vla",
    "async_rtc_prefix_only",
    "sync_vlm_7b",
    "open_loop_chunk_k64",
    "async_uncompensated",
    "async_hard_switch",
    "naive_ema_unaligned",
]


def run_all_benchmarks(seed: int = 2026) -> Dict[str, Dict[str, Dict[str, float]]]:
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for s_idx, (sc_name, cfg) in enumerate(SCENARIOS.items()):
        results[sc_name] = {}
        for m in METHODS:
            results[sc_name][m] = simulate_method(cfg, method=m, seed=seed + s_idx * 17)
    return results


def print_summary(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    for sc_name, methods in results.items():
        print(f"\n=== Scenario: {sc_name} ===")
        header = (
            f"{'Method':<24} {'Miss%':>6} {'p95ms':>7} {'RMSE':>7} "
            f"{'DistPk':>7} {'RecMs':>6} {'PkTR':>7} {'JrkV':>5} {'Fmax':>6} {'Starv':>5} {'Pass':>5}"
        )
        print(header)
        print("-" * len(header))
        for m, r in methods.items():
            print(
                f"{m:<24} {r['deadline_miss_rate_pct']:>6.1f} {r['p95_tick_latency_ms']:>7.2f} "
                f"{r['tracking_rmse_rad']:>7.4f} {r['peak_disturbance_err_rad']:>7.4f} "
                f"{r['disturbance_recovery_ms']:>6.1f} {r['peak_torque_rate_nms']:>7.1f} "
                f"{r['jerk_limit_violations']:>5d} {r['peak_contact_force_n']:>6.1f} "
                f"{r['buffer_starvation_ticks']:>5d} {str(r['stability_pass']):>5}"
            )

    ablation = run_horizon_starvation_ablation(seed=2026)
    print("\n=== Horizon Latency-Hiding Ablation (200 Hz, L_max=120 ms => d_max=24, P_slow=20, W=8) ===")
    for k, r in ablation.items():
        print(
            f"{k:<8} starvation_ticks={r['buffer_starvation_ticks']:<4d} "
            f"RMSE={r['tracking_rmse_rad']:.4f}  Fmax={r['peak_contact_force_n']:.1f} N"
        )


if __name__ == "__main__":
    res = run_all_benchmarks(seed=2026)
    print_summary(res)
    if "--json" in sys.argv:
        print(json.dumps(res, indent=2))
