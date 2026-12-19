"""Benchmark suite and graveyard falsification sweeps for `online-crc-agent-drift`."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from workload import generate_all_scenarios, generate_stream
from algorithms import (
    PolicyResult,
    run_naive_confidence,
    run_online_acd_crc,
    run_periodic_recal_crc,
    run_static_split_crc,
    solve_kkt_dag_budget,
)


def run_main_matrix(
    alpha: float = 0.05,
    n_queries: int = 5000,
    n_cal: int = 500,
    seed: int = 20261218,
) -> Dict[str, Dict[str, PolicyResult]]:
    """Run all 4 core policies across all 4 drift scenarios."""
    streams = generate_all_scenarios(n_queries=n_queries, seed=seed)
    results: Dict[str, Dict[str, PolicyResult]] = {}

    for scenario, stream in streams.items():
        results[scenario] = {
            "naive_uncalibrated": run_naive_confidence(stream, alpha=alpha, n_cal=n_cal),
            "static_split_crc": run_static_split_crc(stream, alpha=alpha, n_cal=n_cal),
            "periodic_recal_500": run_periodic_recal_crc(stream, alpha=alpha, n_cal=n_cal, recal_period=500),
            "online_acd_crc": run_online_acd_crc(stream, alpha=alpha, n_cal=n_cal),
        }
    return results


def run_graveyard_sweeps(
    alpha: float = 0.05,
    n_queries: int = 5000,
    n_cal: int = 500,
    seed: int = 20261218,
) -> Dict[str, Any]:
    """Probe exact `breaks_at` thresholds for >=3 [NOT PROMISING] failure modes."""
    # G1: Static offline Split-CRC under increasing abrupt drift severity
    g1_rows: List[Dict[str, float]] = []
    for sev in (0.0, 0.15, 0.25, 0.35, 0.50, 0.75, 1.0):
        st = generate_stream("abrupt_shift", n_queries=n_queries, seed=seed, drift_severity=sev)
        res = run_static_split_crc(st, alpha=alpha, n_cal=n_cal)
        g1_rows.append({
            "drift_severity": sev,
            "post_shift_ood_rate": float(np.mean(st.ood_prob_curve[1500:])),
            "post_shift_risk": res.post_shift_risk,
            "empirical_risk": res.empirical_risk,
        })

    # G2: Fixed ultra-small step size eta (no shift reset) on abrupt shift
    abrupt = generate_stream("abrupt_shift", n_queries=n_queries, seed=seed)
    g2_rows: List[Dict[str, float]] = []
    for eta in (0.0005, 0.001, 0.002, 0.005, 0.010, 0.030):
        res = run_online_acd_crc(
            abrupt, alpha=alpha, n_cal=n_cal,
            eta_base=eta, eta_high=eta, use_shift_reset=False,
            name=f"fixed_eta_{eta}",
        )
        g2_rows.append({
            "eta": eta,
            "post_shift_risk": res.post_shift_risk,
            "recovery_time": float(res.recovery_time),
            "peak_window_risk": res.peak_window_risk,
        })

    # G3: Fixed overly large step size eta (no shift reset) on stationary baseline
    stat = generate_stream("stationary", n_queries=n_queries, seed=seed)
    g3_rows: List[Dict[str, float]] = []
    for eta in (0.03, 0.10, 0.20, 0.40, 0.60, 0.80):
        res = run_online_acd_crc(
            stat, alpha=alpha, n_cal=n_cal,
            eta_base=eta, eta_high=eta, use_shift_reset=False,
            name=f"high_eta_{eta}",
        )
        g3_rows.append({
            "eta": eta,
            "empirical_risk": res.empirical_risk,
            "savings_pct": res.savings_vs_frontier_pct,
            "tau_std": res.threshold_std_stationary,
            "cost_per_1k_usd": res.cost_per_1k_usd,
        })

    # G4: Delayed feedback in Online-ACD-CRC on bursty adversarial spikes
    bursty = generate_stream("bursty_spikes", n_queries=n_queries, seed=seed)
    g4_rows: List[Dict[str, float]] = []
    for delay in (0, 25, 50, 100, 150, 250, 400):
        res = run_online_acd_crc(
            bursty, alpha=alpha, n_cal=n_cal,
            feedback_delay=delay, name=f"delay_{delay}",
        )
        g4_rows.append({
            "delay": float(delay),
            "empirical_risk": res.empirical_risk,
            "peak_window_risk": res.peak_window_risk,
            "savings_pct": res.savings_vs_frontier_pct,
        })

    return {
        "static_split_crc_severity": g1_rows,
        "fixed_tiny_eta_abrupt": g2_rows,
        "fixed_high_eta_stationary": g3_rows,
        "delayed_feedback_bursty": g4_rows,
    }


def format_summary_table(results: Dict[str, Dict[str, PolicyResult]]) -> str:
    lines = [
        f"{'Scenario':<15} {'Policy':<20} {'E[R]':>7} {'PostR':>7} {'PeakR':>7} {'$/1K':>7} {'Save%':>7} {'RecT':>6} {'400B%':>6}",
        "-" * 90,
    ]
    for scenario, policies in results.items():
        for pname, r in policies.items():
            lines.append(
                f"{scenario:<15} {pname:<20} {r.empirical_risk:7.4f} {r.post_shift_risk:7.4f} "
                f"{r.peak_window_risk:7.4f} {r.cost_per_1k_usd:7.3f} {r.savings_vs_frontier_pct:6.1f}% "
                f"{r.recovery_time:6d} {100.0 * r.defer_rate_400b:5.1f}%"
            )
        lines.append("-" * 90)
    return "\n".join(lines)


if __name__ == "__main__":
    main_res = run_main_matrix()
    print(format_summary_table(main_res))
    grav = run_graveyard_sweeps()
    print("\n=== GRAVEYARD SWEEPS ===")
    for k, rows in grav.items():
        print(f"\n[{k}]")
        for row in rows:
            print(" ", {rk: round(rv, 5) for rk, rv in row.items()})
    eps, res = solve_kkt_dag_budget(0.05, ood_pressure=0.5)
    print(f"\nKKT alloc (ood_pressure=0.5): eps={np.round(eps, 6).tolist()}, sum={eps.sum():.6f}, kkt_res={res:.2e}")
