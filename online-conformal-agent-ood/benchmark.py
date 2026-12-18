"""Full benchmark suite for online-conformal-agent-ood (Frontier #8).

Evaluates 6 main methods + 4 explicit falsified dead ends across 4 non-stationary
OOD drift streams (T=2000 queries each, deterministic seed=20261218, alpha=0.05).
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import time
import numpy as np

from simulator import STREAM_NAMES, generate_stream
from algorithms import (
    RunResult,
    calibrate_static_split_crc,
    run_discounted_adacrc_kkt,
    run_online_crc_kkt,
    run_static_thresholds,
    run_uncoupled_per_stage_aci,
    solve_kkt_closed_form_beta1,
    solve_kkt_stage_budgets,
)


def run_all_benchmarks(T: int = 2000, alpha: float = 0.05, seed: int = 20261218) -> Dict:
    """Run all 4 non-stationary streams, KKT parity checks, and dead-end falsifications."""
    t0 = time.perf_counter()

    # 1. Offline ID calibration stream (N=500, 5% OOD) for Split-CRC baseline
    cal_stream = generate_stream("abrupt_shift", T=500, seed=seed + 999, fixed_ood_prob=0.05)
    tau_split_ret, tau_split_cache, tau_split_casc = calibrate_static_split_crc(cal_stream, alpha=alpha)

    # 2. KKT solver exactness & Cauchy-Schwarz dominance check
    a_test = np.array([0.120, 1.100, 8.4256], dtype=np.float64)
    eps_cf = solve_kkt_closed_form_beta1(alpha, a_test)
    eps_bis, mu_star, kkt_res = solve_kkt_stage_budgets(alpha, a_test, betas=[1.0, 1.0, 1.0])
    kkt_cf_diff = float(np.max(np.abs(eps_cf - eps_bis)))
    cost_kkt_analytical = float(np.sum(a_test / eps_cf))
    cost_eq_analytical = float(np.sum(a_test / (alpha / 3.0)))
    kkt_analytical_savings_pct = 100.0 * (cost_eq_analytical - cost_kkt_analytical) / cost_eq_analytical

    # 3. Run all 4 non-stationary streams
    stream_results: Dict[str, Dict[str, RunResult]] = {}
    for idx, sname in enumerate(STREAM_NAMES):
        stream = generate_stream(sname, T=T, seed=seed + idx * 101)
        res: Dict[str, RunResult] = {}

        # Novel Algorithm 1: OnlineCRC-KKT-Agent
        res["OnlineCRC-KKT-Agent"] = run_online_crc_kkt(
            stream, alpha=alpha, gamma=0.035, window=120, discount=1.0, use_kkt=True,
            stream_name=sname, label="OnlineCRC-KKT-Agent",
        )
        # Novel Algorithm 2: Discounted-AdaCRC-KKT
        res["Discounted-AdaCRC-KKT"] = run_discounted_adacrc_kkt(
            stream, alpha=alpha, gamma_base=0.030, gamma_max=0.120, window=120,
            stream_name=sname, label="Discounted-AdaCRC-KKT",
        )
        # Baseline 1 / Dead End 1: Static Offline Split-CRC
        res["Split-CRC (Static)"] = run_static_thresholds(
            stream, tau_split_ret, tau_split_cache, tau_split_casc,
            alpha=alpha, stream_name=sname, label="Split-CRC (Static)",
        )
        # Baseline 2: Uncalibrated Cascade (loose SemCache theta=0.78 -> s_cache<0.22, loose ret/casc)
        res["Uncalibrated Cascade"] = run_static_thresholds(
            stream, 0.55, 0.45, 0.55,
            alpha=alpha, stream_name=sname, label="Uncalibrated Cascade",
        )
        # Baseline 3: Naive Constant-Step ACI (No KKT, equal stage split)
        res["Naive ACI (No KKT)"] = run_online_crc_kkt(
            stream, alpha=alpha, gamma=0.035, window=120, discount=1.0, use_kkt=False,
            stream_name=sname, label="Naive ACI (No KKT)",
        )
        # Baseline 4: Always-400B Conservative Fallback
        res["Always-400B Fallback"] = run_static_thresholds(
            stream, 0.0, 0.0, 0.0,
            alpha=alpha, stream_name=sname, label="Always-400B Fallback",
        )

        # Explicit Dead Ends 2, 3, 4
        res["DeadEnd2: Tiny gamma=0.0005"] = run_online_crc_kkt(
            stream, alpha=alpha, gamma=0.0005, window=120, discount=1.0, use_kkt=True,
            stream_name=sname, label="DeadEnd2: Tiny gamma=0.0005",
        )
        res["DeadEnd3: Excessive gamma=0.35"] = run_online_crc_kkt(
            stream, alpha=alpha, gamma=0.35, window=120, discount=1.0, use_kkt=True,
            stream_name=sname, label="DeadEnd3: Excessive gamma=0.35",
        )
        res["DeadEnd4: Uncoupled Per-Stage ACI"] = run_uncoupled_per_stage_aci(
            stream, alpha=alpha, gamma=0.035, window=120,
            stream_name=sname, label="DeadEnd4: Uncoupled Per-Stage ACI",
        )

        stream_results[sname] = res

    elapsed_s = time.perf_counter() - t0
    return {
        "T": T,
        "alpha": alpha,
        "seed": seed,
        "elapsed_s": elapsed_s,
        "split_crc_taus": (tau_split_ret, tau_split_cache, tau_split_casc),
        "kkt_res": kkt_res,
        "kkt_cf_diff": kkt_cf_diff,
        "cost_kkt_analytical": cost_kkt_analytical,
        "cost_eq_analytical": cost_eq_analytical,
        "kkt_analytical_savings_pct": kkt_analytical_savings_pct,
        "stream_results": stream_results,
    }


def print_summary(report: Dict) -> None:
    print(f"Benchmark completed in {report['elapsed_s']:.2f}s (T={report['T']}, alpha={report['alpha']})")
    print(
        f"KKT exactness: res={report['kkt_res']:.2e}, |KKT-CF|={report['kkt_cf_diff']:.2e}, "
        f"analytical cost savings vs equal-split = -{report['kkt_analytical_savings_pct']:.2f}%"
    )
    print(f"Static Split-CRC ID-calibrated taus: {tuple(round(x, 4) for x in report['split_crc_taus'])}")
    print()
    for sname in STREAM_NAMES:
        print(f"=== Stream: {sname} ===")
        print(f"{'Method':<34} | {'Risk':>6} | {'Peak200':>7} | {'$/1K':>7} | {'Osc':>6} | {'400B%':>6}")
        print("-" * 80)
        for mname, r in report["stream_results"][sname].items():
            print(
                f"{mname:<34} | {r.mean_risk:6.4f} | {r.peak_rolling_risk_200:7.4f} | "
                f"{r.mean_cost_per_1k:7.3f} | {r.threshold_oscillation:6.4f} | {100*r.frac_400b:5.1f}%"
            )
        print()


if __name__ == "__main__":
    rep = run_all_benchmarks()
    print_summary(rep)
