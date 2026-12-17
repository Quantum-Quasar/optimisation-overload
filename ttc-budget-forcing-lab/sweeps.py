"""
Pareto Frontier Sweeps & Stress-Test Experiments for Test-Time Compute Allocation.

Runs all 6 core empirical studies deterministically in <4 seconds:
  1. Iso-FLOP & Iso-Latency Frontier across Easy / Medium / Hard / Mixed (50/30/20) workloads
  2. Stress Test A: s1 Budget Forcing Overthinking Cliff (R = 0..8) + exact Markov parity
  3. Stress Test B: Noisy / Uncalibrated PRM Goodhart Reward-Hacking Collapse (sigma sweep)
  4. Stress Test C: Parallel (BoN/Beam) vs. Sequential (s1) Crossover Phase Diagram
  5. Stress Test D: Uniform Fixed-N BoN Compute Waste vs. Compute-Optimal Adaptive Allocation
  6. Stress Test E: MCTS Sequential Rollout Overhead under Latency SLOs (6s / 10s / 20s)
"""

from __future__ import annotations

from typing import Dict, List
import json
import time
import numpy as np

from benchmark import (
    CALIBRATED_PRM,
    DEFAULT_HW,
    DEFAULT_TIERS,
    MIXED_WORKLOAD_WEIGHTS,
    NOISY_HACKING_PRM,
    PRMConfig,
)
from algorithms import (
    SimResult,
    run_bon_suite,
    run_confidence_early_exit_bon,
    run_mcts_search,
    run_prm_beam_search,
    run_s1_budget_forcing,
)
from theory import (
    StrategyPoint,
    goodhart_extreme_value_gap,
    iso_latency_speedup_ratio,
    parallel_vs_sequential_crossover,
    s1_exact_markov_curve,
    s1_overthinking_cliff,
    solve_compute_optimal_allocation,
)


def run_all_sweeps(n_trials: int = 2500, mcts_trials: int = 300, seed: int = 20261218) -> Dict:
    t0 = time.perf_counter()
    hw = DEFAULT_HW
    prm = CALIBRATED_PRM

    # ------------------------------------------------------------------
    # 1. Build per-tier strategy catalog across all methods
    # ------------------------------------------------------------------
    tier_results: Dict[str, List[SimResult]] = {}
    tier_options: Dict[str, List[StrategyPoint]] = {}

    for t_idx, (t_name, tier) in enumerate(DEFAULT_TIERS.items()):
        s_base = seed + t_idx * 1000
        res_list: List[SimResult] = []

        # BoN suite at N = 1, 2, 4, 8, 16, 32
        for n in [1, 2, 4, 8, 16, 32]:
            bon = run_bon_suite(tier, prm, hw, n_samples=n, n_trials=n_trials, seed=s_base + n)
            res_list.append(bon["majority"])
            if n > 1:
                res_list.append(bon["prm_max"])
                res_list.append(bon["prm_weighted"])

        # PRM-Guided Beam Search (KV-shared)
        for (B, M) in [(2, 2), (2, 4), (4, 4), (4, 8), (8, 4)]:
            res_list.append(
                run_prm_beam_search(tier, prm, hw, beam_width=B, branch_factor=M, n_trials=n_trials, seed=s_base + 100 + B * 10 + M)
            )

        # s1 Budget Forcing (R = 1, 2, 3, 4, 6)
        for R in [1, 2, 3, 4, 6]:
            res_list.append(
                run_s1_budget_forcing(tier, hw, n_revisions=R, n_trials=n_trials * 2, seed=s_base + 200 + R)
            )

        # MCTS / Lookahead
        for sims in [12, 24, 48]:
            res_list.append(
                run_mcts_search(tier, prm, hw, n_simulations=sims, max_children=4, rollout_depth=2, n_trials=mcts_trials, seed=s_base + 300 + sims)
            )

        # Confidence-Gated Early-Exit PRM-BoN
        for (n_max, tau) in [(8, -0.50), (16, -0.50), (16, -0.20), (32, -0.50)]:
            res_list.append(
                run_confidence_early_exit_bon(tier, prm, hw, n_max=n_max, conf_threshold=tau, n_trials=n_trials, seed=s_base + 400 + n_max + int(tau * 100))
            )

        tier_results[t_name] = res_list
        tier_options[t_name] = [
            StrategyPoint(t_name, r.method, r.tflops, r.latency_s, r.accuracy)
            for r in res_list
        ]

    # Helper to lookup specific method on a tier
    def _find(t_name: str, method_name: str) -> SimResult:
        for r in tier_results[t_name]:
            if r.method == method_name:
                return r
        raise KeyError(f"{method_name} not found for {t_name}")

    # ------------------------------------------------------------------
    # 2. Mixed Workload (50% Easy / 30% Medium / 20% Hard) Comparison
    # ------------------------------------------------------------------
    def _eval_uniform(method_name: str) -> Dict[str, float]:
        acc = sum(MIXED_WORKLOAD_WEIGHTS[t] * _find(t, method_name).accuracy for t in MIXED_WORKLOAD_WEIGHTS)
        tf = sum(MIXED_WORKLOAD_WEIGHTS[t] * _find(t, method_name).tflops for t in MIXED_WORKLOAD_WEIGHTS)
        lat = max(_find(t, method_name).latency_s for t in MIXED_WORKLOAD_WEIGHTS)
        return {"method": method_name, "accuracy": acc, "tflops": tf, "max_latency_s": lat}

    uniform_methods = [
        "BoN-Majority(N=1)",
        "BoN-Majority(N=4)",
        "BoN-Majority(N=8)",
        "BoN-Majority(N=16)",
        "BoN-Majority(N=32)",
        "BoN-PRM-Weighted(N=8)",
        "BoN-PRM-Weighted(N=16)",
        "BoN-PRM-Weighted(N=32)",
        "PRM-Beam(B=2,M=4)",
        "PRM-Beam(B=4,M=4)",
        "PRM-Beam(B=8,M=4)",
        "s1-BudgetForcing(R=1)",
        "s1-BudgetForcing(R=2)",
        "s1-BudgetForcing(R=3)",
        "s1-BudgetForcing(R=6)",
        "MCTS(sims=24,roll=2)",
        "EarlyExit-PRM-BoN(Nmax=16,tau=-0.50)",
    ]
    uniform_mixed = [_eval_uniform(m) for m in uniform_methods]

    # Compute-optimal adaptive allocation across matched budgets (e.g., BoN-Maj(N=4), BoN-Maj(N=8), BoN-Maj(N=16), BoN-Maj(N=32))
    adaptive_frontier = []
    for ref_name in ["BoN-Majority(N=4)", "BoN-Majority(N=8)", "BoN-Majority(N=16)", "BoN-Majority(N=32)"]:
        ref_cost = _eval_uniform(ref_name)["tflops"]
        pol, opt_acc, opt_tf, opt_lat = solve_compute_optimal_allocation(
            tier_options, MIXED_WORKLOAD_WEIGHTS, budget_tflops=ref_cost, max_latency_s=10.0
        )
        adaptive_frontier.append({
            "ref_budget_name": ref_name,
            "budget_tflops": ref_cost,
            "adaptive_accuracy": opt_acc,
            "adaptive_tflops": opt_tf,
            "adaptive_max_latency_s": opt_lat,
            "policy": {t: pol[t].strategy_name for t in pol},
        })

    # Compute exact FLOP savings of Adaptive vs Uniform BoN-Majority(N=16) and BoN-PRM-Weighted(N=16)
    unif_maj16 = _eval_uniform("BoN-Majority(N=16)")
    unif_prm16 = _eval_uniform("BoN-PRM-Weighted(N=16)")
    # Find minimum budget where adaptive matches or beats Uniform BoN-Majority(N=16)
    min_budget_match_maj16 = None
    for b_tf in np.linspace(60.0, unif_maj16["tflops"], 80):
        pol, acc, tf, lat = solve_compute_optimal_allocation(
            tier_options, MIXED_WORKLOAD_WEIGHTS, budget_tflops=float(b_tf), max_latency_s=10.0
        )
        if acc >= unif_maj16["accuracy"]:
            min_budget_match_maj16 = {
                "target_acc": unif_maj16["accuracy"],
                "uniform_tflops": unif_maj16["tflops"],
                "adaptive_acc": acc,
                "adaptive_tflops": tf,
                "flop_reduction_x": unif_maj16["tflops"] / tf,
                "policy": {t: pol[t].strategy_name for t in pol},
            }
            break

    # Easy-query waste analysis for Uniform BoN-Majority(N=16)
    easy_n1 = _find("easy", "BoN-Majority(N=1)")
    easy_n16 = _find("easy", "BoN-Majority(N=16)")
    easy_ee16 = _find("easy", "EarlyExit-PRM-BoN(Nmax=16,tau=-0.50)")
    # Marginal FLOPs wasted on Easy tier by running N=16 instead of N=1: (F_16 - F_1) / F_16
    easy_waste_pct_n16 = 100.0 * (easy_n16.tflops - easy_n1.tflops) / easy_n16.tflops

    # ------------------------------------------------------------------
    # 3. Stress Test A: s1 Budget Forcing Overthinking Cliff (R = 0..8)
    # ------------------------------------------------------------------
    s1_cliff_report = {}
    for t_name, tier in DEFAULT_TIERS.items():
        exact_curve = s1_exact_markov_curve(tier, max_revisions=8)
        cliff = s1_overthinking_cliff(tier, max_revisions=8)
        mc_curve = []
        for R in range(9):
            sim = run_s1_budget_forcing(tier, hw, n_revisions=R, n_trials=6000, seed=seed + 5000 + R)
            mc_curve.append(sim.accuracy)
        max_abs_diff = float(np.max(np.abs(exact_curve - np.array(mc_curve))))
        s1_cliff_report[t_name] = {
            "exact_curve": [round(float(x), 5) for x in exact_curve],
            "mc_curve": [round(float(x), 5) for x in mc_curve],
            "max_mc_vs_exact_err": max_abs_diff,
            **cliff,
        }

    # ------------------------------------------------------------------
    # 4. Stress Test B: Noisy / Uncalibrated PRM Reward-Hacking Collapse
    # ------------------------------------------------------------------
    prm_noise_sweep = []
    med_tier = DEFAULT_TIERS["medium"]
    for sigma in [0.4, 0.85, 1.4, 2.0, 2.6]:
        # Mild-to-severe reward hacking as PRM becomes noisier / uncalibrated
        hack_bias = 0.0 if sigma <= 0.85 else (sigma - 0.85) * 1.8
        p_cfg = PRMConfig(mu_signal=1.0, sigma_prm=sigma, hack_bias=hack_bias, hack_prob=0.35, aggregation="min")
        bon16 = run_bon_suite(med_tier, p_cfg, hw, n_samples=16, n_trials=2500, seed=seed + 7000 + int(sigma * 100))
        beam4x4 = run_prm_beam_search(med_tier, p_cfg, hw, beam_width=4, branch_factor=4, n_trials=2500, seed=seed + 7100 + int(sigma * 100))
        gap = goodhart_extreme_value_gap(n_wrong=10, mu_signal=1.0, sigma_prm=sigma, hack_bias=hack_bias, hack_prob=0.35)
        prm_noise_sweep.append({
            "sigma_prm": sigma,
            "hack_bias": round(hack_bias, 3),
            "analytical_auc": round(p_cfg.analytical_step_auc, 4),
            "goodhart_gap": round(gap, 4),
            "maj16_acc": round(bon16["majority"].accuracy, 4),
            "prm_max16_acc": round(bon16["prm_max"].accuracy, 4),
            "prm_wt16_acc": round(bon16["prm_weighted"].accuracy, 4),
            "beam4x4_acc": round(beam4x4.accuracy, 4),
            "beam_vs_maj_delta": round(beam4x4.accuracy - bon16["majority"].accuracy, 4),
            "prm_max_vs_maj_delta": round(bon16["prm_max"].accuracy - bon16["majority"].accuracy, 4),
        })

    # Also test exact NOISY_HACKING_PRM preset on Medium tier
    noisy_bon16 = run_bon_suite(med_tier, NOISY_HACKING_PRM, hw, n_samples=16, n_trials=3000, seed=seed + 7900)
    noisy_beam4x4 = run_prm_beam_search(med_tier, NOISY_HACKING_PRM, hw, beam_width=4, branch_factor=4, n_trials=3000, seed=seed + 7901)

    # ------------------------------------------------------------------
    # 5. Stress Test C: Parallel vs. Sequential Crossover Phase Diagram
    # ------------------------------------------------------------------
    crossover_grid = []
    for p0 in [0.05, 0.15, 0.40, 0.80]:
        for sigma in [0.6, 1.2, 2.4]:
            cx = parallel_vs_sequential_crossover(p0=p0, n_parallel=8, prm_sigma=sigma, mu_signal=1.0, beta_doubt=0.04)
            crossover_grid.append({k: round(float(v), 4) for k, v in cx.items()})

    latency_cmp = iso_latency_speedup_ratio(hw, prompt_tokens=256, base_tokens=576, n_parallel=8, n_revisions=3, rev_tokens=192)

    # ------------------------------------------------------------------
    # 6. Stress Test E: MCTS Sequential Rollout Overhead vs. Beam/BoN
    # ------------------------------------------------------------------
    hard_beam4x4 = _find("hard", "PRM-Beam(B=4,M=4)")
    hard_mcts24 = _find("hard", "MCTS(sims=24,roll=2)")
    hard_mcts48 = _find("hard", "MCTS(sims=48,roll=2)")
    hard_maj16 = _find("hard", "BoN-Majority(N=16)")
    hard_prm_wt16 = _find("hard", "BoN-PRM-Weighted(N=16)")
    hard_s1_r3 = _find("hard", "s1-BudgetForcing(R=3)")

    elapsed = time.perf_counter() - t0
    return {
        "runtime_s": round(elapsed, 3),
        "hardware": {
            "name": hw.name,
            "batch_ridge_point": round(hw.batch_ridge_point, 2),
        },
        "prm_calibrated_auc": round(prm.analytical_step_auc, 4),
        "uniform_mixed": uniform_mixed,
        "adaptive_frontier": adaptive_frontier,
        "min_budget_match_maj16": min_budget_match_maj16,
        "easy_waste_n16_pct": round(easy_waste_pct_n16, 2),
        "easy_early_exit_rate": round(float(easy_ee16.extra["early_exit_rate"]), 4),
        "easy_early_exit_avg_n": round(float(easy_ee16.extra["avg_n"]), 2),
        "s1_cliff": s1_cliff_report,
        "prm_noise_sweep": prm_noise_sweep,
        "noisy_hacking_preset_medium": {
            "maj16_acc": round(noisy_bon16["majority"].accuracy, 4),
            "prm_max16_acc": round(noisy_bon16["prm_max"].accuracy, 4),
            "prm_wt16_acc": round(noisy_bon16["prm_weighted"].accuracy, 4),
            "beam4x4_acc": round(noisy_beam4x4.accuracy, 4),
            "beam_vs_maj_delta": round(noisy_beam4x4.accuracy - noisy_bon16["majority"].accuracy, 4),
        },
        "crossover_grid": crossover_grid,
        "iso_latency_parallel_vs_s1": {k: round(float(v), 4) for k, v in latency_cmp.items()},
        "hard_tier_head_to_head": {
            "maj16": {"acc": round(hard_maj16.accuracy, 4), "tflops": round(hard_maj16.tflops, 2), "lat_s": round(hard_maj16.latency_s, 3)},
            "prm_wt16": {"acc": round(hard_prm_wt16.accuracy, 4), "tflops": round(hard_prm_wt16.tflops, 2), "lat_s": round(hard_prm_wt16.latency_s, 3)},
            "beam4x4": {"acc": round(hard_beam4x4.accuracy, 4), "tflops": round(hard_beam4x4.tflops, 2), "lat_s": round(hard_beam4x4.latency_s, 3), "kv_savings_x": round(hard_beam4x4.kv_savings_ratio, 3)},
            "s1_r3": {"acc": round(hard_s1_r3.accuracy, 4), "tflops": round(hard_s1_r3.tflops, 2), "lat_s": round(hard_s1_r3.latency_s, 3)},
            "mcts24": {"acc": round(hard_mcts24.accuracy, 4), "tflops": round(hard_mcts24.tflops, 2), "lat_s": round(hard_mcts24.latency_s, 3)},
            "mcts48": {"acc": round(hard_mcts48.accuracy, 4), "tflops": round(hard_mcts48.tflops, 2), "lat_s": round(hard_mcts48.latency_s, 3)},
        },
    }


def main() -> None:
    report = run_all_sweeps()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
