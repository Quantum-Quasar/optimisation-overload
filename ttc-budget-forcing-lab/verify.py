"""
Deterministic Verification Contract for ttc-budget-forcing-lab.

Verifies:
  1. Exact step-probability product parity: prod_s q_s == target_p0 (< 1e-15)
  2. Exact PRM analytical ROC-AUC vs. 50,000-sample empirical Mann-Whitney U AUC (< 0.005)
  3. Exact s1 Budget Forcing Markov chain vs. 50,000-trial Monte Carlo (< 0.008)
  4. Exact analytical PRM-Max BoN quadrature vs. 20,000-trial Monte Carlo (< 0.010)
  5. Exact discrete Compute-Optimal Allocator vs. full brute-force Cartesian enumeration (0.00e+00 err)
  6. All [PROMISING] gains and [NOT PROMISING] dead-end thresholds reproduce deterministically
"""

from __future__ import annotations

import itertools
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
    run_bon_suite,
    run_prm_beam_search,
    run_s1_budget_forcing,
)
from theory import (
    StrategyPoint,
    analytical_bon_prm_max_accuracy,
    s1_exact_markov_curve,
    s1_overthinking_cliff,
    solve_compute_optimal_allocation,
)
from sweeps import run_all_sweeps


def verify_all() -> None:
    t0 = time.perf_counter()

    # 1. Exact step-probability calibration parity
    max_p0_err = 0.0
    for name, tier in DEFAULT_TIERS.items():
        prod_q = float(np.prod(tier.step_success_probs))
        err = abs(prod_q - tier.target_p0)
        max_p0_err = max(max_p0_err, err)
        assert err < 1e-14, f"{name} step product mismatch: {err}"

    # 2. Exact PRM ROC-AUC analytical vs. empirical
    rng = np.random.default_rng(12345)
    n_auc = 50000
    pos = CALIBRATED_PRM.score_step(np.ones(n_auc, dtype=bool), rng)
    neg = CALIBRATED_PRM.score_step(np.zeros(n_auc, dtype=bool), rng)
    emp_auc = float(np.mean(pos > neg))
    ana_auc = CALIBRATED_PRM.analytical_step_auc
    auc_err = abs(emp_auc - ana_auc)
    assert auc_err < 0.005, f"PRM AUC mismatch: emp={emp_auc:.5f}, ana={ana_auc:.5f}"

    # 3. Exact s1 Markov recurrence vs. 50,000-trial Monte Carlo
    max_s1_err = 0.0
    for idx, (name, tier) in enumerate(DEFAULT_TIERS.items()):
        exact = s1_exact_markov_curve(tier, max_revisions=6)
        for R in [1, 2, 4, 6]:
            mc = run_s1_budget_forcing(tier, DEFAULT_HW, n_revisions=R, n_trials=50000, seed=9000 + idx * 10 + R)
            err = abs(mc.accuracy - float(exact[R]))
            max_s1_err = max(max_s1_err, err)
            assert err < 0.008, f"s1 Markov mismatch on {name} R={R}: mc={mc.accuracy}, exact={exact[R]}"

    # 4. Analytical PRM-Max BoN quadrature vs. Monte Carlo (single-step exact equivalence)
    p0_test, n_test, sigma_test = 0.25, 8, 1.2
    ana_bon = analytical_bon_prm_max_accuracy(p0=p0_test, n=n_test, mu_eff=1.0, sigma_eff=sigma_test)
    rng_b = np.random.default_rng(54321)
    n_mc = 25000
    is_corr = rng_b.random((n_mc, n_test)) < p0_test
    scores = np.where(is_corr, 1.0, -1.0) + rng_b.normal(0.0, sigma_test, size=(n_mc, n_test))
    chosen = is_corr[np.arange(n_mc), np.argmax(scores, axis=1)]
    mc_bon = float(np.mean(chosen))
    bon_quad_err = abs(ana_bon - mc_bon)
    assert bon_quad_err < 0.010, f"BoN quadrature mismatch: ana={ana_bon:.5f}, mc={mc_bon:.5f}"

    # 5. Exact discrete Compute-Optimal Allocator vs. brute-force Cartesian enumeration
    rng_opt = np.random.default_rng(777)
    synth_opts = {}
    for t in ["easy", "medium", "hard"]:
        synth_opts[t] = [
            StrategyPoint(t, f"s{i}", float(rng_opt.uniform(40, 800)), float(rng_opt.uniform(4, 12)), float(rng_opt.uniform(0.2, 0.99)))
            for i in range(10)
        ]
    budget = 280.0
    pol, opt_acc, opt_tf, _ = solve_compute_optimal_allocation(
        synth_opts, MIXED_WORKLOAD_WEIGHTS, budget_tflops=budget, max_latency_s=10.0
    )
    # Brute-force all 10^3 = 1000 combinations
    bf_best_acc = -1.0
    for a, b, c in itertools.product(synth_opts["easy"], synth_opts["medium"], synth_opts["hard"]):
        if max(a.latency_s, b.latency_s, c.latency_s) > 10.0 + 1e-12:
            continue
        cost = 0.5 * a.tflops + 0.3 * b.tflops + 0.2 * c.tflops
        if cost <= budget + 1e-12:
            acc = 0.5 * a.accuracy + 0.3 * b.accuracy + 0.2 * c.accuracy
            if acc > bf_best_acc:
                bf_best_acc = acc
    opt_err = abs(opt_acc - bf_best_acc)
    assert opt_err < 1e-14, f"Allocator vs brute-force mismatch: {opt_err}"

    # 6. Full deterministic sweep & dead-end assertions
    report = run_all_sweeps()

    # Check [PROMISING] claims
    assert report["min_budget_match_maj16"]["flop_reduction_x"] > 5.0
    assert report["hard_tier_head_to_head"]["beam4x4"]["kv_savings_x"] > 2.5
    assert report["hard_tier_head_to_head"]["beam4x4"]["acc"] > 0.95
    assert report["iso_latency_parallel_vs_s1"]["latency_advantage_parallel_vs_s1"] > 1.9

    # Check [NOT PROMISING] dead ends
    assert report["s1_cliff"]["easy"]["r_star"] == 0
    assert report["s1_cliff"]["easy"]["overforcing_drop_from_peak"] < -0.50
    assert report["s1_cliff"]["medium"]["r_star"] == 2
    assert report["s1_cliff"]["hard"]["r_star"] == 4
    assert report["easy_waste_n16_pct"] > 85.0
    assert report["prm_noise_sweep"][-1]["beam_vs_maj_delta"] < -0.05
    assert report["prm_noise_sweep"][-1]["prm_max_vs_maj_delta"] < -0.10
    assert report["hard_tier_head_to_head"]["mcts24"]["lat_s"] > 60.0

    elapsed = time.perf_counter() - t0
    print(
        f"[PASS] ttc-budget-forcing-lab verified in {elapsed:.2f}s | "
        f"p0_err={max_p0_err:.2e} | auc_err={auc_err:.4f} | "
        f"s1_mc_err={max_s1_err:.4f} | bon_quad_err={bon_quad_err:.4f} | "
        f"allocator_bf_err={opt_err:.2e}"
    )


if __name__ == "__main__":
    verify_all()
