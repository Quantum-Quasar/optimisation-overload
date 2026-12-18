"""Deterministic benchmark sweep for `speculative-kv-compress-coopt/`.

Evaluates:
  1. Exact FP64 distribution parity (TVD < 1e-15), multi-step joint TVD, and 50K MC chi2.
  2. TVD and Pinsker acceptance-rate lower bounds across L in [8K, 128K], r in [0.10, 1.0].
  3. Throughput (tokens/s), HBM bandwidth reduction, and HBM capacity across B in [1, 64], L in [8K, 128K]
     for `ExactSync-SpecKV + BitPlane-DualView KV` vs strong baselines & all 4 dead ends.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Ensure local imports work whether invoked from repo root or lab dir
LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from algorithms import (
    B200_SXM_TP2,
    RUBIN_2027_TP2,
    ExactSyncSpecKVController,
    ModelPairProfile,
    compute_hbm_footprint_gb,
    evaluate_strategy,
)
from core_exactness import (
    evaluate_compression_point,
    mc_rejection_chi2_test,
    multi_step_joint_tvd,
    simulate_long_context_distributions,
    softmax_fp64,
)


def run_exactness_and_bounds_suite() -> Dict[str, Any]:
    """Run exactness parity, multi-step joint TVD, 50K MC chi2, and TVD/Pinsker bound sweep."""
    contexts = [8192, 32768, 65536, 131072]
    configs = [
        ("standard", 1.00, 8),
        ("standard", 0.50, 4),
        ("standard", 0.25, 4),
        ("standard", 0.10, 2),
        ("niah", 1.00, 8),
        ("niah", 0.50, 4),
        ("niah", 0.25, 4),
        ("niah", 0.10, 2),
    ]

    max_asym_tvd = 0.0
    max_lossy_niah_tvd = 0.0
    min_lossy_niah_tvd = 1.0
    tvd_bound_violations = 0
    pinsker_bound_violations = 0
    rows = []

    for L in contexts:
        for workload, r, bits in configs:
            pt = evaluate_compression_point(
                context_len=L,
                workload=workload,
                draft_budget_r=r,
                draft_bits=bits,
                n_trials=8,
                base_seed=100,
            )
            max_asym_tvd = max(max_asym_tvd, pt.asymmetric_out_tvd)
            if workload == "niah":
                max_lossy_niah_tvd = max(max_lossy_niah_tvd, pt.lossy_target_tvd)
                min_lossy_niah_tvd = min(min_lossy_niah_tvd, pt.lossy_target_tvd)
            if pt.alpha_compressed + 1e-12 < pt.tvd_lower_bound:
                tvd_bound_violations += 1
            if pt.alpha_compressed + 1e-12 < pt.pinsker_lower_bound:
                pinsker_bound_violations += 1
            rows.append(pt.__dict__)

    # Multi-step H=3, V=4 joint TVD with aggressively compressed draft
    rng = np.random.default_rng(2026)
    p_init = softmax_fp64(rng.normal(0.0, 1.2, size=4))
    q_init = softmax_fp64(rng.normal(0.0, 1.5, size=4))
    p_trans = np.array([softmax_fp64(rng.normal(0.0, 1.2, size=4)) for _ in range(4)])
    q_trans = np.array([softmax_fp64(rng.normal(0.0, 1.5, size=4)) for _ in range(4)])
    joint_tvd_h3_v4 = multi_step_joint_tvd(p_trans, q_trans, p_init, q_init, horizon=3)

    # 50K Monte Carlo chi2 test at L=128K, NIAH, r=0.25, 4-bit draft
    p_tgt, _, _, q_r, _ = simulate_long_context_distributions(
        context_len=131072, workload="niah", draft_budget_r=0.25, draft_bits=4, vocab_size=16, seed=42
    )
    chi2_stat, chi2_pval, emp_tvd = mc_rejection_chi2_test(p_tgt, q_r, n_samples=50_000, seed=42)

    return {
        "max_asymmetric_out_tvd": max_asym_tvd,
        "joint_tvd_h3_v4": joint_tvd_h3_v4,
        "mc_50k_chi2_stat": chi2_stat,
        "mc_50k_chi2_pval": chi2_pval,
        "mc_50k_emp_tvd": emp_tvd,
        "lossy_niah_tvd_min": min_lossy_niah_tvd,
        "lossy_niah_tvd_max": max_lossy_niah_tvd,
        "tvd_bound_violations": tvd_bound_violations,
        "pinsker_bound_violations": pinsker_bound_violations,
        "rows": rows,
    }


def run_roofline_coopt_sweep() -> Dict[str, Any]:
    """Sweep B in {1, 8, 32, 64} and L in {8K, 32K, 64K, 128K} on Rubin-2027-HBM4 (TP=2)."""
    hw = RUBIN_2027_TP2
    model = ModelPairProfile()
    controller = ExactSyncSpecKVController(hw=hw, model=model)

    batches = [1, 8, 32, 64]
    contexts = [8192, 32768, 65536, 131072]

    sweep_standard = []
    sweep_niah = []

    for workload, bucket in [("standard", sweep_standard), ("niah", sweep_niah)]:
        for L in contexts:
            for B in batches:
                ar = evaluate_strategy(
                    "Autoregressive-Exact", B, L, 0, 1.0, 8, hw, model, workload=workload,
                    zero_copy_dualview=True, prefix_sharing=True
                )
                uncomp = evaluate_strategy(
                    "SpecDecode-Uncompressed", B, L, 5, 1.0, 8, hw, model, workload=workload,
                    zero_copy_dualview=False, prefix_sharing=True
                )
                coopt = controller.select_optimal(B, L, workload=workload)
                # Dead End 2: Over-aggressive 10% 2-bit draft KV (gamma=5)
                de2 = evaluate_strategy(
                    "DeadEnd2-10pct-2bit-Draft", B, L, 5, 0.10, 2, hw, model, workload=workload,
                    zero_copy_dualview=True, prefix_sharing=True
                )
                # Dead End 3: Duplicated draft + target KV without prefix sharing
                de3_mem_noshare = compute_hbm_footprint_gb(
                    B, L, model, shared_prefix_frac=0.70, zero_copy_dualview=False, prefix_sharing=False
                )
                de3_mem_share = compute_hbm_footprint_gb(
                    B, L, model, shared_prefix_frac=0.70, zero_copy_dualview=False, prefix_sharing=True
                )
                # Dead End 4: Static gamma=8
                de4 = evaluate_strategy(
                    "DeadEnd4-Fixed-Gamma8", B, L, 8, 1.00, 8, hw, model, workload=workload,
                    zero_copy_dualview=False, prefix_sharing=True
                )
                bucket.append({
                    "B": B,
                    "L": L,
                    "ar_tps": ar.tps,
                    "uncomp_tps": uncomp.tps,
                    "uncomp_speedup": uncomp.speedup_vs_ar,
                    "uncomp_fits": uncomp.fits_hbm,
                    "uncomp_hbm_gb": uncomp.hbm_footprint_gb,
                    "coopt_gamma": coopt.gamma,
                    "coopt_r": coopt.draft_budget_r,
                    "coopt_bits": coopt.draft_bits,
                    "coopt_alpha": coopt.alpha,
                    "coopt_tps": coopt.tps,
                    "coopt_speedup": coopt.speedup_vs_ar,
                    "coopt_vs_uncomp_pct": (coopt.tps / uncomp.tps - 1.0) * 100.0,
                    "coopt_bw_red_pct": coopt.hbm_bw_reduction_pct,
                    "coopt_hbm_gb": coopt.hbm_footprint_gb,
                    "coopt_fits": coopt.fits_hbm,
                    "de2_alpha": de2.alpha,
                    "de2_speedup": de2.speedup_vs_ar,
                    "de3_noshare_hbm_gb": de3_mem_noshare["total_gb"],
                    "de3_share_hbm_gb": de3_mem_share["total_gb"],
                    "de4_speedup": de4.speedup_vs_ar,
                    "de4_vs_coopt_pct": (de4.tps / coopt.tps - 1.0) * 100.0,
                })

    # Also check B200-SXM (TP=2) at B=32, L=64K for cross-silicon check
    b200_ctrl = ExactSyncSpecKVController(hw=B200_SXM_TP2, model=model)
    b200_b32_l64k = b200_ctrl.select_optimal(32, 65536, workload="standard")
    b200_de3_mem = compute_hbm_footprint_gb(
        32, 65536, model, shared_prefix_frac=0.70, zero_copy_dualview=False, prefix_sharing=True
    )

    return {
        "hardware": hw.name,
        "hbm_capacity_gb": hw.hbm_capacity_gb,
        "standard": sweep_standard,
        "niah": sweep_niah,
        "b200_b32_l64k_coopt_speedup": b200_b32_l64k.speedup_vs_ar,
        "b200_b32_l64k_coopt_hbm_gb": b200_b32_l64k.hbm_footprint_gb,
        "b200_b32_l64k_de3_hbm_gb": b200_de3_mem["total_gb"],
    }


def main() -> None:
    ex = run_exactness_and_bounds_suite()
    rf = run_roofline_coopt_sweep()

    print("=== Exactness & Bounds Summary ===")
    print(f"Max asymmetric out TVD (all L, r, bits): {ex['max_asymmetric_out_tvd']:.3e}")
    print(f"Multi-step joint TVD (H=3, V=4):         {ex['joint_tvd_h3_v4']:.3e}")
    print(f"50K MC chi2 = {ex['mc_50k_chi2_stat']:.4f}, p = {ex['mc_50k_chi2_pval']:.4f}, emp TVD = {ex['mc_50k_emp_tvd']:.5f}")
    print(f"Dead End 1 (Lossy H2O target verify on NIAH) TVD range: [{ex['lossy_niah_tvd_min']:.4f}, {ex['lossy_niah_tvd_max']:.4f}]")
    print(f"TVD bound violations: {ex['tvd_bound_violations']}, Pinsker bound violations: {ex['pinsker_bound_violations']}")

    print("\n=== Rubin-2027-HBM4 (TP=2, 576 GB) Standard Workload ===")
    print(f"{'L':>6} {'B':>3} | {'g*':>2} {'r*':>4} {'b*':>2} {'alpha':>5} | {'CoOpt xAR':>9} {'Uncomp xAR':>10} {'vsUncomp':>8} {'BW-Red%':>7} | {'CoOpt GB':>8} {'DE3 GB':>8} | {'DE2 xAR':>7} {'DE4 xAR':>7}")
    for r in rf["standard"]:
        print(
            f"{r['L']:6d} {r['B']:3d} | {r['coopt_gamma']:2d} {r['coopt_r']:4.2f} {r['coopt_bits']:2d} {r['coopt_alpha']:5.3f} | "
            f"{r['coopt_speedup']:8.3f}x {r['uncomp_speedup']:9.3f}x {r['coopt_vs_uncomp_pct']:+7.2f}% {r['coopt_bw_red_pct']:6.2f}% | "
            f"{r['coopt_hbm_gb']:8.1f} {r['de3_share_hbm_gb']:8.1f} | {r['de2_speedup']:6.3f}x {r['de4_speedup']:6.3f}x"
        )

    print("\n=== Rubin-2027-HBM4 (TP=2, 576 GB) NIAH Workload ===")
    for r in rf["niah"]:
        if r["L"] in (32768, 131072):
            print(
                f"{r['L']:6d} {r['B']:3d} | g*={r['coopt_gamma']} r*={r['coopt_r']:.2f} b*={r['coopt_bits']} "
                f"alpha={r['coopt_alpha']:.3f} | CoOpt={r['coopt_speedup']:.3f}x | "
                f"DE2(10%-2b) alpha={r['de2_alpha']:.3f} {r['de2_speedup']:.3f}x | DE4(g=8) {r['de4_speedup']:.3f}x ({r['de4_vs_coopt_pct']:+.1f}%)"
            )

    print(f"\nB200-SXM (TP=2, 384 GB) B=32, L=64K: CoOpt={rf['b200_b32_l64k_coopt_speedup']:.3f}x "
          f"({rf['b200_b32_l64k_coopt_hbm_gb']:.1f} GB <= 384 GB) vs DE3={rf['b200_b32_l64k_de3_hbm_gb']:.1f} GB")


if __name__ == "__main__":
    main()
