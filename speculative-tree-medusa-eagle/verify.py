"""Deterministic verification contract for speculative-tree-medusa-eagle.

Executes all exactness proofs, DP optimality certifications, dynamic-tree regime checks,
and H100/B200 batched roofline assertions in <3 seconds. Exits 0 on PASS.
"""

from __future__ import annotations

import sys
from benchmarks import run_all


def main() -> int:
    res = run_all()

    # 1. Exactness Parity (TVD = 0 & Tree-Attention Parity)
    ex = res["exactness"]
    assert ex["max_tree_attention_err"] < 1e-13, f"Tree attention error too high: {ex['max_tree_attention_err']}"
    assert ex["max_single_step_tvd_stochastic"] < 1e-14, f"Stochastic TVD != 0: {ex['max_single_step_tvd_stochastic']}"
    assert ex["max_single_step_tvd_deterministic"] < 1e-14, f"Deterministic TVD != 0: {ex['max_single_step_tvd_deterministic']}"
    assert ex["multi_step_joint_tvd_h3_v4"] < 1e-14, f"Multi-step joint TVD != 0: {ex['multi_step_joint_tvd_h3_v4']}"
    assert ex["mc_chi2_pval"] > 0.05, f"Monte Carlo chi^2 failed: p={ex['mc_chi2_pval']}"

    # 2. Sequoia Exact DP Optimality & Static Topology Regimes
    st = res["static_and_sequoia"]
    assert st["max_dp_vs_bruteforce_err"] < 1e-14, f"DP != brute-force: {st['max_dp_vs_bruteforce_err']}"
    low64 = st["regimes"]["low_alpha_0.40"][64]
    high64 = st["regimes"]["high_alpha_0.85"][64]
    assert low64["sequoia_dp"] > low64["linear_chain"] * 1.70, "Sequoia must strongly beat linear chain at low alpha"
    assert high64["sequoia_dp"] > high64["medusa_static"] * 1.90, "Sequoia must strongly beat flat Medusa at high alpha"

    # 3. EAGLE-2/3 Context-Aware Dynamic Trees + Uncalibrated Entropy Dead End
    eg = res["eagle_dynamic"]
    bim = eg["bimodal_calibrated"]
    assert bim["eagle_dynamic"]["mean_tokens"] > bim["sequoia_dp"]["mean_tokens"] * 1.10, (
        "EAGLE dynamic must beat static Sequoia DP on bimodal context-switching regime"
    )
    assert bim["eagle_dynamic"]["mean_tokens"] > bim["linear_chain"]["mean_tokens"], (
        "EAGLE dynamic must beat linear chain on bimodal regime"
    )
    uncal = eg["easy_uncalibrated_T2.8"]
    assert uncal["eagle_dynamic"]["mean_root_branching"] > 3.5, "Uncalibrated entropy must trigger over-branching"
    assert uncal["eagle_dynamic"]["mean_tokens"] < uncal["sequoia_dp"]["mean_tokens"] * 0.50, (
        "Uncalibrated entropy must regress severely below calibrated Sequoia DP"
    )

    # 4. Medusa Independent-Head Correlation Loss
    mc = res["medusa_correlation"]["coupling_0.95"]
    assert mc["relative_loss_pct"] > 15.0, f"Expected >15% Medusa correlation loss at c=0.95, got {mc['relative_loss_pct']}"
    assert mc["medusa_depth2_mass"] < mc["eagle_depth2_mass"] * 0.70

    # 5. H100/B200 Batched Roofline & Compute-Wall Crossover
    rf = res["roofline"]
    b_star_h100 = rf["crossovers_B_star"]["H100_FP8_TP4"]
    assert 3.0 < b_star_h100[64] < 5.0, f"Unexpected H100 B*(64): {b_star_h100[64]}"
    assert 14.0 < b_star_h100[16] < 20.0, f"Unexpected H100 B*(16): {b_star_h100[16]}"
    # Dead end: N=64 regresses below 1.0x AR at B=16 (low alpha) and B=32 (mid alpha)
    assert rf["h100_fp8_low_alpha_speedup_matrix"][16][64] < 1.0
    assert rf["h100_fp8_mid_alpha_speedup_matrix"][32][64] < 1.0
    # Sequoia hardware-aware N*(B) stays monotonically non-increasing and > 1.0x
    opt_h100 = rf["h100_fp8_mid_alpha_optimal_N"]
    ns = [opt_h100[b]["N_star"] for b in (1, 4, 16, 32, 64, 128)]
    assert ns == sorted(ns, reverse=True), f"Optimal N*(B) must be non-increasing with B: {ns}"
    assert all(opt_h100[b]["speedup"] > 1.5 for b in (1, 4, 16, 32, 64, 128))

    print(
        f"PASS: speculative-tree-medusa-eagle verified in {res['elapsed_sec']:.2f}s | "
        f"TreeAttn max_err={ex['max_tree_attention_err']:.2e} | "
        f"MultiStep TVD={ex['multi_step_joint_tvd_h3_v4']:.2e} | "
        f"MC chi2 p={ex['mc_chi2_pval']:.4f} | "
        f"DP vs BF err={st['max_dp_vs_bruteforce_err']:.2e} | "
        f"Bimodal EAGLE/Sequoia={bim['eagle_dynamic']['mean_tokens']:.3f}/{bim['sequoia_dp']['mean_tokens']:.3f} | "
        f"H100 N*(B)={ns}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
