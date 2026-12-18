"""Deterministic benchmark suite for `causal-speculative-verification-tree/`.

Runs:
1. Exact Tree-Attention Mask parity vs naive flat causal mask failure.
2. Exact Multi-Branch Tree Rejection Sampling TVD (<1e-15) + multi-step joint TVD
   + 50K Monte Carlo chi2 test vs naive no-residual verification failure.
3. Exact O(N log N) `EntropyMorph` max-heap optimizer vs O(N^2 K) Sequoia DP parity.
4. Exact chain vs star entropy-crossover sweep (p_2 vs p_1^2).
5. End-to-end mixed code/math/prose stream sweep across B in {1, 2, 4, 8, 16, 32}
   on H100-SXM5 (TP=4) and B200-SXM (TP=2), comparing novel methods against all
   strong baselines and all 4 falsified dead ends.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np

from entropy_morph import (
    B200_SXM,
    H100_SXM5,
    LLAMA3_70B,
    morph_optimal_tree_fixed_budget,
    sequoia_dp_reference,
)
from multi_draft_bandit import (
    REGIMES,
    StreamEvalResult,
    build_mixed_stream,
    evaluate_policy_on_stream,
)
from tree_verification import (
    compute_multi_step_joint_tvd,
    exact_multibranch_single_step_marginal,
    make_chain_tree,
    make_star_tree,
    make_static_wide_tree,
    naive_greedy_no_residual_marginal,
    sample_exact_tree_step_mc,
    verify_tree_attention_parity,
)


def run_all_benchmarks() -> Dict[str, object]:
    # 1. Tree-attention parity
    wide_tree = make_static_wide_tree(n_nodes=16, max_depth=3, branch_factor=4)
    attn_parity = verify_tree_attention_parity(wide_tree, prefix_len=32, d_head=64, seed=42)

    # 2. Exact tree rejection sampling TVD + multi-step joint TVD + MC chi2
    rng = np.random.default_rng(123)
    max_single_tvd = 0.0
    max_naive_no_res_tvd = 0.0
    for k_br in (1, 2, 4, 8):
        for _ in range(25):
            p = rng.dirichlet(np.ones(16) * 0.7)
            q = rng.dirichlet(np.ones(16) * 0.7)
            out_exact, _ = exact_multibranch_single_step_marginal(p, q, k_branches=k_br)
            tvd_exact = float(0.5 * np.sum(np.abs(out_exact - p)))
            max_single_tvd = max(max_single_tvd, tvd_exact)

            out_naive = naive_greedy_no_residual_marginal(p, q, k_branches=k_br)
            tvd_naive = float(0.5 * np.sum(np.abs(out_naive - p)))
            max_naive_no_res_tvd = max(max_naive_no_res_tvd, tvd_naive)

    # Multi-step H=3, V=4 joint TVD
    p_trans = rng.dirichlet(np.ones(4) * 0.8, size=4)
    q_trans = rng.dirichlet(np.ones(4) * 0.8, size=4)
    joint_tvd = compute_multi_step_joint_tvd(p_trans, q_trans, horizon=3, k_branches=3)

    # 50K Monte Carlo chi2 test
    p_mc = np.array([0.32, 0.22, 0.16, 0.12, 0.08, 0.05, 0.03, 0.02], dtype=np.float64)
    q_mc = np.array([0.18, 0.25, 0.20, 0.10, 0.12, 0.07, 0.05, 0.03], dtype=np.float64)
    _, chi2_stat, chi2_pval = sample_exact_tree_step_mc(p_mc, q_mc, k_branches=3, n_samples=50000, seed=42)

    # 3. O(N log N) morpher vs O(N^2 K) Sequoia DP parity
    dp_max_err = 0.0
    for reg_name in ("code_boilerplate", "code_branching", "math_proof_branch", "prose_creative"):
        probs = REGIMES[reg_name].head_probs[REGIMES[reg_name].domain]
        for budget in (4, 8, 16):
            for max_d in (2, 4, 8):
                _, fast_val = morph_optimal_tree_fixed_budget(probs, budget=budget, max_depth=max_d)
                dp_val = sequoia_dp_reference(probs, budget=budget, max_depth=max_d)
                dp_max_err = max(dp_max_err, abs(fast_val - dp_val))

    # 4. Exact chain vs star crossover verification (N=3)
    chain3 = make_chain_tree(3)
    star3 = make_star_tree(3)
    p_low = REGIMES["code_boilerplate"].head_probs["code"]     # p1=0.96, p2=0.025 -> p1^2=0.9216 >> p2
    p_high = REGIMES["math_proof_branch"].head_probs["math"]   # p1=0.45, p2=0.28  -> p2=0.28 > p1^2=0.2025
    crossover = {
        "low_entropy_chain3": chain3.expected_accepted_tokens(p_low),
        "low_entropy_star3": star3.expected_accepted_tokens(p_low),
        "high_entropy_chain3": chain3.expected_accepted_tokens(p_high),
        "high_entropy_star3": star3.expected_accepted_tokens(p_high),
    }

    # 5. Mixed-stream evaluation across B in {1, 2, 4, 8, 16, 32} on H100-SXM5 (TP=4)
    stream = build_mixed_stream(n_steps=360, segment_len=30)
    policies = [
        "autoregressive",
        "static_sequoia_general",
        "static_wide_dead_end",
        "static_deep_chain_dead_end",
        "parallel_all_m_dead_end",
        "entropy_morph_single_general",
        "entropy_morph_spec_bandit",
        "oracle_upper_bound",
    ]
    batch_sizes = [1, 2, 4, 8, 16, 32]
    h100_results: Dict[int, Dict[str, StreamEvalResult]] = {}
    for b in batch_sizes:
        h100_results[b] = {}
        for pol in policies:
            h100_results[b][pol] = evaluate_policy_on_stream(
                pol, stream, hw=H100_SXM5, model=LLAMA3_70B, batch_size=b, tp=4
            )

    # Also check B200-SXM (TP=2) at B=1, 8, 32
    b200_results: Dict[int, Dict[str, StreamEvalResult]] = {}
    for b in (1, 8, 32):
        b200_results[b] = {}
        for pol in ("autoregressive", "static_sequoia_general", "parallel_all_m_dead_end", "entropy_morph_spec_bandit"):
            b200_results[b][pol] = evaluate_policy_on_stream(
                pol, stream, hw=B200_SXM, model=LLAMA3_70B, batch_size=b, tp=2
            )

    return {
        "attn_parity": attn_parity,
        "max_single_tvd": max_single_tvd,
        "max_naive_no_res_tvd": max_naive_no_res_tvd,
        "joint_tvd": joint_tvd,
        "mc_chi2_stat": chi2_stat,
        "mc_chi2_pval": chi2_pval,
        "dp_max_err": dp_max_err,
        "crossover": crossover,
        "h100_results": h100_results,
        "b200_results": b200_results,
    }


if __name__ == "__main__":
    res = run_all_benchmarks()
    print("=== Exactness & Parity ===")
    print("Tree-Attn Parity:", res["attn_parity"])
    print(f"Max Single-Step Exact TVD: {res['max_single_tvd']:.3e}")
    print(f"Max Naive No-Residual TVD: {res['max_naive_no_res_tvd']:.4f}")
    print(f"Multi-Step Joint TVD (H=3, V=4): {res['joint_tvd']:.3e}")
    print(f"50K MC chi2={res['mc_chi2_stat']:.4f}, p={res['mc_chi2_pval']:.4f}")
    print(f"O(N log N) Morpher vs Sequoia DP max err: {res['dp_max_err']:.3e}")
    print("Chain vs Star Crossover (N=3):", res["crossover"])

    print("\n=== H100-SXM5 (TP=4, Llama-3-70B FP8) Mixed-Stream Speedup vs AR ===")
    header = (
        f"{'B':>3} | {'Morph+Bandit':>12} | {'Morph-Gen':>9} | {'StatSequoia':>11} | "
        f"{'StatWide(DE1)':>13} | {'StatChain(DE2)':>14} | {'ParAllM(DE3)':>12} | {'Oracle':>7} | {'HeadAcc':>7}"
    )
    print(header)
    print("-" * len(header))
    for b, row in res["h100_results"].items():
        print(
            f"{b:>3} | "
            f"{row['entropy_morph_spec_bandit'].speedup_vs_ar:>11.3f}x | "
            f"{row['entropy_morph_single_general'].speedup_vs_ar:>8.3f}x | "
            f"{row['static_sequoia_general'].speedup_vs_ar:>10.3f}x | "
            f"{row['static_wide_dead_end'].speedup_vs_ar:>12.3f}x | "
            f"{row['static_deep_chain_dead_end'].speedup_vs_ar:>13.3f}x | "
            f"{row['parallel_all_m_dead_end'].speedup_vs_ar:>11.3f}x | "
            f"{row['oracle_upper_bound'].speedup_vs_ar:>6.3f}x | "
            f"{row['entropy_morph_spec_bandit'].head_accuracy*100:>6.1f}%"
        )

    print("\n=== Per-Regime Speedup (B=8, H100-SXM5 TP=4) ===")
    ar_b8 = res["h100_results"][8]["autoregressive"].per_regime_tps
    for reg_name in sorted(ar_b8.keys()):
        mb = res["h100_results"][8]["entropy_morph_spec_bandit"].per_regime_tps[reg_name] / ar_b8[reg_name]
        sw = res["h100_results"][8]["static_wide_dead_end"].per_regime_tps[reg_name] / ar_b8[reg_name]
        sc = res["h100_results"][8]["static_deep_chain_dead_end"].per_regime_tps[reg_name] / ar_b8[reg_name]
        pm = res["h100_results"][8]["parallel_all_m_dead_end"].per_regime_tps[reg_name] / ar_b8[reg_name]
        print(f"  {reg_name:<18}: Morph+Bandit={mb:.3f}x | StatWide={sw:.3f}x | StatChain={sc:.3f}x | ParAllM={pm:.3f}x")

    print("\n=== B200-SXM (TP=2, Llama-3-70B FP8) Mixed-Stream Speedup vs AR ===")
    for b, row in res["b200_results"].items():
        print(
            f"  B={b:>2}: Morph+Bandit={row['entropy_morph_spec_bandit'].speedup_vs_ar:.3f}x | "
            f"StatSequoia={row['static_sequoia_general'].speedup_vs_ar:.3f}x | "
            f"ParAllM={row['parallel_all_m_dead_end'].speedup_vs_ar:.3f}x"
        )
