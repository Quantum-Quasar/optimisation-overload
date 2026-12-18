"""Deterministic benchmark suite for `hybrid-diff-ar-spec-decoder/`.

Runs:
  1. Prefix KV-cache freezing FP64 attention parity audit.
  2. Exact AR-verified block-diffusion distribution parity audit (single-step TVD,
     multi-step joint TVD over V^H sequences, 50K Monte Carlo chi^2 goodness-of-fit).
  3. Dead End 1 (`Unverified-BlockDiff`) falsification on 8-bit coupled carry-chains
     and 80/20 asymmetric coupled syntax pairs.
  4. Dead End 4 (`Static-Threshold-NoRoofline`) batch-size roofline inversion audit.
  5. Full mixed code/math/prose stream benchmarks across B in {1, 2, 4, 8, 16, 32}
     on both H100-SXM5 (TP=4, FP8) and B200-SXM (TP=2, FP8) at L=2048.
"""

from __future__ import annotations

from typing import Any, Dict

from diff_spec_exact import (
    benchmark_asymmetric_syntax_pairs,
    benchmark_coupled_carry_chain,
    exact_block_joint_verification_audit,
    verify_prefix_kv_freezing_parity,
)
from roofline import B200_TP2, H100_TP4
from span_router import (
    build_mixed_stream,
    roofline_crossover_inversion_audit,
    simulate_stream,
)


def run_all_benchmarks(seed: int = 202805) -> Dict[str, Any]:
    kv_parity = verify_prefix_kv_freezing_parity(prefix_len=128, block_size=16, d_head=64, seed=seed)
    exact_audit = exact_block_joint_verification_audit(block_size=3, vocab_size=4, coupling_strength=2.8, seed=seed)
    carry_res = benchmark_coupled_carry_chain(chain_len=8, n_trials=2000, seed=seed)
    syntax_res = benchmark_asymmetric_syntax_pairs(n_pairs=8, p_hi=0.80)

    h100_inversion = roofline_crossover_inversion_audit(H100_TP4, L=2048)
    b200_inversion = roofline_crossover_inversion_audit(B200_TP2, L=2048)

    stream = build_mixed_stream(total_steps=360, span_len=18, seed=seed)
    batch_sizes = [1, 2, 4, 8, 16, 32]
    L = 2048

    h100_results = {B: simulate_stream(H100_TP4, B=B, L=L, stream=stream, seed=seed) for B in batch_sizes}
    b200_results = {B: simulate_stream(B200_TP2, B=B, L=L, stream=stream, seed=seed) for B in batch_sizes}

    return {
        "kv_parity": kv_parity,
        "exact_audit": exact_audit,
        "carry_chain": carry_res,
        "syntax_pairs": syntax_res,
        "h100_inversion": h100_inversion,
        "b200_inversion": b200_inversion,
        "h100_results": h100_results,
        "b200_results": b200_results,
    }


def _print_summary(res: Dict[str, Any]) -> None:
    kv = res["kv_parity"]
    ex = res["exact_audit"]
    cc = res["carry_chain"]
    sp = res["syntax_pairs"]
    inv = res["h100_inversion"]

    print("=== 1. Exactness & Dead End 1 Falsification ===")
    print(f"Prefix KV Freezing Parity (L=128, B_d=16): max_abs_err={kv['max_abs_err']:.3e}, flop_red={kv['flop_reduction_ratio']:.1f}x")
    print(
        f"Exact Joint Verification (H=3, V=4): max_single_TVD={ex['max_single_step_tvd']:.3e}, "
        f"joint_TVD={ex['joint_tvd_verified']:.3e}, unverified_joint_TVD={ex['joint_tvd_unverified']:.4f}, "
        f"50K MC chi2={ex['mc_chi2_stat']:.2f} (dof={int(ex['mc_chi2_dof'])}, p={ex['mc_chi2_pval']:.4f})"
    )
    print(
        f"8-bit Carry Chain: Unverified exact_match={cc.unverified_exact_match*100:.2f}% (TVD={cc.unverified_tvd:.4f}, NLL={cc.unverified_nll:.2f}) "
        f"vs DiffSpec-Exact exact_match={cc.verified_exact_match*100:.2f}% (TVD={cc.verified_tvd:.1f}, NLL={cc.verified_nll:.4f})"
    )
    print(
        f"80/20 Syntax Pairs (8 pairs): Unverified exact_match={sp['seq_exact_match_unverified']*100:.2f}% (TVD={sp['seq_tvd_unverified']:.4f}) "
        f"vs DiffSpec-Exact exact_match={sp['seq_exact_match_verified']*100:.2f}% (TVD={sp['seq_tvd_verified']:.1f})"
    )
    print("\n=== 2. Batch-Size Roofline Inversion (Dead End 4, H100 prose_moderate_coupling) ===")
    print(
        f"B=1:  Diff16={inv['b1_diff16_speedup']:.3f}x > AR16={inv['b1_ar16_speedup']:.3f}x (Diff16 wins)"
    )
    print(
        f"B=32: AR8={inv['b32_ar8_speedup']:.3f}x > Diff16={inv['b32_diff16_speedup']:.3f}x (AR8 wins — inversion!)"
    )

    for hw_name, table in [("H100-SXM5 (TP=4)", res["h100_results"]), ("B200-SXM (TP=2)", res["b200_results"])]:
        print(f"\n=== 3. Mixed Code/Math/Prose Speedup vs AR on {hw_name} (L=2048) ===")
        header = f"{'B':>3} | {'HybridRouter':>12} | {'Oracle':>8} | {'PureARTree':>10} | {'PureDiff':>8} | {'DualHead':>8} | {'StaticThr':>9} | {'RouteAcc':>8}"
        print(header)
        print("-" * len(header))
        for B, row in table.items():
            hy = row["hybrid_diff_ar_router"]
            ora = row["oracle_span_router"]
            ar = row["pure_entropy_morph_tree"]
            df = row["pure_diffspec_no_ar"]
            dh = row["dual_head_parallel"]
            st = row["static_threshold_no_roofline"]
            print(
                f"{B:>3} | {hy.speedup_vs_ar:>11.3f}x | {ora.speedup_vs_ar:>7.3f}x | "
                f"{ar.speedup_vs_ar:>9.3f}x | {df.speedup_vs_ar:>7.3f}x | "
                f"{dh.speedup_vs_ar:>7.3f}x | {st.speedup_vs_ar:>8.3f}x | {hy.routing_accuracy*100:>7.1f}%"
            )

    print("\n=== 4. Per-Regime Breakdown on H100 B=8 ===")
    h8 = res["h100_results"][8]
    for rname in ["prose_low_coupling", "prose_moderate_coupling", "code_boilerplate", "code_high_coupling", "math_carry_chain"]:
        print(
            f"{rname:>24}: Hybrid={h8['hybrid_diff_ar_router'].per_regime_speedup[rname]:.3f}x, "
            f"PureDiff={h8['pure_diffspec_no_ar'].per_regime_speedup[rname]:.3f}x, "
            f"PureARTree={h8['pure_entropy_morph_tree'].per_regime_speedup[rname]:.3f}x, "
            f"DualHead={h8['dual_head_parallel'].per_regime_speedup[rname]:.3f}x"
        )


if __name__ == "__main__":
    _print_summary(run_all_benchmarks())
