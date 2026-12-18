"""Deterministic benchmark harness for `diffusion-llm-parallel-decode/`.

Evaluates:
1. Exact Prefix KV-Cache Freezing FP64 numerical parity.
2. Analytic factorized-independence KL/TVD/off-diagonal error on coupled binary pairs.
3. Exact quality & parallelism benchmarks on:
   - Low-coupling prose/boilerplate spans (W=16, V=4)
   - Strongly coupled arithmetic carry-propagation chains (W=16, V=2)
   - Asymmetric code-syntax / bracket-binding pairs (W=16, 80/20 branch prior)
   - Mixed heterogeneous workload (65% prose + 35% coupled code/carry)
4. H100-SXM5 (TP=4, FP8) and B200-SXM (TP=2, FP8) TPOT & throughput Pareto sweep
   across B in {1, 4, 8, 16, 32, 64} and L in {512, 2048, 8192, 32768}.
5. Explicit falsification of 4 concrete dead ends:
   - FullBidirectional-NoKV
   - Aggressive-Parallel-Unmask
   - Fixed-S64-Denoising
   - Naive-Confidence-NoMI
"""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from models import (
    decode_aggressive_parallel,
    decode_autoregressive,
    decode_hybrid_diff_ar,
    decode_kvblock_confdiff,
    decode_naive_confidence_no_mi,
    estimate_block_coupling_density,
    exact_pair_factorized_kl_and_error,
    is_carry_chain_valid,
    is_syntax_pairs_valid,
    make_asymmetric_syntax_pairs_model,
    make_carry_chain_model,
    make_prose_block_model,
    verify_prefix_kv_freezing_parity,
)
from roofline import (
    B200_TP2,
    H100_TP4,
    LLAMA70B,
    ar_tpot_ms,
    eagle3_tpot_ms,
    fixed_s64_diffusion_tpot_ms,
    flop_reduction_ratio,
    full_bidirectional_diffusion_tpot_ms,
    hybrid_diff_ar_tpot_ms,
    kvblock_confdiff_tpot_ms,
)


def _eval_decoder(decoder_fn, model, n_trials: int, seed: int, validity_fn=None) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    nlls: List[float] = []
    ems: List[float] = []
    steps_list: List[float] = []
    k_list: List[float] = []
    ar_fallbacks: List[float] = []
    mi_list: List[float] = []

    for _ in range(n_trials):
        tr = decoder_fn(model, rng, validity_fn=validity_fn)
        nlls.append(tr.nll)
        ems.append(1.0 if tr.exact_match else 0.0)
        steps_list.append(float(tr.steps))
        k_list.append(tr.tokens_per_step)
        ar_fallbacks.append(1.0 if tr.used_ar_fallback else 0.0)
        mi_list.append(tr.mean_step_mi_sum)

    return {
        "mean_nll": float(np.mean(nlls)),
        "exact_match_pct": float(100.0 * np.mean(ems)),
        "mean_steps": float(np.mean(steps_list)),
        "mean_tokens_per_step": float(np.mean(k_list)),
        "ar_fallback_rate": float(np.mean(ar_fallbacks)),
        "mean_step_mi_nats": float(np.mean(mi_list)),
    }


def run_quality_benchmarks(n_trials: int = 80) -> Dict[str, Any]:
    prose = make_prose_block_model(W=16, V=4, seed=101)
    carry = make_carry_chain_model(W=16, V=2, eps_noise=1e-6, prior_skew=0.5)
    syntax = make_asymmetric_syntax_pairs_model(W=16, prior_high=0.80, eps_noise=1e-6)

    decoders = {
        "AR_Exact": lambda m, r, validity_fn=None: decode_autoregressive(m, r, validity_fn=validity_fn),
        "KVBlock_ConfDiff": lambda m, r, validity_fn=None: decode_kvblock_confdiff(
            m, r, tau_conf=0.70, eps_mi=0.05, max_k=8, validity_fn=validity_fn
        ),
        "Hybrid_DiffAR": lambda m, r, validity_fn=None: decode_hybrid_diff_ar(
            m, r, rho_crit=0.15, tau_conf=0.70, eps_mi=0.05, max_k=8, validity_fn=validity_fn
        ),
        "DeadEnd_AggressivePar_k4": lambda m, r, validity_fn=None: decode_aggressive_parallel(
            m, r, k_parallel=4, validity_fn=validity_fn
        ),
        "DeadEnd_NaiveConf_NoMI": lambda m, r, validity_fn=None: decode_naive_confidence_no_mi(
            m, r, tau_conf=0.75, validity_fn=validity_fn
        ),
    }

    prose_res = {
        name: _eval_decoder(fn, prose, n_trials=n_trials, seed=200 + i)
        for i, (name, fn) in enumerate(decoders.items())
    }
    carry_res = {
        name: _eval_decoder(fn, carry, n_trials=n_trials, seed=300 + i, validity_fn=is_carry_chain_valid)
        for i, (name, fn) in enumerate(decoders.items())
    }
    syntax_res = {
        name: _eval_decoder(fn, syntax, n_trials=n_trials, seed=400 + i, validity_fn=is_syntax_pairs_valid)
        for i, (name, fn) in enumerate(decoders.items())
    }

    return {
        "coupling_density": {
            "prose": estimate_block_coupling_density(prose),
            "carry_chain": estimate_block_coupling_density(carry),
            "asymmetric_syntax_pairs": estimate_block_coupling_density(syntax),
        },
        "analytic_pair_80_20": exact_pair_factorized_kl_and_error(0.80),
        "analytic_pair_50_50": exact_pair_factorized_kl_and_error(0.50),
        "prose": prose_res,
        "carry_chain": carry_res,
        "asymmetric_syntax_pairs": syntax_res,
    }


def run_roofline_benchmarks() -> Dict[str, Any]:
    batches = [1, 4, 8, 16, 32, 64]
    lengths = [512, 2048, 8192, 32768]

    results: Dict[str, Any] = {
        "flop_reduction_W32": {L: flop_reduction_ratio(LLAMA70B, L=L, W=32) for L in lengths},
        "hardware": {},
    }

    for hw in (H100_TP4, B200_TP2):
        hw_dict: Dict[str, Any] = {
            "ridge_point": hw.ridge_point,
            "grid": {},
        }
        for L in lengths:
            hw_dict["grid"][L] = {}
            for B in batches:
                t_ar = ar_tpot_ms(hw, LLAMA70B, B=B, L=L)
                t_eagle, n_star, e_tau = eagle3_tpot_ms(hw, LLAMA70B, B=B, L=L)
                t_kvb, w_star, k_real = kvblock_confdiff_tpot_ms(hw, LLAMA70B, B=B, L=L, k_eff_base=6.5)
                hyb = hybrid_diff_ar_tpot_ms(hw, LLAMA70B, B=B, L=L, frac_coupled=0.35, k_eff_prose=6.5)
                t_full_bidir = full_bidirectional_diffusion_tpot_ms(hw, LLAMA70B, B=B, L=L, k_eff=6.5)
                t_fixed_s64 = fixed_s64_diffusion_tpot_ms(hw, LLAMA70B, B=B, L=L, W=64, S_fixed=64)

                hw_dict["grid"][L][B] = {
                    "ar_tpot_ms": t_ar,
                    "eagle3_tpot_ms": t_eagle,
                    "eagle3_N_star": n_star,
                    "eagle3_E_tau": e_tau,
                    "kvblock_prose_tpot_ms": t_kvb,
                    "kvblock_W_star": w_star,
                    "kvblock_k_real": k_real,
                    "hybrid_mixed_tpot_ms": hyb["tpot_hybrid_ms"],
                    "pure_kvblock_mixed_tpot_ms": hyb["tpot_pure_kvblock_mixed_ms"],
                    "full_bidir_nokv_tpot_ms": t_full_bidir,
                    "fixed_s64_tpot_ms": t_fixed_s64,
                    "speedup_kvblock_prose_vs_ar": t_ar / t_kvb,
                    "speedup_kvblock_prose_vs_eagle3": t_eagle / t_kvb,
                    "speedup_hybrid_vs_ar": hyb["speedup_hybrid_vs_ar"],
                    "speedup_hybrid_vs_eagle3": hyb["speedup_hybrid_vs_eagle3"],
                    "speedup_hybrid_vs_pure_diff": hyb["speedup_hybrid_vs_pure_diff"],
                    "slowdown_full_bidir_vs_ar": t_full_bidir / t_ar,
                    "slowdown_full_bidir_vs_kvblock": t_full_bidir / t_kvb,
                    "slowdown_fixed_s64_vs_eagle3": t_fixed_s64 / t_eagle,
                    "slowdown_fixed_s64_vs_ar": t_fixed_s64 / t_ar,
                    "ar_tok_per_sec": (B * 1000.0) / t_ar,
                    "eagle3_tok_per_sec": (B * 1000.0) / t_eagle,
                    "kvblock_prose_tok_per_sec": (B * 1000.0) / t_kvb,
                    "hybrid_mixed_tok_per_sec": (B * 1000.0) / hyb["tpot_hybrid_ms"],
                }
        results["hardware"][hw.name] = hw_dict

    return results


def run_all() -> Dict[str, Any]:
    kv_err_256 = verify_prefix_kv_freezing_parity(seq_len=256, block_size=32, d_head=64, seed=20261218)
    kv_err_128 = verify_prefix_kv_freezing_parity(seq_len=128, block_size=16, d_head=64, seed=20261219)
    quality = run_quality_benchmarks(n_trials=80)
    roofline = run_roofline_benchmarks()
    return {
        "kv_parity": {
            "max_abs_err_L256_W32": kv_err_256,
            "max_abs_err_L128_W16": kv_err_128,
        },
        "quality": quality,
        "roofline": roofline,
    }


def _print_summary(res: Dict[str, Any]) -> None:
    print("=== KV Prefix Freezing Parity ===")
    print(f"  L=256, W=32 max_abs_err: {res['kv_parity']['max_abs_err_L256_W32']:.3e}")
    print(f"  L=128, W=16 max_abs_err: {res['kv_parity']['max_abs_err_L128_W16']:.3e}")

    q = res["quality"]
    print("\n=== Analytic Coupled Binary Pair (80/20) ===")
    p80 = q["analytic_pair_80_20"]
    print(
        f"  conf={p80['marginal_confidence']:.2f}, MI=KL={p80['factorized_kl_nats']:.4f} nats, "
        f"off_diag_err={p80['off_diagonal_error_prob']*100:.1f}%, EM={p80['legal_exact_match_prob']*100:.1f}%"
    )

    for task in ("prose", "carry_chain", "asymmetric_syntax_pairs"):
        print(f"\n=== Quality Benchmark: {task} (rho_MI={q['coupling_density'][task]:.4f} nats) ===")
        for name, m in q[task].items():
            print(
                f"  {name:26s} | NLL={m['mean_nll']:7.3f} | EM={m['exact_match_pct']:6.1f}% | "
                f"steps={m['mean_steps']:5.2f} | tok/step={m['mean_tokens_per_step']:4.2f} | "
                f"AR_fb={m['ar_fallback_rate']*100:5.1f}%"
            )

    rf = res["roofline"]
    print("\n=== Per-Step FLOP Reduction (Full Bidir vs KVBlock W=32) ===")
    for L, fr in rf["flop_reduction_W32"].items():
        print(
            f"  L={L:5d} | linear={fr['linear_reduction_x']:7.1f}x | "
            f"attn={fr['attn_reduction_x']:7.1f}x | total={fr['total_step_reduction_x']:7.1f}x"
        )

    for hw_name, hw_data in rf["hardware"].items():
        print(f"\n=== Roofline TPOT (ms/tok): {hw_name} (ridge={hw_data['ridge_point']:.1f}) ===")
        for L in (512, 2048, 8192, 32768):
            for B in (1, 8, 32, 64):
                g = hw_data["grid"][L][B]
                print(
                    f"  L={L:5d} B={B:2d} | AR={g['ar_tpot_ms']:6.2f} | EAGLE3={g['eagle3_tpot_ms']:6.2f}(N={g['eagle3_N_star']:2d}) | "
                    f"KVB_prose={g['kvblock_prose_tpot_ms']:6.2f}(W={g['kvblock_W_star']:2d}) | "
                    f"Hyb_mix={g['hybrid_mixed_tpot_ms']:6.2f} ({g['speedup_hybrid_vs_eagle3']:.2f}x E3, {g['speedup_hybrid_vs_pure_diff']:.2f}x PureDiff) | "
                    f"FullNoKV={g['full_bidir_nokv_tpot_ms']:8.1f} | FixS64={g['fixed_s64_tpot_ms']:6.2f}"
                )


if __name__ == "__main__":
    _print_summary(run_all())
