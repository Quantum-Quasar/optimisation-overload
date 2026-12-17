"""Reproducible benchmark suite for speculative-tree-medusa-eagle.

Runs all 5 experimental pathways deterministically in <2 seconds:
  1. Exact Speculative Verification Parity (TVD=0, Tree-Attention Parity, Monte Carlo chi^2)
  2. Sequoia DP Optimality & Static Topology Comparison (Low-alpha vs High-alpha regimes)
  3. EAGLE-2/3 Context-Aware Dynamic Trees (Easy / Hard / Bimodal + Uncalibrated Entropy Dead End)
  4. Medusa Independent-Head Correlation Loss vs EAGLE Autoregressive Draft
  5. H100 SXM5 & B200 SXM Batched Verification Roofline & Exact Batch Crossover B*(N)
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List
import numpy as np
from scipy.stats import chisquare

from tree_spec import (
    DraftTree,
    exact_multi_step_tree_tvd,
    exact_single_step_marginal_deterministic,
    exact_single_step_marginal_stochastic,
    verify_tree_attention_parity,
)
from tree_topologies import (
    SyntheticContextProcess,
    brute_force_optimal_tree_value,
    build_linear_chain,
    build_medusa_tree,
    build_static_balanced_tree,
    evaluate_topologies_on_process,
    expected_accepted_tokens,
    geometric_rank_profile,
    sequoia_dp_optimize,
    simulate_medusa_vs_eagle_correlation_loss,
)
from roofline_model import (
    B200_SXM,
    H100_SXM5,
    LLAMA3_70B,
    exact_batch_crossover,
    sweep_batched_roofline,
)


def _vectorized_mc_stochastic_verify(
    p: np.ndarray,
    draft_dists: List[np.ndarray],
    n_samples: int,
    seed: int = 12345,
) -> np.ndarray:
    """Fast vectorized Monte Carlo execution of exact multi-branch stochastic rejection sampling."""
    rng = np.random.default_rng(seed)
    v = len(p)
    outputs = np.full(n_samples, -1, dtype=np.int64)
    active = np.ones(n_samples, dtype=bool)
    p_res = p.copy()

    for q in draft_dists:
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            break
        # Sample draft tokens for active trials
        cands = rng.choice(v, size=len(idx), p=q)
        acc_probs = np.minimum(1.0, p_res[cands] / q[cands])
        u = rng.random(len(idx))
        accepted = u < acc_probs
        outputs[idx[accepted]] = cands[accepted]
        active[idx[accepted]] = False

        diff = np.maximum(0.0, p_res - q)
        rem = float(np.sum(diff))
        if rem <= 1e-15:
            break
        p_res = diff / rem

    rem_idx = np.flatnonzero(active)
    if len(rem_idx) > 0:
        outputs[rem_idx] = rng.choice(v, size=len(rem_idx), p=p_res)
    return outputs


def run_exactness_benchmarks() -> Dict[str, Any]:
    """Experiment 1: Tree-attention mask parity + exact TVD=0 + Monte Carlo chi^2."""
    trees = {
        "linear_16": build_linear_chain(16),
        "balanced_16": build_static_balanced_tree(16, branching=2),
        "medusa_16": build_medusa_tree(16, widths=(4, 3, 2, 1)),
        "sequoia_16": sequoia_dp_optimize(16, geometric_rank_profile(0.65, 0.45, 8)).tree,
    }
    attn_errors = {
        name: verify_tree_attention_parity(t, prefix_len=32, d_model=32, seed=42 + idx)
        for idx, (name, t) in enumerate(trees.items())
    }

    rng = np.random.default_rng(2026)
    max_tvd_stoch = 0.0
    max_tvd_det = 0.0
    for _ in range(20):
        v = 32
        p = rng.dirichlet(np.ones(v))
        drafts = [rng.dirichlet(np.ones(v)) for _ in range(5)]
        out_s = exact_single_step_marginal_stochastic(p, drafts)
        max_tvd_stoch = max(max_tvd_stoch, float(0.5 * np.sum(np.abs(out_s - p))))

        cands = list(rng.choice(v, size=6, replace=False))
        out_d = exact_single_step_marginal_deterministic(p, cands)
        max_tvd_det = max(max_tvd_det, float(0.5 * np.sum(np.abs(out_d - p))))

    small_tree = DraftTree(parents=[-1, 0, 0, 1, 1, 2], tokens=[0, 0, 1, 2, 3, 0])

    def markov_target(prefix: tuple[int, ...]) -> np.ndarray:
        h = 17
        for tok in prefix:
            h = (h * 31 + tok + 7) % 1000003
        r = np.random.default_rng(h)
        logits = r.normal(0.0, 1.2, size=4)
        e = np.exp(logits - np.max(logits))
        return e / np.sum(e)

    multi_step_tvd = exact_multi_step_tree_tvd(small_tree, markov_target, vocab_size=4, horizon=3)

    # Monte Carlo chi^2 goodness-of-fit test (50,000 samples)
    p_mc = np.array([0.35, 0.25, 0.15, 0.10, 0.08, 0.04, 0.02, 0.01], dtype=np.float64)
    q1_mc = np.array([0.20, 0.30, 0.10, 0.15, 0.10, 0.05, 0.05, 0.05], dtype=np.float64)
    q2_mc = np.array([0.40, 0.10, 0.20, 0.05, 0.10, 0.05, 0.05, 0.05], dtype=np.float64)
    q3_mc = np.array([0.15, 0.15, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10], dtype=np.float64)
    n_mc = 50_000
    samples = _vectorized_mc_stochastic_verify(p_mc, [q1_mc, q2_mc, q3_mc], n_samples=n_mc, seed=12345)
    counts = np.bincount(samples, minlength=len(p_mc))
    chi2_stat, chi2_pval = chisquare(counts, f_exp=p_mc * n_mc)

    return {
        "max_tree_attention_err": max(attn_errors.values()),
        "tree_attention_errs": attn_errors,
        "max_single_step_tvd_stochastic": max_tvd_stoch,
        "max_single_step_tvd_deterministic": max_tvd_det,
        "multi_step_joint_tvd_h3_v4": multi_step_tvd,
        "mc_samples": n_mc,
        "mc_chi2_stat": round(float(chi2_stat), 4),
        "mc_chi2_pval": round(float(chi2_pval), 4),
    }


def run_static_and_sequoia_benchmarks() -> Dict[str, Any]:
    """Experiment 2: Brute-force DP certification + Static vs Sequoia across alpha regimes."""
    bf_checks = {}
    for alpha in (0.40, 0.65, 0.85):
        prof = geometric_rank_profile(alpha, decay=0.45, max_k=6)
        for n in (4, 6, 8):
            dp_val = sequoia_dp_optimize(n, prof).expected_tokens
            bf_val = brute_force_optimal_tree_value(n, prof)
            bf_checks[f"a{alpha}_N{n}"] = abs(dp_val - bf_val)

    regimes = {
        "low_alpha_0.40": geometric_rank_profile(0.40, decay=0.50, max_k=10),
        "mid_alpha_0.65": geometric_rank_profile(0.65, decay=0.45, max_k=10),
        "high_alpha_0.85": geometric_rank_profile(0.85, decay=0.40, max_k=10),
    }
    table: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for rname, prof in regimes.items():
        table[rname] = {}
        for n in (8, 16, 32, 64):
            chain = build_linear_chain(n)
            bal = build_static_balanced_tree(n, branching=2)
            med = build_medusa_tree(n, widths=(4, 3, 2, 1))
            seq = sequoia_dp_optimize(n, prof, max_depth=min(16, n - 1))
            table[rname][n] = {
                "linear_chain": round(expected_accepted_tokens(chain, prof), 4),
                "balanced_binary": round(expected_accepted_tokens(bal, prof), 4),
                "medusa_static": round(expected_accepted_tokens(med, prof), 4),
                "sequoia_dp": round(seq.expected_tokens, 4),
                "sequoia_depth": seq.max_depth,
                "sequoia_widths": seq.width_by_depth,
            }

    return {
        "max_dp_vs_bruteforce_err": max(bf_checks.values()),
        "regimes": table,
    }


def run_eagle_dynamic_benchmarks() -> Dict[str, Any]:
    """Experiment 3: EAGLE-2/3 dynamic trees across Easy/Hard/Bimodal + Uncalibrated Entropy."""
    out: Dict[str, Any] = {}
    configs = [
        ("easy_calibrated", "easy", 0.20, 1.0),
        ("hard_calibrated", "hard", 0.30, 1.0),
        ("bimodal_calibrated", "bimodal", 0.25, 1.0),
        ("easy_uncalibrated_T2.8", "easy", 0.20, 2.8),
    ]
    for label, regime, noise, temp_miscal in configs:
        proc = SyntheticContextProcess(
            vocab_size=16,
            regime=regime,
            draft_noise=noise,
            draft_temp_miscalibration=temp_miscal,
            seed=2026,
        )
        # Fair unconstrained depth comparison: max_depth = n_budget - 1 = 15
        res = evaluate_topologies_on_process(proc, n_budget=16, n_steps=100, max_depth=15)
        out[label] = {
            k: {
                "mean_tokens": round(v.mean_accepted_tokens, 4),
                "mean_depth": round(v.mean_depth, 2),
                "mean_root_branching": round(v.mean_root_branching, 2),
            }
            for k, v in res.items()
        }
    return out


def run_medusa_correlation_benchmark() -> Dict[str, Any]:
    """Experiment 4: Medusa independent-head correlation loss vs EAGLE autoregressive draft."""
    res = {}
    for c in (0.50, 0.75, 0.85, 0.95):
        res[f"coupling_{c:.2f}"] = simulate_medusa_vs_eagle_correlation_loss(
            vocab_size=16, n_budget=29, coupling_strength=c
        )
    return res


def run_roofline_benchmarks() -> Dict[str, Any]:
    """Experiment 5: H100 SXM5 & B200 SXM batched verification roofline & crossover B*(N)."""
    batch_sizes = (1, 4, 16, 32, 64, 128)
    tree_budgets = (1, 4, 8, 16, 32, 64)
    profile_mid = geometric_rank_profile(0.65, decay=0.45, max_k=10)
    profile_low = geometric_rank_profile(0.40, decay=0.50, max_k=10)

    crossovers = {
        "H100_FP8_TP4": {
            n: round(exact_batch_crossover(H100_SXM5, LLAMA3_70B, n, prefix_len=2048, tp=4, precision="fp8"), 2)
            for n in tree_budgets
        },
        "H100_BF16_TP4": {
            n: round(exact_batch_crossover(H100_SXM5, LLAMA3_70B, n, prefix_len=2048, tp=4, precision="bf16"), 2)
            for n in tree_budgets
        },
        "B200_FP8_TP2": {
            n: round(exact_batch_crossover(B200_SXM, LLAMA3_70B, n, prefix_len=2048, tp=2, precision="fp8"), 2)
            for n in tree_budgets
        },
    }

    h100_mid_pts, h100_mid_dp, h100_mid_best = sweep_batched_roofline(
        H100_SXM5, LLAMA3_70B, profile_mid, batch_sizes, tree_budgets,
        draft_method="eagle3", prefix_len=2048, tp=4, precision="fp8",
    )
    h100_low_pts, h100_low_dp, h100_low_best = sweep_batched_roofline(
        H100_SXM5, LLAMA3_70B, profile_low, batch_sizes, tree_budgets,
        draft_method="eagle3", prefix_len=2048, tp=4, precision="fp8",
    )
    b200_mid_pts, _, b200_mid_best = sweep_batched_roofline(
        B200_SXM, LLAMA3_70B, profile_mid, batch_sizes, tree_budgets,
        draft_method="eagle3", prefix_len=2048, tp=2, precision="fp8",
    )
    h100_draft8b_pts, _, h100_draft8b_best = sweep_batched_roofline(
        H100_SXM5, LLAMA3_70B, profile_mid, batch_sizes, tree_budgets,
        draft_method="draft_8b", prefix_len=2048, tp=4, precision="fp8",
    )

    def to_matrix(pts: List[Any]) -> Dict[int, Dict[int, float]]:
        mat: Dict[int, Dict[int, float]] = {}
        for pt in pts:
            mat.setdefault(pt.batch_size, {})[pt.tree_budget] = round(pt.speedup, 4)
        return mat

    return {
        "crossovers_B_star": crossovers,
        "h100_fp8_mid_alpha_speedup_matrix": to_matrix(h100_mid_pts),
        "h100_fp8_low_alpha_speedup_matrix": to_matrix(h100_low_pts),
        "b200_fp8_mid_alpha_speedup_matrix": to_matrix(b200_mid_pts),
        "h100_fp8_draft8b_mid_alpha_speedup_matrix": to_matrix(h100_draft8b_pts),
        "h100_fp8_mid_alpha_optimal_N": {
            b: {"N_star": pt.tree_budget, "speedup": round(pt.speedup, 4), "compute_bound": pt.is_compute_bound}
            for b, pt in h100_mid_best.items()
        },
        "h100_fp8_low_alpha_optimal_N": {
            b: {"N_star": pt.tree_budget, "speedup": round(pt.speedup, 4), "compute_bound": pt.is_compute_bound}
            for b, pt in h100_low_best.items()
        },
        "b200_fp8_mid_alpha_optimal_N": {
            b: {"N_star": pt.tree_budget, "speedup": round(pt.speedup, 4), "compute_bound": pt.is_compute_bound}
            for b, pt in b200_mid_best.items()
        },
        "h100_fp8_draft8b_optimal_N": {
            b: {"N_star": pt.tree_budget, "speedup": round(pt.speedup, 4)}
            for b, pt in h100_draft8b_best.items()
        },
        "sequoia_dp_mid_tokens": {n: round(res.expected_tokens, 4) for n, res in h100_mid_dp.items()},
        "sequoia_dp_low_tokens": {n: round(res.expected_tokens, 4) for n, res in h100_low_dp.items()},
    }


def run_all() -> Dict[str, Any]:
    t0 = time.perf_counter()
    results = {
        "exactness": run_exactness_benchmarks(),
        "static_and_sequoia": run_static_and_sequoia_benchmarks(),
        "eagle_dynamic": run_eagle_dynamic_benchmarks(),
        "medusa_correlation": run_medusa_correlation_benchmark(),
        "roofline": run_roofline_benchmarks(),
    }
    results["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return results


if __name__ == "__main__":
    data = run_all()
    print(json.dumps(data, indent=2))
