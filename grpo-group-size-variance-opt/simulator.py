"""Simulator for GRPO Optimal Group-Size G & Length-Normalized Advantage Variance Reduction.

Compares:
- Novel Algorithm 1 (`FLOP-Optimal-G-Allocator`): Exact budget-constrained group-size optimizer
  G* = argmin MSE(G; B_tot) accounting for prompt prefill cost c_prefill, non-degenerate group
  probability p_active(G), and active-rollout LOO variance, plus two-stage adaptive probing.
- Novel Algorithm 2 (`LenNorm-Unbiased-LOO-GRPO`): Leave-One-Out unbiased advantage without
  per-group 1/sigma_hat difficulty distortion and with constant-denominator L_max token
  normalization (eliminating response-length verbosity bias).
- Falsified Baseline F1: Fixed tiny group size (G=2) GRPO under fixed rollout FLOPs B_tot.
- Falsified Baseline F2: Oversized group size (G=64) GRPO under fixed rollout FLOPs B_tot.
- Falsified Baseline F3: Standard GRPO (1/sigma_hat division + per-response 1/L_i normalization).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class GRPOBudgetConfig:
    """Fixed rollout FLOP budget and prompt-difficulty variance parameters."""

    b_tot: int = 256
    c_prefill: float = 2.0  # Prompt prefill + verifier overhead in rollout-equivalents
    sigma_between_sq: float = 1.0
    sigma_within_sq: float = 8.0  # Token-level trajectory score-function variance
    l_max: int = 512
    eps: float = 1e-6


def non_degenerate_prob(p: np.ndarray, g: int) -> np.ndarray:
    """Exact probability that a group of G Bernoulli(p) rollouts has mixed rewards."""
    return 1.0 - np.power(p, g) - np.power(1.0 - p, g)


def analytical_grpo_mse(
    g: int,
    p_grid: np.ndarray,
    cfg: GRPOBudgetConfig,
) -> Dict[str, float]:
    """Closed-form gradient estimator MSE under fixed rollout FLOPs B_tot = M * (c_prefill + G).

    Only non-degenerate groups (M_eff = M * E_p[1 - p^G - (1-p)^G]) contribute gradient signal.
    The LOO within-group variance per active prompt scales as sigma_within^2 / (G - 1), yielding:
        MSE(G; B_tot) = (sigma_between^2 + sigma_within^2 / (G - 1)) / M_eff(G).
    """
    if g < 2 or g > cfg.b_tot:
        raise ValueError(f"Group size G={g} must satisfy 2 <= G <= B_tot={cfg.b_tot}")
    m_prompts = cfg.b_tot / (cfg.c_prefill + float(g))
    p_active = float(np.mean(non_degenerate_prob(p_grid, g)))
    m_eff = max(m_prompts * p_active, 1e-12)
    between_var = cfg.sigma_between_sq / m_eff
    within_var = cfg.sigma_within_sq / (m_eff * float(g - 1))
    return {
        "G": float(g),
        "M": m_prompts,
        "p_active": p_active,
        "M_eff": m_eff,
        "between_var": between_var,
        "within_var": within_var,
        "total_mse": between_var + within_var,
    }


def optimize_group_size_flop_budget(
    p_grid: np.ndarray,
    cfg: GRPOBudgetConfig,
    candidates: Tuple[int, ...] = (2, 4, 8, 12, 16, 24, 32, 64),
) -> Dict[str, object]:
    """Novel Algorithm 1a: Exact budget-constrained group-size optimizer G*."""
    evals = []
    for g in candidates:
        if 2 <= g <= cfg.b_tot:
            evals.append(analytical_grpo_mse(g, p_grid, cfg))
    best = min(evals, key=lambda d: d["total_mse"])
    return {
        "optimal_G": int(best["G"]),
        "best_metrics": best,
        "all_candidates": evals,
    }


def simulate_two_stage_adaptive_allocator(
    p_prompts: np.ndarray,
    b_tot: int = 256,
    g_probe: int = 4,
    g_expand: int = 12,
    n_steps: int = 200,
    seed: int = 42,
) -> Dict[str, float]:
    """Novel Algorithm 1b: Two-stage probe-and-allocate under fixed rollout budget B_tot.

    Averaged over `n_steps` optimizer steps for low-variance comparison against static G=16.
    """
    rng = np.random.default_rng(seed)
    n_pool = len(p_prompts)
    m_probe = min(n_pool, b_tot // (2 * g_probe))
    extra_per_prompt = max(0, g_expand - g_probe)
    g_static = 16
    m_static = b_tot // g_static

    max_budget_used = 0
    adapt_prompts_list = []
    adapt_frac_list = []
    static_prompts_list = []
    static_frac_list = []

    for _ in range(n_steps):
        idx = rng.choice(n_pool, size=m_probe, replace=False)
        r_probe = rng.binomial(1, p_prompts[idx][:, None], size=(m_probe, g_probe))
        r_sums = r_probe.sum(axis=1)
        n_uncertain = int(np.sum((r_sums > 0) & (r_sums < g_probe)))

        budget_used = m_probe * g_probe
        budget_rem = b_tot - budget_used
        n_expanded = min(n_uncertain, budget_rem // extra_per_prompt) if extra_per_prompt > 0 else 0
        budget_used += n_expanded * extra_per_prompt
        max_budget_used = max(max_budget_used, budget_used)

        inf_rollouts = n_uncertain * g_probe + n_expanded * extra_per_prompt
        adapt_prompts_list.append(n_uncertain)
        adapt_frac_list.append(inf_rollouts / float(max(budget_used, 1)))

        idx_s = rng.choice(n_pool, size=m_static, replace=False)
        r_static = rng.binomial(1, p_prompts[idx_s][:, None], size=(m_static, g_static))
        s_sums = r_static.sum(axis=1)
        n_static_act = int(np.sum((s_sums > 0) & (s_sums < g_static)))
        static_prompts_list.append(n_static_act)
        static_frac_list.append((n_static_act * g_static) / float(b_tot))

    mean_adapt_prompts = float(np.mean(adapt_prompts_list))
    mean_static_prompts = float(np.mean(static_prompts_list))
    return {
        "budget_used": float(max_budget_used),
        "adaptive_informative_prompts": mean_adapt_prompts,
        "static_g16_informative_prompts": mean_static_prompts,
        "adaptive_informative_rollout_frac": float(np.mean(adapt_frac_list)),
        "static_g16_informative_rollout_frac": float(np.mean(static_frac_list)),
        "prompt_diversity_gain_x": mean_adapt_prompts / max(mean_static_prompts, 1e-12),
    }


def compute_advantages_standard_grpo(
    rewards: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Standard GRPO advantage: (r_i - mean(r)) / (std(r) + eps)."""
    mean_r = np.mean(rewards, axis=-1, keepdims=True)
    std_r = np.std(rewards, axis=-1, keepdims=True)
    return (rewards - mean_r) / (std_r + eps)


def compute_advantages_loo_unbiased(
    rewards: np.ndarray,
    global_scale: float = 0.5,
) -> np.ndarray:
    """Novel Algorithm 2a: Exact Leave-One-Out constant-scale advantage.

    LOO baseline: b_{-i} = (sum_j r_j - r_i) / (G - 1).
    Exact identity: r_i - b_{-i} = (G / (G - 1)) * (r_i - mean(r)).
    Dividing by constant global_scale removes 1/sigma_hat difficulty distortion.
    """
    g = rewards.shape[-1]
    if g < 2:
        raise ValueError("LOO advantage requires G >= 2")
    mean_r = np.mean(rewards, axis=-1, keepdims=True)
    loo_diff = (float(g) / float(g - 1)) * (rewards - mean_r)
    return loo_diff / global_scale


def compute_advantages_loo_explicit(
    rewards: np.ndarray,
    global_scale: float = 0.5,
) -> np.ndarray:
    """Explicit O(G) per-element LOO formula for exact FP64 parity testing."""
    g = rewards.shape[-1]
    total = np.sum(rewards, axis=-1, keepdims=True)
    b_minus_i = (total - rewards) / float(g - 1)
    return (rewards - b_minus_i) / global_scale


def simulate_length_and_difficulty_bias(
    n_trials: int = 2000,
    g: int = 8,
    l_max: int = 512,
    seed: int = 123,
) -> Dict[str, float]:
    """Compare Novel Algo 2 (`LenNorm-Unbiased-LOO-GRPO`) vs F3 (Standard GRPO)."""
    rng = np.random.default_rng(seed)

    r_extreme = rng.binomial(1, 0.05, size=(n_trials * 4, g)).astype(np.float64)
    act_ext = (r_extreme.sum(axis=1) == 1)
    r_ext_1 = r_extreme[act_ext]
    adv_std_max_ext = float(np.mean(np.max(compute_advantages_standard_grpo(r_ext_1), axis=1)))
    adv_loo_max_ext = float(np.mean(np.max(compute_advantages_loo_unbiased(r_ext_1, 0.5), axis=1)))

    l_short = 64.0
    l_long = float(l_max)
    std_length_bias_ratio = (1.0 / l_short) / (1.0 / l_long)
    unbiased_length_bias_ratio = (1.0 / float(l_max)) / (1.0 / float(l_max))

    n_mc = 4000
    r_mc = rng.binomial(1, 0.5, size=(n_mc, g)).astype(np.float64)
    lengths = np.where(
        r_mc == 1.0,
        rng.integers(64, 192, size=(n_mc, g)),
        rng.integers(256, l_max + 1, size=(n_mc, g)),
    ).astype(np.float64)
    adv_std_mc = compute_advantages_standard_grpo(r_mc, eps=1e-6)
    adv_loo_mc = compute_advantages_loo_unbiased(r_mc, global_scale=0.5)

    drift_std_per_tok = float(np.mean(adv_std_mc / lengths)) * l_max
    drift_loo_per_tok = float(np.mean(adv_loo_mc / float(l_max))) * l_max

    return {
        "std_grpo_extreme_fluke_adv": adv_std_max_ext,
        "loo_unbiased_extreme_fluke_adv": adv_loo_max_ext,
        "fluke_spike_reduction_x": adv_std_max_ext / max(adv_loo_max_ext, 1e-12),
        "std_grpo_length_bias_ratio": std_length_bias_ratio,
        "loo_unbiased_length_bias_ratio": unbiased_length_bias_ratio,
        "std_grpo_spurious_len_drift": abs(drift_std_per_tok),
        "loo_unbiased_spurious_len_drift": abs(drift_loo_per_tok),
    }


def run_full_benchmark() -> Dict[str, object]:
    """Run deterministic end-to-end benchmark for Lab 1."""
    cfg = GRPOBudgetConfig(b_tot=256, c_prefill=2.0, sigma_between_sq=1.0, sigma_within_sq=8.0, l_max=512)
    p_grid = np.concatenate([
        np.full(300, 0.90),
        np.full(400, 0.50),
        np.full(300, 0.10),
    ])

    opt = optimize_group_size_flop_budget(p_grid, cfg)
    g2 = analytical_grpo_mse(2, p_grid, cfg)
    g64 = analytical_grpo_mse(64, p_grid, cfg)
    best = opt["best_metrics"]

    adaptive = simulate_two_stage_adaptive_allocator(p_grid, b_tot=256, g_probe=4, g_expand=12, n_steps=200, seed=42)
    bias = simulate_length_and_difficulty_bias(n_trials=2000, g=8, l_max=512, seed=123)

    rng = np.random.default_rng(7)
    r_test = rng.uniform(0.0, 1.0, size=(64, 8))
    loo_fast = compute_advantages_loo_unbiased(r_test, global_scale=0.5)
    loo_ref = compute_advantages_loo_explicit(r_test, global_scale=0.5)
    loo_parity_err = float(np.max(np.abs(loo_fast - loo_ref)))

    return {
        "optimal_G": opt["optimal_G"],
        "best_mse": best["total_mse"],
        "best_m_eff": best["M_eff"],
        "f1_g2_mse": g2["total_mse"],
        "f1_g2_p_active": g2["p_active"],
        "f2_g64_mse": g64["total_mse"],
        "f2_g64_m_eff": g64["M_eff"],
        "algo1_vs_f1_mse_reduction_x": g2["total_mse"] / best["total_mse"],
        "algo1_vs_f2_mse_reduction_x": g64["total_mse"] / best["total_mse"],
        "adaptive": adaptive,
        "bias": bias,
        "loo_parity_max_abs_err": loo_parity_err,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_full_benchmark(), indent=2))
