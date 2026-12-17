"""End-to-end deterministic experiment runner for `latent-reasoning-coconut/`.

Runs all 5 mathematical + empirical studies:
1. ProsQA-style DAG Reachability (Curriculum Coconut vs. Direct-from-Scratch vs. Greedy CoT vs. DFS Backtracking CoT)
2. Continuous BFS Superposition Capacity (JL / Welch SNR scaling across d and |F|)
3. Latent Rollout Stability & Lyapunov Drift across horizons K in {1, 2, 4, 8, 16, 32}
4. Multi-Step Modular Arithmetic Carry-Chains (Explicit CoT vs. Hybrid Periodic Anchoring vs. Pure Latent)
5. H100-SXM5 Systems Roofline (LM-head GEMM elimination, KV-cache savings, and CoT+EAGLE-3 crossover)
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict
import numpy as np

from benchmarks_data import generate_modular_chain_dataset, generate_prosqa_dag_dataset
from models import (
    LatentGraphTransformer,
    LatentRolloutStabilityAnalyzer,
    ModularCarryReasoner,
    superposition_capacity_experiment,
)
from roofline import (
    H100_SXM5,
    MODEL_SPECS,
    compare_end_to_end_reasoning,
    sweep_model_scales,
)


def run_gradient_check() -> float:
    """Finite-difference verification of exact analytical BPTT through 3 latent steps."""
    dags = generate_prosqa_dag_dataset(num_samples=8, num_nodes=16, depth=4, branching=3, seed=42)
    model = LatentGraphTransformer(num_nodes=16, d_model=16, seed=1)
    _, grads = model.compute_latent_loss_and_grads(dags, latent_steps=3)
    eps = 1e-6
    max_rel_err = 0.0
    for name, p in model.params.items():
        flat = p.ravel()
        gflat = grads[name].ravel()
        for idx in range(min(6, flat.size)):
            orig = flat[idx]
            flat[idx] = orig + eps
            lp, _ = model.compute_latent_loss_and_grads(dags, latent_steps=3)
            flat[idx] = orig - eps
            lm, _ = model.compute_latent_loss_and_grads(dags, latent_steps=3)
            flat[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            err = abs(num_g - gflat[idx]) / max(1.0, abs(num_g), abs(gflat[idx]))
            max_rel_err = max(max_rel_err, err)
    return float(max_rel_err)


def run_prosqa_dag_experiment() -> Dict[str, Any]:
    """Experiment 1: ProsQA-style DAG reachability with branching distractors (D=4, b=3)."""
    train_dags = generate_prosqa_dag_dataset(
        num_samples=250, num_nodes=16, depth=4, branching=3, seed=42
    )
    test_dags = generate_prosqa_dag_dataset(
        num_samples=200, num_nodes=16, depth=4, branching=3, seed=999
    )

    # 1a. Multi-stage Coconut Curriculum
    m_curr = LatentGraphTransformer(num_nodes=16, d_model=32, seed=0)
    m_curr.train_coconut_curriculum(train_dags, depth=4, stage0_epochs=60, stage_epochs=30, lr=1e-2)
    res_coconut_curr = m_curr.evaluate_coconut_latent(test_dags, latent_steps=4)
    res_cot_greedy = m_curr.evaluate_explicit_cot_greedy(test_dags, depth=4)
    res_cot_backtrack = m_curr.evaluate_explicit_cot_backtracking(test_dags, depth=4)

    # 1b. Direct End-to-End Latent Training from Scratch (No Curriculum, same 180-epoch budget)
    m_direct = LatentGraphTransformer(num_nodes=16, d_model=32, seed=0)
    m_direct.train_latent_end_to_end(train_dags, latent_steps=4, epochs=180, lr=1e-2)
    res_coconut_direct = m_direct.evaluate_coconut_latent(test_dags, latent_steps=4)

    return {
        "config": {"num_nodes": 16, "depth": 4, "branching": 3, "train_n": 250, "test_n": 200},
        "coconut_curriculum": res_coconut_curr,
        "coconut_direct_scratch": res_coconut_direct,
        "explicit_cot_greedy": res_cot_greedy,
        "explicit_cot_dfs_backtracking": res_cot_backtrack,
        "step_compression_vs_backtracking": (
            res_cot_backtrack["forward_steps"] / res_coconut_curr["forward_steps"]
        ),
        "lm_head_reduction_vs_backtracking": (
            res_cot_backtrack["lm_head_calls"] / res_coconut_curr["lm_head_calls"]
        ),
    }


def run_stability_experiment() -> Dict[str, Any]:
    """Experiment 3: Lyapunov drift, norm explosion, and effective-rank collapse over K in {1..32}."""
    analyzer = LatentRolloutStabilityAnalyzer(d_model=64, seed=99)
    raw = analyzer.run_sweep(horizons=(1, 2, 4, 8, 16, 32), batch_size=64, eps0=1e-6, seed=101)
    out: Dict[str, Any] = {}
    for mode, pts in raw.items():
        out[mode] = {
            f"K={p.horizon}": {
                "norm_ratio": round(p.norm_ratio, 4),
                "lyapunov_exp": round(p.lyapunov_exp, 5),
                "effective_rank": round(p.effective_rank, 2),
                "mean_abs_cosine": round(p.mean_abs_cosine, 4),
            }
            for p in pts
        }
    return out


def run_modular_carry_experiment() -> Dict[str, Any]:
    """Experiment 4: Modular arithmetic carry-chain across K in {1, 2, 4, 8, 16, 32}."""
    reasoner = ModularCarryReasoner(
        modulus=16, d_model=32, subspace_noise=0.45, signal_decay=0.90, seed=2026
    )
    horizons = (1, 2, 4, 8, 16, 32)
    results: Dict[str, Any] = {}
    for K in horizons:
        ds = generate_modular_chain_dataset(num_samples=200, modulus=16, horizon=K, seed=100 + K)
        results[f"K={K}"] = {
            "explicit_cot_p1": reasoner.evaluate(ds, anchor_period=1),
            "hybrid_anchor_p2": reasoner.evaluate(ds, anchor_period=2),
            "hybrid_anchor_p4": reasoner.evaluate(ds, anchor_period=4),
            "hybrid_anchor_p8": reasoner.evaluate(ds, anchor_period=8),
            "pure_latent": reasoner.evaluate(ds, anchor_period=None),
        }
    return results


def run_roofline_experiment() -> Dict[str, Any]:
    """Experiment 5: H100-SXM5 systems roofline for LM-head, KV cache, and EAGLE-3 crossover."""
    scales_bf16 = sweep_model_scales(batch_size=1, context_len=1024, dtype="bf16")
    scales_fp8 = sweep_model_scales(batch_size=1, context_len=1024, dtype="fp8")

    # End-to-end comparison on Llama-3-8B (B=1, BF16) and Llama-3-70B (TP=4, B=1, FP8)
    # Branching planning task: Backtracking CoT = 64 tokens vs Coconut K = 8 latent steps (R = 8x)
    e2e_8b_bf16_plan = compare_end_to_end_reasoning(
        MODEL_SPECS["Llama-3-8B"], H100_SXM5, batch_size=1, prompt_len=1024,
        cot_tokens=64, latent_steps=8, dtype="bf16", eagle3_speedup=1.0
    )
    e2e_8b_bf16_vs_eagle3 = compare_end_to_end_reasoning(
        MODEL_SPECS["Llama-3-8B"], H100_SXM5, batch_size=1, prompt_len=1024,
        cot_tokens=24, latent_steps=8, dtype="bf16", eagle3_speedup=4.0
    )
    e2e_70b_fp8_plan = compare_end_to_end_reasoning(
        MODEL_SPECS["Llama-3-70B"], H100_SXM5, batch_size=1, prompt_len=2048,
        cot_tokens=64, latent_steps=8, dtype="fp8", eagle3_speedup=1.0
    )
    e2e_70b_fp8_vs_eagle3 = compare_end_to_end_reasoning(
        MODEL_SPECS["Llama-3-70B"], H100_SXM5, batch_size=1, prompt_len=2048,
        cot_tokens=24, latent_steps=8, dtype="fp8", eagle3_speedup=4.99
    )

    return {
        "per_step_scales_b1_bf16": scales_bf16,
        "per_step_scales_b1_fp8": scales_fp8,
        "e2e_8b_bf16_planning_R8_no_spec": e2e_8b_bf16_plan,
        "e2e_8b_bf16_short_R3_vs_eagle3_4x": e2e_8b_bf16_vs_eagle3,
        "e2e_70b_fp8_planning_R8_no_spec": e2e_70b_fp8_plan,
        "e2e_70b_fp8_short_R3_vs_eagle3_5x": e2e_70b_fp8_vs_eagle3,
    }


def run_all_experiments() -> Dict[str, Any]:
    t0 = time.perf_counter()
    out = {
        "gradcheck_max_rel_err": run_gradient_check(),
        "prosqa_dag": run_prosqa_dag_experiment(),
        "superposition_capacity": superposition_capacity_experiment(),
        "rollout_stability": run_stability_experiment(),
        "modular_carry_chain": run_modular_carry_experiment(),
        "roofline_h100": run_roofline_experiment(),
    }
    out["runtime_sec"] = round(time.perf_counter() - t0, 3)
    return out


if __name__ == "__main__":
    summary = run_all_experiments()
    print(json.dumps(summary, indent=2))
