"""Deterministic Benchmark Suite for `formal-lean4-tactic-search-ttc`.

Evaluates:
1. Premise-Selection Retrieval ablation (None vs Sparse-BM25 vs Dense-BiEncoder vs Hybrid-RRF+TypeFilter).
2. Head-to-head Pass@Budget (GPU-seconds) across Easy (d=3), Medium (d=6), Hard (d=10), and
   Competition-Hard (d=14) Lean 4 proof trees for:
   - Novel Alg 1+2: `AsyncProof-PUCT-RAG + Subgoal-Decomp`
   - Novel Alg 1:   `AsyncProof-PUCT-RAG` (monolithic)
   - Strong Baseline: `Sync-Batched-BestFirst-Dense`
   - Dead End 1:    `Sync-1Tactic-PUCT` (GPU utilization < 15%)
   - Dead End 2:    `Flat-BestOfN-WholeProof` (exponential p^d failure on d >= 8)
   - Dead End 3:    `AsyncPUCT-NoTransposition` (diamond DAG exponential re-expansion)
   - Dead End 4a:   `Uncalibrated-PUCT-Greedy` (c_puct = 0.01 -> trap lock-in)
   - Dead End 4b:   `Uncalibrated-PUCT-Uniform` (c_puct = 50.0 -> BFS starvation)
3. Exactness parity check: `Subgoal-LogConcave-Allocator` vs brute-force integer enumeration
   (`0.00e+00` gap) + heterogeneous subgoal advantage over uniform split.
4. Pipeline utilization & batch/worker balance curve.
5. c_puct exploration sensitivity curve (U-shaped failure at extremes).
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List
import math

from proof_env import (
    DEFAULT_TIERS,
    HardwareConfig,
    ProofDAGInstance,
    benchmark_premise_retrieval,
)
from algorithms import (
    SearchConfig,
    allocate_subgoal_budget_greedy,
    analytical_best_of_n_pass_rate,
    bruteforce_subgoal_allocator,
    run_decomposed_async_puct,
    run_flat_best_of_n,
    run_puct_search,
    subgoal_solve_prob,
)


def run_full_benchmark(
    n_trials: int = 24,
    budget_wall_s: float = 1.8,
    base_seed: int = 20261218,
) -> Dict[str, Any]:
    """Run the complete deterministic benchmark suite and return structured results."""
    hw = HardwareConfig()
    rag_metrics = benchmark_premise_retrieval(
        n_queries=200,
        n_lemmas=2048,
        scale_library_size=120_000,
        top_k=16,
        seed=base_seed,
    )
    recall_by_method = {k: v.recall_at_k for k, v in rag_metrics.items()}

    strategies: List[SearchConfig] = [
        SearchConfig(
            name="async_puct_rag_subgoal",
            pipeline_mode="async",
            batch_size=32,
            c_puct=1.5,
            use_transposition=True,
            use_subgoal_decomp=True,
            rag_method="hybrid_rrf_typefilter",
        ),
        SearchConfig(
            name="async_puct_rag_monolithic",
            pipeline_mode="async",
            batch_size=32,
            c_puct=1.5,
            use_transposition=True,
            use_subgoal_decomp=False,
            rag_method="hybrid_rrf_typefilter",
        ),
        SearchConfig(
            name="strong_baseline_sync_batched_dense",
            pipeline_mode="sync_batched",
            batch_size=32,
            c_puct=1.5,
            use_transposition=True,
            use_subgoal_decomp=False,
            rag_method="dense_biencoder",
        ),
        SearchConfig(
            name="dead_end_1_sync_1tactic",
            pipeline_mode="sync_1tactic",
            batch_size=1,
            c_puct=1.5,
            use_transposition=True,
            use_subgoal_decomp=False,
            rag_method="hybrid_rrf_typefilter",
        ),
        SearchConfig(
            name="dead_end_3_no_transposition",
            pipeline_mode="async",
            batch_size=32,
            c_puct=1.5,
            use_transposition=False,
            use_subgoal_decomp=False,
            rag_method="hybrid_rrf_typefilter",
        ),
        SearchConfig(
            name="dead_end_4a_puct_greedy_001",
            pipeline_mode="async",
            batch_size=32,
            c_puct=0.01,
            use_transposition=True,
            use_subgoal_decomp=False,
            rag_method="hybrid_rrf_typefilter",
        ),
        SearchConfig(
            name="dead_end_4b_puct_uniform_50",
            pipeline_mode="async",
            batch_size=32,
            c_puct=50.0,
            use_transposition=True,
            use_subgoal_decomp=False,
            rag_method="hybrid_rrf_typefilter",
        ),
    ]

    tier_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    tier_keys = list(DEFAULT_TIERS.keys())
    for t_idx, tier_name in enumerate(tier_keys):
        tier = DEFAULT_TIERS[tier_name]
        tier_results[tier_name] = {}

        for cfg in strategies:
            recall = recall_by_method[cfg.rag_method]
            solved_cnt = 0
            wall_sum = 0.0
            gpu_util_sum = 0.0
            uniq_sum = 0
            tt_hits_sum = 0
            trap_sum = 0
            tactics_sum = 0

            for t in range(n_trials):
                s = base_seed + 10000 * (t_idx + 1) + t
                if cfg.use_subgoal_decomp:
                    out = run_decomposed_async_puct(
                        tier=tier,
                        recall_at_k=recall,
                        cfg=cfg,
                        hw=hw,
                        budget_wall_s=budget_wall_s,
                        seed=s,
                    )
                else:
                    inst = ProofDAGInstance(tier=tier, recall_at_k=recall, seed=s)
                    out = run_puct_search(
                        instance=inst,
                        cfg=cfg,
                        hw=hw,
                        budget_wall_s=budget_wall_s,
                        seed=s + 500,
                    )
                solved_cnt += int(out.solved)
                wall_sum += out.wall_time_s
                gpu_util_sum += out.gpu_utilization
                uniq_sum += out.unique_states_expanded
                tt_hits_sum += out.transposition_hits
                trap_sum += out.trap_expansions
                tactics_sum += out.tactics_generated

            tier_results[tier_name][cfg.name] = {
                "pass_rate": solved_cnt / n_trials,
                "mean_wall_s": wall_sum / n_trials,
                "mean_gpu_util": gpu_util_sum / n_trials,
                "mean_unique_states": uniq_sum / n_trials,
                "mean_tt_hits": tt_hits_sum / n_trials,
                "mean_trap_expansions": trap_sum / n_trials,
                "mean_tactics_generated": tactics_sum / n_trials,
            }

        # Dead End 2: Flat Whole-Proof Best-of-N
        bon_recall = recall_by_method["hybrid_rrf_typefilter"]
        bon_solved = 0
        bon_wall = 0.0
        bon_util = 0.0
        for t in range(n_trials):
            s = base_seed + 90000 + 1000 * (t_idx + 1) + t
            out = run_flat_best_of_n(
                tier=tier,
                recall_at_k=bon_recall,
                hw=hw,
                budget_wall_s=budget_wall_s,
                seed=s,
            )
            bon_solved += int(out.solved)
            bon_wall += out.wall_time_s
            bon_util += out.gpu_utilization

        p_step = tier.effective_step_prob(bon_recall)
        tier_results[tier_name]["dead_end_2_flat_best_of_n"] = {
            "pass_rate": bon_solved / n_trials,
            "analytical_pass_at_128": analytical_best_of_n_pass_rate(p_step, tier.depth, 128),
            "single_sample_prob_p_pow_d": p_step ** tier.depth,
            "mean_wall_s": bon_wall / n_trials,
            "mean_gpu_util": bon_util / n_trials,
        }

    all_strategy_names = [s.name for s in strategies] + ["dead_end_2_flat_best_of_n"]
    portfolio_summary: Dict[str, Dict[str, float]] = {}
    for sname in all_strategy_names:
        w_pass = sum(
            DEFAULT_TIERS[tn].portfolio_weight * tier_results[tn][sname]["pass_rate"]
            for tn in DEFAULT_TIERS
        )
        w_wall = sum(
            DEFAULT_TIERS[tn].portfolio_weight * tier_results[tn][sname]["mean_wall_s"]
            for tn in DEFAULT_TIERS
        )
        w_util = sum(
            DEFAULT_TIERS[tn].portfolio_weight * tier_results[tn][sname]["mean_gpu_util"]
            for tn in DEFAULT_TIERS
        )
        portfolio_summary[sname] = {
            "weighted_pass_rate": w_pass,
            "weighted_wall_s": w_wall,
            "pass_per_gpu_second": w_pass / max(1e-6, w_wall),
            "weighted_gpu_util": w_util,
        }

    # Exact Subgoal-LogConcave-Allocator parity vs brute-force enumeration
    het_rates = [1.80, 0.55, 0.22]
    total_units = 24
    quantum_s = 0.25
    greedy_alloc, greedy_joint = allocate_subgoal_budget_greedy(het_rates, total_units, quantum_s)
    bf_alloc, bf_joint = bruteforce_subgoal_allocator(het_rates, total_units, quantum_s)
    uniform_alloc = [total_units // len(het_rates)] * len(het_rates)
    uniform_joint = math.prod(
        subgoal_solve_prob(r, b, quantum_s) for r, b in zip(het_rates, uniform_alloc)
    )
    subgoal_parity = {
        "rates": het_rates,
        "total_units": total_units,
        "quantum_s": quantum_s,
        "greedy_alloc": greedy_alloc,
        "bruteforce_alloc": bf_alloc,
        "greedy_joint_prob": greedy_joint,
        "bruteforce_joint_prob": bf_joint,
        "optimality_gap": abs(greedy_joint - bf_joint),
        "uniform_alloc": uniform_alloc,
        "uniform_joint_prob": uniform_joint,
        "greedy_vs_uniform_delta": greedy_joint - uniform_joint,
    }

    pipeline_analysis = {
        "gpu_batch_ridge": hw.gpu_batch_ridge(),
        "sync_1tactic_gpu_util": hw.sync_gpu_utilization(batch_size=1),
        "async_b32_w128_gpu_util": hw.async_pipeline_utilization(batch_size=32, cpu_workers=128),
        "async_b32_w64_gpu_util": hw.async_pipeline_utilization(batch_size=32, cpu_workers=64),
        "required_workers_b32": hw.required_workers_for_saturation(batch_size=32),
        "t_gpu_b1_ms": hw.gpu_batch_ms(1),
        "t_gpu_b32_ms": hw.gpu_batch_ms(32),
        "t_cpu_mean_ms": hw.cpu_verify_mean_ms,
    }

    # c_puct sweep on Competition tier (demonstrates U-shaped failure at both extremes)
    cpuct_sweep: Dict[str, float] = {}
    comp_tier = DEFAULT_TIERS["competition"]
    hyb_recall = recall_by_method["hybrid_rrf_typefilter"]
    for cp in (0.01, 0.25, 1.5, 5.0, 50.0):
        cfg_cp = SearchConfig(
            name=f"cpuct_{cp}",
            pipeline_mode="async",
            batch_size=32,
            c_puct=cp,
            use_transposition=True,
            use_subgoal_decomp=False,
            rag_method="hybrid_rrf_typefilter",
        )
        cnt = 0
        for t in range(n_trials):
            s = base_seed + 70000 + t
            inst = ProofDAGInstance(tier=comp_tier, recall_at_k=hyb_recall, seed=s)
            out = run_puct_search(inst, cfg_cp, hw, budget_wall_s, seed=s + 500)
            cnt += int(out.solved)
        cpuct_sweep[str(cp)] = cnt / n_trials

    return {
        "premise_retrieval": {k: asdict(v) for k, v in rag_metrics.items()},
        "pipeline_analysis": pipeline_analysis,
        "tier_results": tier_results,
        "portfolio_summary": portfolio_summary,
        "subgoal_allocator_parity": subgoal_parity,
        "cpuct_sweep_competition": cpuct_sweep,
    }


if __name__ == "__main__":
    import json

    res = run_full_benchmark()
    print(json.dumps(res, indent=2))
