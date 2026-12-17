"""Pathway D: Heterogeneous GPU Pool Co-Design & Cost-per-RL-Step Pareto Frontier.

Compares homogeneous colocated (veRL), homogeneous disaggregated streaming (StreamRL),
and heterogeneous disaggregated streaming pools (e.g. H20/MI300X/H200 decode + H100/B200 train)
at iso-hourly budget (~$384/hr, 8-GPU node granularity) using the Pathway A discrete-event engine.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from hardware_models import GPU_CATALOG
from pathway_a_cluster_sim import (
    ClusterConfig,
    run_colocated_verl,
    run_streaming_disaggregated,
)


def _node_rounded_gpus(budget_usd: float, gpu_name: str, min_gpus: int = 8) -> int:
    cost_per_node = 8.0 * GPU_CATALOG[gpu_name].hourly_cost_usd
    nodes = max(min_gpus // 8, int(round(budget_usd / cost_per_node)))
    return nodes * 8


def eval_hetero_pair_best_split(
    rollout_gpu: str,
    train_gpu: str,
    target_budget_usd: float,
    prompts_per_step: int = 64,
    group_size: int = 8,
    prompt_len: int = 512,
    pareto_alpha: float = 1.65,
    cross_pool_bw_factor: float = 0.85,
    tau_max: int = 2,
    seed: int = 42,
) -> Dict[str, object]:
    """Find the cost-optimal 8-GPU-node split for a (rollout_gpu, train_gpu) pair under target budget."""
    g_r = GPU_CATALOG[rollout_gpu]
    g_t = GPU_CATALOG[train_gpu]
    node_r_cost = 8.0 * g_r.hourly_cost_usd
    node_t_cost = 8.0 * g_t.hourly_cost_usd

    candidates: List[Dict[str, object]] = []
    max_t_nodes = max(1, int((target_budget_usd - node_r_cost) // node_t_cost))

    for t_nodes in range(1, max_t_nodes + 1):
        rem_budget = target_budget_usd - t_nodes * node_t_cost
        r_nodes = max(1, int(round(rem_budget / node_r_cost)))
        # Keep actual hourly spend within +-12% of target budget
        actual_cost = r_nodes * node_r_cost + t_nodes * node_t_cost
        if actual_cost > target_budget_usd * 1.12 or actual_cost < target_budget_usd * 0.85:
            continue

        n_r = r_nodes * 8
        n_t = t_nodes * 8
        cfg = ClusterConfig(
            n_gpus=n_r + n_t,
            gpu_name=train_gpu,
            prompts_per_step=prompts_per_step,
            group_size=group_size,
            prompt_len=prompt_len,
            n_steps=12,
            pareto_alpha=pareto_alpha,
            seed=seed,
        )
        res = run_streaming_disaggregated(
            cfg,
            tau_max=tau_max,
            gpu_rollout_spec=g_r,
            gpu_train_spec=g_t,
            n_rollout_gpus_override=n_r,
            n_train_gpus_override=n_t,
            cross_pool_bw_factor=cross_pool_bw_factor,
        )
        cost_per_step = actual_cost * (res["mean_step_s"] / 3600.0)
        candidates.append({
            "label": f"StreamRL: {rollout_gpu}(R) + {train_gpu}(T)",
            "arch": "hetero_stream" if rollout_gpu != train_gpu else "homo_stream",
            "rollout_gpu": rollout_gpu,
            "train_gpu": train_gpu,
            "n_rollout_gpus": n_r,
            "n_train_gpus": n_t,
            "hourly_cost_usd": actual_cost,
            "mean_step_s": res["mean_step_s"],
            "cost_per_rl_step_usd": cost_per_step,
            "steps_per_1000_usd": 1000.0 / max(cost_per_step, 1e-9),
            "eff_gpu_util_pct": res["eff_gpu_util_pct"],
            "reprefill_overhead_pct": res["reprefill_overhead_pct"],
            "mean_staleness": res["mean_staleness"],
        })

    if not candidates:
        raise RuntimeError(f"No valid node splits for {rollout_gpu}+{train_gpu} at ${target_budget_usd}/hr")

    best = min(candidates, key=lambda x: x["cost_per_rl_step_usd"])
    return best


def compute_pareto_frontier(points: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Return non-dominated points minimizing (mean_step_s, cost_per_rl_step_usd)."""
    sorted_pts = sorted(points, key=lambda p: (p["mean_step_s"], p["cost_per_rl_step_usd"]))
    frontier: List[Dict[str, object]] = []
    best_cost = float("inf")
    for p in sorted_pts:
        if p["cost_per_rl_step_usd"] < best_cost - 1e-9:
            frontier.append(p)
            best_cost = p["cost_per_rl_step_usd"]
    return frontier


def run_pathway_d_experiments() -> Dict[str, object]:
    """Run Pathway D iso-budget Pareto analysis + H20 re-prefill compute-cliff stress test."""
    target_budget = 384.0  # $/hr (128x H100 baseline)
    all_configs: List[Dict[str, object]] = []

    # 1. Homogeneous Colocated (veRL) baselines at ~$384/hr
    for gpu_name in ["H100", "H200", "B200", "MI300X"]:
        n_g = _node_rounded_gpus(target_budget, gpu_name)
        actual_cost = n_g * GPU_CATALOG[gpu_name].hourly_cost_usd
        cfg = ClusterConfig(
            n_gpus=n_g, gpu_name=gpu_name, prompts_per_step=64, group_size=8, n_steps=12, pareto_alpha=1.65, seed=42
        )
        res = run_colocated_verl(cfg)
        cost_per_step = actual_cost * (res["mean_step_s"] / 3600.0)
        all_configs.append({
            "label": f"veRL Colocated: {gpu_name}",
            "arch": "homo_colocated",
            "rollout_gpu": gpu_name,
            "train_gpu": gpu_name,
            "n_rollout_gpus": n_g,
            "n_train_gpus": n_g,
            "hourly_cost_usd": actual_cost,
            "mean_step_s": res["mean_step_s"],
            "cost_per_rl_step_usd": cost_per_step,
            "steps_per_1000_usd": 1000.0 / max(cost_per_step, 1e-9),
            "eff_gpu_util_pct": res["eff_gpu_util_pct"],
            "reprefill_overhead_pct": 0.0,
            "mean_staleness": 0.0,
        })

    # 2. Homogeneous Disaggregated Streaming (StreamRL) at ~$384/hr
    for gpu_name in ["H100", "H200", "B200"]:
        best = eval_hetero_pair_best_split(
            gpu_name, gpu_name, target_budget, cross_pool_bw_factor=1.0
        )
        all_configs.append(best)

    # 3. Heterogeneous Disaggregated Streaming (Decode-optimized Rollout + Compute-optimized Train)
    hetero_pairs = [
        ("H20", "B200", 0.75),     # Cross-fabric IB/RoCE penalty 0.75
        ("H20", "H100", 0.85),
        ("H200", "B200", 0.85),
        ("MI300X", "B200", 0.70),  # Cross-vendor RoCE penalty 0.70
    ]
    for r_gpu, t_gpu, bw_fac in hetero_pairs:
        best = eval_hetero_pair_best_split(
            r_gpu, t_gpu, target_budget, cross_pool_bw_factor=bw_fac
        )
        all_configs.append(best)

    # Reference baseline: veRL Colocated H100
    h100_verl = next(c for c in all_configs if c["label"] == "veRL Colocated: H100")
    for c in all_configs:
        c["cost_reduction_vs_h100_verl_pct"] = (
            100.0 * (h100_verl["cost_per_rl_step_usd"] - c["cost_per_rl_step_usd"]) / h100_verl["cost_per_rl_step_usd"]
        )
        c["speedup_vs_h100_verl"] = h100_verl["mean_step_s"] / c["mean_step_s"]

    pareto = compute_pareto_frontier(all_configs)

    # 4. Regime Failure Mode Test: Long-Prompt / Agentic Re-Prefill Compute Cliff on H20
    # When prompt_len grows from 512 -> 8192 -> 16384 (agentic RL with long tool logs),
    # H20's low 148 TFLOPS BF16 / 296 TFLOPS FP8 compute bottlenecks prefill & re-prefill!
    prefill_cliff_rows = []
    for p_len in [512, 4096, 8192, 16384]:
        h20_b200 = eval_hetero_pair_best_split(
            "H20", "B200", target_budget, prompt_len=p_len, cross_pool_bw_factor=0.75
        )
        h200_b200 = eval_hetero_pair_best_split(
            "H200", "B200", target_budget, prompt_len=p_len, cross_pool_bw_factor=0.85
        )
        b200_only = eval_hetero_pair_best_split(
            "B200", "B200", target_budget, prompt_len=p_len, cross_pool_bw_factor=1.0
        )
        prefill_cliff_rows.append({
            "prompt_len": p_len,
            "h20_b200_cost_usd": h20_b200["cost_per_rl_step_usd"],
            "h20_b200_reprefill_pct": h20_b200["reprefill_overhead_pct"],
            "h200_b200_cost_usd": h200_b200["cost_per_rl_step_usd"],
            "b200_homo_cost_usd": b200_only["cost_per_rl_step_usd"],
            "h20_advantage_vs_b200_pct": 100.0 * (b200_only["cost_per_rl_step_usd"] - h20_b200["cost_per_rl_step_usd"]) / b200_only["cost_per_rl_step_usd"],
        })

    return {
        "target_budget_usd_hr": target_budget,
        "all_configs": all_configs,
        "pareto_frontier": pareto,
        "h20_prefill_cliff": prefill_cliff_rows,
    }


if __name__ == "__main__":
    res = run_pathway_d_experiments()
    print("=== Pathway D: Iso-Budget (~$384/hr) RLVR Cost-per-Step Comparison ===")
    for c in sorted(res["all_configs"], key=lambda x: x["cost_per_rl_step_usd"]):
        print(
            f"{c['label']:32s} | GPUs={c['n_rollout_gpus']:3d}R/{c['n_train_gpus']:3d}T "
            f"| ${c['hourly_cost_usd']:5.0f}/hr | step={c['mean_step_s']:5.1f}s "
            f"| ${c['cost_per_rl_step_usd']:5.2f}/step ({c['cost_reduction_vs_h100_verl_pct']:+5.1f}% vs H100 veRL)"
        )
    print("\n=== Pareto Frontier (Step Latency vs Cost/Step) ===")
    for p in res["pareto_frontier"]:
        print(f"  * {p['label']:32s} | {p['mean_step_s']:5.1f}s | ${p['cost_per_rl_step_usd']:5.2f}/step")
    print("\n=== H20 Prefill/Re-Prefill Compute Cliff (Long-Prompt Agentic RL) ===")
    for r in res["h20_prefill_cliff"]:
        print(
            f"prompt={r['prompt_len']:5d} | H20+B200=${r['h20_b200_cost_usd']:5.2f} (reprefill {r['h20_b200_reprefill_pct']:4.1f}%) "
            f"| H200+B200=${r['h200_b200_cost_usd']:5.2f} | B200-homo=${r['b200_homo_cost_usd']:5.2f} "
            f"| H20 edge={r['h20_advantage_vs_b200_pct']:+5.1f}%"
        )
