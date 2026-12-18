"""Deterministic 1,000-turn benchmark runner for long-horizon-agent-memory-gc."""

from __future__ import annotations

import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from memory_models import (
    AdaptiveDecayHazardGC,
    AppendOnlyMemory,
    CostModel,
    EpochGCTriTierMem,
    PerTurnCompactionMemory,
    PeriodicSummaryRAG,
    PolicyResult,
    RollingFIFOMemory,
    UnversionedVectorRAG,
    compute_optimal_epoch,
    generate_trajectory,
    standard_workloads,
    theoretical_epoch_metrics,
)


def run_all_benchmarks(cost_model: CostModel | None = None) -> Dict[str, List[PolicyResult]]:
    cm = cost_model or CostModel()
    _, e_opt = compute_optimal_epoch(cm.c_gc, cm.alpha, 1200.0, cm.r_star)
    results: Dict[str, List[PolicyResult]] = {}

    for spec in standard_workloads():
        traj = generate_trajectory(spec)
        policies = [
            EpochGCTriTierMem(epoch_len=e_opt),
            AdaptiveDecayHazardGC(
                w_max=19_200,
                max_epoch_len=24,
                shift_cosine_thresh=0.55,
                sim_band_delta=0.22,
                decay_lambda=0.015,
            ),
            PeriodicSummaryRAG(epoch_len=e_opt, summary_drop_prob=0.04, seed=777),
            AppendOnlyMemory(),
            RollingFIFOMemory(window_turns=16),
            UnversionedVectorRAG(epoch_len=e_opt),
            PerTurnCompactionMemory(summary_drop_prob=0.02, seed=888),
        ]
        results[spec.name] = [p.run(traj, cm, spec.name) for p in policies]

    return results


def run_epoch_sweep(cost_model: CostModel | None = None) -> List[Dict[str, float]]:
    """Sweep epoch length E in {1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64} on W1."""
    cm = cost_model or CostModel()
    spec = standard_workloads()[0]
    traj = generate_trajectory(spec)
    sweep_rows: List[Dict[str, float]] = []
    for e_len in [1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64]:
        res = EpochGCTriTierMem(epoch_len=e_len, name=f"EpochGC(E={e_len})").run(traj, cm, spec.name)
        th = theoretical_epoch_metrics(
            horizon=1000,
            epoch_len=e_len,
            l_pin=cm.l_sys + 16 * 50,
            l_ret=cm.top_k * cm.l_ret_per_item,
            w_mean=1200,
            alpha=cm.alpha,
            c_gc=cm.c_gc,
        )
        sweep_rows.append({
            "E": float(e_len),
            "sim_eff_tokens": res.total_effective_tokens,
            "theory_eff_tokens": th["total_effective_tokens"],
            "sim_hit_rate": res.prefix_hit_rate,
            "theory_hit_rate": th["prefix_hit_rate"],
            "sim_cost_usd": res.total_cost_usd,
        })
    return sweep_rows


def print_summary() -> None:
    cm = CostModel()
    e_cont, e_opt = compute_optimal_epoch(cm.c_gc, cm.alpha, 1200.0, cm.r_star)
    print(f"Analytical Optimal Epoch E* = {e_cont:.2f} -> E_opt = {e_opt} (guardrail R* = {cm.r_star})")
    all_res = run_all_benchmarks(cm)
    for wname, rows in all_res.items():
        print(f"\n=== Workload: {wname} ===")
        header = (
            f"{'Policy':<38} | {'RawTok(M)':>9} | {'Cost($)':>7} | {'Hit%':>6} | "
            f"{'PeakCtx':>9} | {'OOM@T':>5} | {'C-Rec%':>6} | {'Stale%':>6} | {'FAcc%':>6}"
        )
        print(header)
        print("-" * len(header))
        for r in rows:
            oom_s = str(r.oom_turn) if r.oom_turn is not None else "None"
            print(
                f"{r.policy_name:<38} | {r.total_raw_tokens / 1e6:9.2f} | "
                f"{r.total_cost_usd:7.2f} | {r.prefix_hit_rate * 100:6.2f} | "
                f"{r.peak_context_tokens:9d} | {oom_s:>5} | "
                f"{r.constraint_recall * 100:6.2f} | {r.stale_fact_rate * 100:6.2f} | "
                f"{r.fact_accuracy * 100:6.2f}"
            )

    print("\n=== Epoch Length Sensitivity Sweep (W1_Coding_1000T_Clean) ===")
    sweep = run_epoch_sweep(cm)
    for row in sweep:
        print(
            f"E={int(row['E']):2d} | SimEff={row['sim_eff_tokens']/1e6:6.3f}M "
            f"(Theory={row['theory_eff_tokens']/1e6:6.3f}M) | "
            f"SimHit={row['sim_hit_rate']*100:5.2f}% (Theory={row['theory_hit_rate']*100:5.2f}%) | "
            f"Cost=${row['sim_cost_usd']:5.2f}"
        )


if __name__ == "__main__":
    print_summary()
