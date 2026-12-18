"""Benchmark & Audit Harness for `frontier-composition-solver-v2` (StackCSP-MINLP-v2).

Runs all 6 2027+ hardware tiers and audits:
  1. 100% exact Pareto frontier parity vs. exhaustive brute-force MINLP oracle.
  2. 0 guardrail violations across all 28 Collision Guardrails (C1-C28) and all
     hardware/quality caps on every emitted Pareto-optimal stack.
  3. Individual verification of all 28 Collision Guardrails (C1-C28).
  4. Strict dominance of StackCSP-MINLP-v2 over both:
     (a) Unconstrained Greedy Top-1 (fails 6/6 hardware tiers with C1-C28 collisions).
     (b) Discrete-Only Fixed-Parameter Pareto frontier (u_fixed = (1.0, 2.0, 0.5)).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
import json

from solver_v2 import (
    FIXED_CONTINUOUS_PARAMS,
    HARDWARE_TIERS_V2,
    StackMetricsV2,
    dominates_v2,
    solve_brute_force_minlp_v2,
    solve_stack_csp_minlp_v2,
    verify_all_28_guardrails,
)

LAB_DIR = Path(__file__).resolve().parent


def _frontier_signature(frontier: List[StackMetricsV2]) -> List[Tuple[Tuple[str, ...], float, float, float]]:
    return [
        (
            m.stack_ids,
            round(m.throughput, 4),
            round(m.cost_per_1m_tok, 6),
            round(m.joules_per_tok, 6),
        )
        for m in frontier
    ]


def _serialize_metric(m: StackMetricsV2) -> Dict[str, Any]:
    return {
        "stack_ids": list(m.stack_ids),
        "profile": m.profile,
        "continuous_params": {
            "dvfs_freq": m.continuous_params.dvfs_freq,
            "staleness_tau": m.continuous_params.staleness_tau,
            "batch_ratio": m.continuous_params.batch_ratio,
        },
        "throughput": round(m.throughput, 3),
        "cost_per_1m_tok": round(m.cost_per_1m_tok, 5),
        "joules_per_tok": round(m.joules_per_tok, 5),
        "amdahl_speedup": round(m.amdahl_speedup, 4),
        "naive_product_speedup": round(m.naive_product_speedup, 2),
        "hbm_gb": round(m.hbm_gb, 2),
        "regs_per_thread": m.regs_per_thread,
        "smem_kb": round(m.smem_kb, 1),
        "tmem_cols": m.tmem_cols,
        "power_w": round(m.power_w, 1),
        "accuracy_score": round(m.accuracy_score, 4),
        "slo_score": round(m.slo_score, 4),
        "ettr": round(m.ettr, 4),
        "violations": [v.guardrail_id for v in m.violations],
    }


def run_all_benchmarks_v2(write_json: bool = True) -> Dict[str, Any]:
    """Run StackCSP-MINLP-v2 across all 6 hardware tiers and audit every invariant."""
    guardrail_checks = verify_all_28_guardrails()
    num_guardrails_verified = sum(1 for v in guardrail_checks.values() if v)

    tier_results: Dict[str, Any] = {}
    total_space = 0
    total_nodes = 0
    all_exact = True
    all_zero_viol = True
    all_greedy_fail = True
    all_minlp_strictly_dom = True

    for tid, tier in HARDWARE_TIERS_V2.items():
        report = solve_stack_csp_minlp_v2(tier)
        oracle = solve_brute_force_minlp_v2(tier)

        sig_csp = _frontier_signature(report.pareto_frontier)
        sig_oracle = _frontier_signature(oracle)
        exact_parity = sig_csp == sig_oracle
        zero_viol = all(m.is_feasible for m in report.pareto_frontier) and len(report.pareto_frontier) > 0
        greedy_violates = not report.greedy_top1.is_feasible

        all_exact = all_exact and exact_parity
        all_zero_viol = all_zero_viol and zero_viol
        all_greedy_fail = all_greedy_fail and greedy_violates
        all_minlp_strictly_dom = all_minlp_strictly_dom and report.minlp_strictly_dominates_discrete

        total_space += report.total_search_space
        total_nodes += report.nodes_visited

        # Quantify max-throughput, min-cost, and min-energy gains over discrete-only optimum
        best_minlp_tput = max(m.throughput for m in report.pareto_frontier)
        best_disc_tput = max(m.throughput for m in report.discrete_only_frontier)
        best_minlp_cost = min(m.cost_per_1m_tok for m in report.pareto_frontier)
        best_disc_cost = min(m.cost_per_1m_tok for m in report.discrete_only_frontier)
        best_minlp_energy = min(m.joules_per_tok for m in report.pareto_frontier)
        best_disc_energy = min(m.joules_per_tok for m in report.discrete_only_frontier)

        tput_gain_pct = (best_minlp_tput / best_disc_tput - 1.0) * 100.0
        cost_cut_pct = (1.0 - best_minlp_cost / best_disc_cost) * 100.0
        energy_cut_pct = (1.0 - best_minlp_energy / best_disc_energy) * 100.0

        tier_results[tid] = {
            "tier_name": tier.name,
            "hardware_spec": tier.hardware_spec,
            "total_search_space": report.total_search_space,
            "nodes_visited": report.nodes_visited,
            "node_reduction_factor": round(report.total_search_space / max(report.nodes_visited, 1), 2),
            "pruned_conflict": report.pruned_conflict,
            "pruned_resource": report.pruned_resource,
            "pruned_dominance": report.pruned_dominance,
            "feasible_discrete_count": report.feasible_discrete_count,
            "pareto_count": len(report.pareto_frontier),
            "oracle_pareto_count": len(oracle),
            "exact_vs_brute_force": exact_parity,
            "zero_violations_on_pareto": zero_viol,
            "greedy_top1_violates": greedy_violates,
            "minlp_strictly_dominates_discrete": report.minlp_strictly_dominates_discrete,
            "minlp_vs_discrete_fixed": {
                "fixed_params": list(FIXED_CONTINUOUS_PARAMS),
                "max_tput_gain_pct": round(tput_gain_pct, 2),
                "min_cost_cut_pct": round(cost_cut_pct, 2),
                "min_energy_cut_pct": round(energy_cut_pct, 2),
            },
            "pareto_frontier": [_serialize_metric(m) for m in report.pareto_frontier],
            "discrete_only_frontier": [_serialize_metric(m) for m in report.discrete_only_frontier],
            "greedy_top1": _serialize_metric(report.greedy_top1),
        }

    summary = {
        "num_tiers": len(HARDWARE_TIERS_V2),
        "num_guardrails_total": 28,
        "num_guardrails_verified": num_guardrails_verified,
        "all_tiers_exact_vs_brute_force": all_exact,
        "all_tiers_zero_violations_on_pareto": all_zero_viol,
        "all_tiers_greedy_top1_violates": all_greedy_fail,
        "all_tiers_minlp_strictly_dominates_discrete": all_minlp_strictly_dom,
        "total_search_space": total_space,
        "total_nodes_visited": total_nodes,
        "aggregate_node_reduction_factor": round(total_space / max(total_nodes, 1), 2),
    }

    output = {
        "summary": summary,
        "guardrails_c1_to_c28": guardrail_checks,
        "tiers": tier_results,
    }

    if write_json:
        out_path = LAB_DIR / "pareto_solutions_v2.json"
        out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    return output


if __name__ == "__main__":
    res = run_all_benchmarks_v2(write_json=True)
    s = res["summary"]
    print(json.dumps(s, indent=2))
    for tid, tr in res["tiers"].items():
        mv = tr["minlp_vs_discrete_fixed"]
        g = tr["greedy_top1"]
        p0 = tr["pareto_frontier"][0]
        print(
            f"[{tid}] space={tr['total_search_space']} -> nodes={tr['nodes_visited']} "
            f"({tr['node_reduction_factor']}x) | pareto={tr['pareto_count']} exact={tr['exact_vs_brute_force']} "
            f"| MINLP vs Disc: +{mv['max_tput_gain_pct']}% tput, -{mv['min_cost_cut_pct']}% cost, "
            f"-{mv['min_energy_cut_pct']}% J/tok | Greedy viol={g['violations']} | Top Amdahl={p0['amdahl_speedup']}x"
        )
