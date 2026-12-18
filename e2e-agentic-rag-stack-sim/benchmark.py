"""Benchmark runner & summary report generator for e2e-agentic-rag-stack-sim."""

import json
import time
from typing import Dict

from params import WORKLOADS
from allocator import (
    default_stage_curves,
    solve_equal_split,
    solve_closed_form_beta1,
    solve_riskbudget_kkt,
)
from simulator import run_all_benchmarks


def print_kkt_allocation_report() -> Dict[str, dict]:
    """Benchmarks RiskBudget-AgentRAG KKT optimizer vs Equal-Budget Splitting."""
    report: Dict[str, dict] = {}
    print("=== 1. RiskBudget-AgentRAG: KKT Error-Budget Allocator vs Equal Split (eps_total=0.05) ===")
    for label, is_mm in [("Text+Code RAG (3 active stages)", False), ("Multimodal VQA RAG (4 active stages)", True)]:
        curves = default_stage_curves(is_multimodal=is_mm)
        eq = solve_equal_split(curves, 0.05)
        cf = solve_closed_form_beta1(curves, 0.05)
        kkt = solve_riskbudget_kkt(curves, 0.05)
        cost_saving_pct = (1.0 - kkt.total_cost / eq.total_cost) * 100.0
        print(f"\n  [{label}]")
        print(f"    Equal Split Cost/1K: ${eq.total_cost:.4f} | eps={eq.allocations}")
        print(f"    KKT Optimal Cost/1K: ${kkt.total_cost:.4f} (-{cost_saving_pct:.2f}%) | lam*={kkt.lam_star:.2f} | KKT_res={kkt.kkt_max_residual:.2e}")
        print(f"    KKT Allocation:      { {k: round(v, 5) for k, v in kkt.allocations.items()} }")
        print(f"    Closed-Form Parity:  |KKT - ClosedForm| = {abs(kkt.total_cost - cf.total_cost):.2e}")
        report[label] = {
            "equal_cost": round(eq.total_cost, 4),
            "kkt_cost": round(kkt.total_cost, 4),
            "cost_saving_pct": round(cost_saving_pct, 2),
            "kkt_residual": kkt.kkt_max_residual,
            "cf_parity_err": abs(kkt.total_cost - cf.total_cost),
            "kkt_alloc": {k: round(v, 6) for k, v in kkt.allocations.items()},
        }
    return report


def print_simulation_tables() -> Dict[str, Dict[str, dict]]:
    """Runs all 3 workloads x 8 stack configurations and prints formatted tables."""
    t0 = time.perf_counter()
    results = run_all_benchmarks(seed=20261218)
    elapsed = time.perf_counter() - t0
    out: Dict[str, Dict[str, dict]] = {}

    print(f"\n=== 2. End-to-End Multi-Turn Agentic Multimodal RAG Simulation ({elapsed:.2f}s) ===")
    for w_slug, w_res in results.items():
        w = WORKLOADS[w_slug]
        out[w_slug] = {}
        print(f"\n--- Workload: {w.name} (turns={w.turns}, SLO={w.slo_p99_ms:.0f} ms, OOD={w.ood_fraction*100:.0f}%) ---")
        header = f"{'Stack':<38} | {'p50 ms':>7} | {'p99 ms':>7} | {'$/1K':>7} | {'Ret/OCR':>7} | {'Acc':>6} | {'Silent':>6} | {'SLO%':>6}"
        print(header)
        print("-" * len(header))
        for s_slug, r in w_res.items():
            print(
                f"{s_slug:<38} | {r.p50_latency_ms:7.1f} | {r.p99_latency_ms:7.1f} | "
                f"{r.cost_per_1k_tasks:7.2f} | {r.retrieval_ocr_recall*100:6.2f}% | "
                f"{r.final_task_accuracy*100:5.2f}% | {r.silent_failure_rate*100:5.2f}% | "
                f"{r.slo_attainment*100:5.1f}%"
            )
            out[w_slug][s_slug] = {
                "p50_ms": round(r.p50_latency_ms, 2),
                "p99_ms": round(r.p99_latency_ms, 2),
                "mean_ms": round(r.mean_latency_ms, 2),
                "cost_per_1k": round(r.cost_per_1k_tasks, 3),
                "ret_ocr_recall": round(r.retrieval_ocr_recall, 4),
                "final_accuracy": round(r.final_task_accuracy, 4),
                "silent_failure_rate": round(r.silent_failure_rate, 4),
                "slo_attainment": round(r.slo_attainment, 4),
            }
    return out


if __name__ == "__main__":
    kkt_rep = print_kkt_allocation_report()
    sim_rep = print_simulation_tables()
    with open("e2e-agentic-rag-stack-sim/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump({"kkt_allocator": kkt_rep, "workloads": sim_rep}, f, indent=2)
    print("\nSaved e2e-agentic-rag-stack-sim/benchmark_results.json")
