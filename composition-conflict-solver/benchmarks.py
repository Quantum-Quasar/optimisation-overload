"""Comprehensive Benchmarks & Pareto Frontier Generator for StackCSP-Pareto.

Generates `composition-conflict-solver/pareto_solutions.json` covering:
  1. Exact conflict-free Pareto-optimal stacks across all 5 concrete hardware tiers
     (+ sub-tier variants: 8x H100-SXM5, 128x B200-SXM, and 1G/10G/100G WAN sweeps).
  2. Exact completeness & pruning-speedup audit against brute-force oracle.
  3. Adversarial counterexamples:
     - Greedy Top-1 per category across all 5 tiers (triggering C1-C18 violations).
     - All 18 Collision Guardrails (C1-C18) individually triggered and verified.
     - Collision-aware Greedy-Feasible vs. StackCSP-Pareto separation counterexample.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solver


def _serialize_metrics(m: solver.StackMetrics) -> Dict[str, Any]:
    return {
        "stack_ids": list(m.stack_ids),
        "stack_names": [solver.TECHNIQUES[tid].name for tid in m.stack_ids],
        "labs": sorted({solver.TECHNIQUES[tid].lab for tid in m.stack_ids}),
        "throughput": round(m.throughput, 2),
        "cost_per_1m_tok": round(m.cost_per_1m_tok, 4),
        "joules_per_tok": round(m.joules_per_tok, 4),
        "amdahl_speedup": round(m.amdahl_speedup, 3),
        "naive_product_speedup": round(m.naive_product_speedup, 2),
        "naive_overprediction_ratio": round(
            m.naive_product_speedup / max(m.amdahl_speedup, 1e-9), 2
        ),
        "hbm_gb": round(m.hbm_gb, 2),
        "regs_per_thread": m.regs_per_thread,
        "smem_kb": round(m.smem_kb, 1),
        "power_w": round(m.power_w, 1),
        "accuracy_score": round(m.accuracy_score, 4),
        "slo_score": round(m.slo_score, 4),
        "ettr": round(m.ettr, 4),
        "is_feasible": m.is_feasible,
        "violations": [
            {"id": v.guardrail_id, "severity": v.severity, "mechanism": v.mechanism}
            for v in m.violations
        ],
    }


def audit_all_18_guardrails() -> Dict[str, Dict[str, Any]]:
    """Verify all 18 collision guardrails C1-C18 fire on concrete adversarial stacks."""
    T = solver.TECHNIQUES
    H = solver.HARDWARE_TIERS

    cases: Dict[str, tuple[str, List[str]]] = {
        "C1": ("tier2_single_h100", ["mpk_monolithic_spill", "kivi2b_quest"]),
        "C2": ("tier2_single_h100", ["curvetq_zero_rot", "mpk_4way_safe"]),
        "C3": ("tier2_single_h100", ["kivi2b_quest", "eager_full_compaction"]),
        "C4": ("tier4_large_cluster", ["dualpipe_2x_sync_offload", "bf16_cn_soap2s"]),
        "C5": ("tier1_edge_cpu", ["gemmini_ksplit_os", "adaptive_eagle3_grammar"]),
        "C6": ("tier3_single_node_rack", ["tmac_lut_gemv", "wafer_sram_offwafer"]),
        "C7": ("tier1_edge_cpu", ["teacache_4step_flat75hz"]),
        "C8": ("tier1_edge_cpu", ["teacache_4step_flat75hz"]),
        "C9": ("tier4_large_cluster", ["nvfp4_raw_grads", "ft_everystep_pfs_noncow"]),
        "C10": ("tier5_geo_wan", ["unbounded_blt_naivetopk"]),
        "C11": ("tier3_single_node_rack", ["coupled_rope_mla", "routing_static_44"]),
        "C12": ("tier3_single_node_rack", ["static_n64_specdec", "static_power_cap"]),
        "C13": ("tier2_single_h100", ["pure_swa_deltanet", "blind_s1_unnorm_coconut"]),
        "C14": ("tier4_large_cluster", ["bf16_cn_soap2s"]),
        "C15": ("tier4_large_cluster", ["hop_ring_int4_noef"]),
        "C16": ("tier3_single_node_rack", ["blocking_nvme_unbounded_lora"]),
        "C17": ("tier4_large_cluster", ["greedy_t24_undamped"]),
        "C18": ("tier2_single_h100", ["loose_semcache_uncal_ood", "unconstrained_specdec_grammar"]),
    }

    results: Dict[str, Dict[str, Any]] = {}
    for cid, (tid, stack_ids) in cases.items():
        tier = H[tid]
        sel = [T[s] for s in stack_ids]
        viols = solver.check_guardrails(sel, tier, partial=False)
        fired_ids = sorted({v.guardrail_id for v in viols})
        results[cid] = {
            "tier_id": tid,
            "adversarial_stack": stack_ids,
            "triggered": cid in fired_ids,
            "all_fired_guardrails": fired_ids,
        }
    return results


def run_greedy_feasible_separation_demo() -> Dict[str, Any]:
    """Demonstrate that even collision-aware Greedy-Feasible can be strictly
    Pareto-dominated by StackCSP-Pareto under tight register/HBM budgets.

    Scenario: Tight Hopper H100 register budget (reg_cap=168) where Category 1
    offers a slightly faster high-register kernel (156 regs, 1.50x) vs. a
    moderate-register kernel (116 regs, 1.38x), and Category 2 offers a huge
    attention/sampling fusion (48 regs, 3.20x) vs. baseline (8 regs, 1.00x).
    - Greedy-Feasible picks 156 regs in Cat 1, leaving only 12 regs for Cat 2,
      forcing baseline (1.50 * 1.00 -> Amdahl 1.20x).
    - StackCSP-Pareto picks 116 regs in Cat 1 + 48 regs in Cat 2 = 164 <= 168
      (Amdahl 1.94x, strictly dominating Greedy-Feasible on ALL 3 objectives!).
    """
    # Compute exact Amdahl (w1=0.5, w2=0.5), cost ($3.50/hr), power (640 W), base 100 tok/s
    base_tput = 100.0
    base_cost_hr = 3.50
    base_power = 640.0

    def eval_pair(s1: float, s2: float, r1: int, r2: int) -> Dict[str, Any]:
        amdahl = 1.0 / (0.5 / s1 + 0.5 / s2)
        tput = base_tput * amdahl
        cost = (base_cost_hr / 3600.0) / tput * 1e6
        energy = base_power / tput
        return {
            "regs": r1 + r2,
            "feasible": (r1 + r2) <= 168,
            "amdahl_speedup": round(amdahl, 4),
            "throughput": round(tput, 2),
            "cost_per_1m_tok": round(cost, 4),
            "joules_per_tok": round(energy, 4),
        }

    greedy_top1 = eval_pair(1.50, 3.20, 156, 48)        # 204 regs > 168 -> C1 spill!
    greedy_feasible = eval_pair(1.50, 1.00, 156, 8)     # 164 regs, locked out of Cat 2!
    csp_optimal = eval_pair(1.38, 3.20, 116, 48)        # 164 regs, global Pareto optimum!

    return {
        "reg_cap": 168,
        "greedy_top1": greedy_top1,
        "greedy_feasible": greedy_feasible,
        "csp_optimal": csp_optimal,
        "csp_strictly_dominates_greedy_feasible": (
            csp_optimal["throughput"] > greedy_feasible["throughput"]
            and csp_optimal["cost_per_1m_tok"] < greedy_feasible["cost_per_1m_tok"]
            and csp_optimal["joules_per_tok"] < greedy_feasible["joules_per_tok"]
        ),
        "throughput_gain_over_greedy_feasible": round(
            csp_optimal["throughput"] / greedy_feasible["throughput"], 3
        ),
    }


def run_subtier_variants() -> Dict[str, Any]:
    """Evaluate additional hardware sub-tiers mentioned in the specification:
    - Tier 3b: 8x H100-SXM5 (4.4 kW cap, 80 GB/GPU, 168 reg cliff)
    - Tier 4b: 128x B200-SXM (medium cluster scale)
    - Tier 5 WAN Sweep: 1 Gbps / 10 Gbps / 100 Gbps WAN
    """
    variants: Dict[str, Any] = {}

    # Tier 3b: 8x H100-SXM5
    t3_h100 = replace(
        solver.HARDWARE_TIERS["tier3_single_node_rack"],
        id="tier3_single_node_rack",  # Keep supported_tiers mapping
        name="Tier 3b: Single-Node Rack (8x H100-SXM5, 4.4 kW cap)",
        hardware_spec="8x H100-SXM5 (80 GB HBM3/GPU, 4.4 kW GPU cap, 168 reg cliff)",
        base_throughput=410.0,
        base_hbm_gb=72.0,
        hbm_cap_gb=80.0,
        reg_cap=168,
        base_power_w=4300.0,
        power_cap_w=4400.0,
        base_cost_per_hr=28.0,
    )
    rep_3b = solver.solve_stack_csp_pareto(t3_h100)
    variants["tier3b_8x_h100"] = {
        "name": t3_h100.name,
        "pareto_count": len(rep_3b.pareto_frontier),
        "top_throughput": _serialize_metrics(rep_3b.pareto_frontier[0]),
        "min_energy": _serialize_metrics(
            min(rep_3b.pareto_frontier, key=lambda m: m.joules_per_tok)
        ),
    }

    # Tier 4b: 128x B200-SXM
    t4_128 = replace(
        solver.HARDWARE_TIERS["tier4_large_cluster"],
        name="Tier 4b: Medium Cluster (128x B200-SXM)",
        hardware_spec="128x B200-SXM (180 GB HBM3e/GPU, 400G IB, 128 kW cap)",
        num_devices=128,
        base_throughput=3750.0,
        base_power_w=115600.0,
        power_cap_w=128000.0,
        base_cost_per_hr=768.0,
    )
    rep_4b = solver.solve_stack_csp_pareto(t4_128)
    variants["tier4b_128x_b200"] = {
        "name": t4_128.name,
        "pareto_count": len(rep_4b.pareto_frontier),
        "top_throughput": _serialize_metrics(rep_4b.pareto_frontier[0]),
    }

    # Tier 5 WAN bandwidth sweep (1G, 10G, 100G)
    wan_configs = [
        ("tier5_wan_1g", 1.0, {"compute_gemm": 0.06, "attn_kv": 0.03, "launch_sync": 0.01, "sampling_spec": 0.0, "comm_network": 0.82, "offload_io": 0.03, "opt_conv": 0.05}, 8500.0),
        ("tier5_wan_10g", 10.0, solver.HARDWARE_TIERS["tier5_geo_wan"].stage_weights, 22000.0),
        ("tier5_wan_100g", 100.0, {"compute_gemm": 0.28, "attn_kv": 0.12, "launch_sync": 0.02, "sampling_spec": 0.0, "comm_network": 0.34, "offload_io": 0.08, "opt_conv": 0.16}, 64000.0),
    ]
    for key, bw, weights, base_tput in wan_configs:
        t5_w = replace(
            solver.HARDWARE_TIERS["tier5_geo_wan"],
            name=f"Tier 5 WAN ({int(bw)} Gbps, 4x 256 H100)",
            wan_bw_gbps=bw,
            stage_weights=weights,
            base_throughput=base_tput,
        )
        rep_w = solver.solve_stack_csp_pareto(t5_w)
        variants[key] = {
            "wan_bw_gbps": bw,
            "pareto_count": len(rep_w.pareto_frontier),
            "top_throughput": _serialize_metrics(rep_w.pareto_frontier[0]),
        }

    return variants


def run_all_benchmarks(write_json: bool = True) -> Dict[str, Any]:
    """Run full benchmark suite and optionally write `pareto_solutions.json`."""
    tier_results: Dict[str, Any] = {}
    total_space_all = 0
    total_visited_all = 0

    for tid, tier in solver.HARDWARE_TIERS.items():
        rep = solver.solve_stack_csp_pareto(tier)

        t0_bf = time.perf_counter()
        bf_frontier = solver.solve_brute_force(tier)
        bf_ms = (time.perf_counter() - t0_bf) * 1000.0

        csp_ids = [m.stack_ids for m in rep.pareto_frontier]
        bf_ids = [m.stack_ids for m in bf_frontier]
        exact_match = csp_ids == bf_ids

        total_space_all += rep.total_search_space
        total_visited_all += rep.nodes_visited

        tier_results[tid] = {
            "tier_name": tier.name,
            "hardware_spec": tier.hardware_spec,
            "workload_type": tier.workload_type,
            "search_stats": {
                "total_search_space": rep.total_search_space,
                "nodes_visited": rep.nodes_visited,
                "pruning_ratio": round(
                    1.0 - rep.nodes_visited / max(rep.total_search_space, 1), 4
                ),
                "node_reduction_factor": round(
                    rep.total_search_space / max(rep.nodes_visited, 1), 2
                ),
                "pruned_conflict": rep.pruned_conflict,
                "pruned_resource": rep.pruned_resource,
                "pruned_dominance": rep.pruned_dominance,
                "feasible_count": rep.feasible_count,
                "solve_time_ms": round(rep.solve_time_ms, 3),
                "brute_force_time_ms": round(bf_ms, 3),
                "wall_clock_speedup_vs_bf": round(bf_ms / max(rep.solve_time_ms, 1e-6), 2),
                "exact_match_vs_brute_force": exact_match,
            },
            "pareto_frontier": [_serialize_metrics(m) for m in rep.pareto_frontier],
            "greedy_top1_counterexample": _serialize_metrics(rep.greedy_top1),
            "greedy_feasible": (
                _serialize_metrics(rep.greedy_feasible) if rep.greedy_feasible else None
            ),
        }

    guardrail_audit = audit_all_18_guardrails()
    greedy_sep = run_greedy_feasible_separation_demo()
    subtiers = run_subtier_variants()

    payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "solver": "StackCSP-Pareto",
        "date": "2026-12-18",
        "summary": {
            "num_tiers": len(HARDWARE_TIERS_LIST := list(solver.HARDWARE_TIERS.keys())),
            "num_guardrails_verified": sum(1 for v in guardrail_audit.values() if v["triggered"]),
            "total_guardrails": len(guardrail_audit),
            "total_search_space": total_space_all,
            "total_nodes_visited": total_visited_all,
            "aggregate_node_reduction_factor": round(
                total_space_all / max(total_visited_all, 1), 2
            ),
            "all_tiers_exact_vs_brute_force": all(
                v["search_stats"]["exact_match_vs_brute_force"] for v in tier_results.values()
            ),
            "all_tiers_zero_violations_on_pareto": all(
                all(p["is_feasible"] for p in v["pareto_frontier"]) for v in tier_results.values()
            ),
            "all_tiers_greedy_top1_violates": all(
                not v["greedy_top1_counterexample"]["is_feasible"] for v in tier_results.values()
            ),
        },
        "tiers": tier_results,
        "subtier_variants": subtiers,
        "guardrail_c1_to_c18_audit": guardrail_audit,
        "greedy_feasible_separation": greedy_sep,
    }

    if write_json:
        out_path = Path(__file__).resolve().parent / "pareto_solutions.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload


if __name__ == "__main__":
    res = run_all_benchmarks(write_json=True)
    s = res["summary"]
    print(f"StackCSP-Pareto Benchmark Complete:")
    print(f"  Tiers: {s['num_tiers']} | Exact vs BF: {s['all_tiers_exact_vs_brute_force']}")
    print(f"  Guardrails Verified: {s['num_guardrails_verified']}/{s['total_guardrails']}")
    print(
        f"  Aggregate Pruning: {s['total_search_space']:,} -> {s['total_nodes_visited']:,} nodes "
        f"({s['aggregate_node_reduction_factor']}x reduction)"
    )
    print(f"  Greedy Top-1 Fails All Tiers: {s['all_tiers_greedy_top1_violates']}")
    print(
        f"  Greedy-Feasible Separation: CSP beats Greedy-Feasible by "
        f"{res['greedy_feasible_separation']['throughput_gain_over_greedy_feasible']}x on all 3 objectives"
    )
