"""
Deterministic verification entrypoint for `heterogeneous-gpu-pipeline-sched`.

Usage:
    python3 heterogeneous-gpu-pipeline-sched/verify.py

Checks:
  1. Exact mathematical invariants: uniform 1F1B bubble fraction (P-1)/(M+P-1)
     parity (<1e-12), total layer conservation, and 1F1B simulator vs analytical
     makespan bounds.
  2. Exact DP vs brute-force exhaustive optimality parity (8/8 cases, <1e-11 ms).
  3. Primary 8-stage mixed cluster (2xB200 + 3xH100 + 3xA100_80GB, Llama-70B):
     HetPipe-DP and HetPipe-DP-Adaptive strictly dominate uniform, homogeneous_fallback,
     and greedy_throughput while staying 100% HBM-feasible.
  4. Tight-HBM long-context OOM benchmark (2xB200 + 2xH100 + 2xA100_40GB, Llama-32B 8K):
     confirms uniform and memory-unaware greedy crash via HBM OOM while HetPipe-DP
     stays 100% HBM-feasible and beats homogeneous_fallback.
  5. Early-stage small-HBM graveyard test: confirms placing A100_40GB at stage 0
     causes OOM under uniform (281.7% HBM) and greedy (115.8% HBM), while descending
     greedy fits (98.2% HBM) and HetPipe-DP-auto achieves highest throughput.
  6. Inter-generation IB alignment: contiguous tier placement beats interleaved cuts.
  7. Canonical claim.json v1 schema validation (>= 3 NOT_PROMISING entries).
  8. Pure Lean 4 core compilation of `proofs.lean` (>= 6 theorems, 0 sorry, 0 Mathlib, 0 axioms).

Exits 0 on PASS, 1 on FAIL. Runtime budget: <20s on CPU.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import List, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from benchmarks import (  # noqa: E402
    run_dp_bruteforce_parity_suite,
    run_early_stage_small_hbm_graveyard,
    run_interconnect_alignment_benchmark,
    run_primary_mixed_cluster_benchmark,
    run_tight_hbm_oom_benchmark,
)
from simulator import simulate_1f1b_makespan  # noqa: E402


def _check(name: str, cond: bool, detail: str, results: List[Tuple[str, bool, str]]) -> None:
    results.append((name, bool(cond), detail))


def verify_analytical_and_sim_invariants(results: List[Tuple[str, bool, str]]) -> None:
    # 1. Exact uniform 1F1B bubble fraction (P - 1) / (M + P - 1) with zero P2P comm
    max_err = 0.0
    for P in (2, 4, 6, 8):
        for M in (P, 2 * P, 4 * P):
            T_fwd = 10.0
            T_bwd = 20.0
            T_stage = T_fwd + T_bwd
            sim_ms = simulate_1f1b_makespan([T_fwd] * P, [T_bwd] * P, [0.0] * (P - 1), M)
            expected_ms = (M + P - 1) * T_stage
            bubble_sim = 1.0 - (P * M * T_stage) / (P * sim_ms)
            bubble_exact = (P - 1) / (M + P - 1)
            max_err = max(max_err, abs(sim_ms - expected_ms), abs(bubble_sim - bubble_exact))

    _check(
        "uniform_1f1b_bubble_exact",
        max_err < 1e-12,
        f"max_err={max_err:.2e} across P in {{2,4,6,8}}, M in {{P,2P,4P}}",
        results,
    )

    # 2. Steady-state marginal microbatch step == max stage latency on heterogeneous pipeline
    fwd_h = [12.0, 15.0, 28.0, 10.0]
    bwd_h = [24.0, 30.0, 56.0, 20.0]  # stage 2 bottleneck = 84.0 ms
    p2p_h = [0.0, 0.0, 0.0]
    m16 = simulate_1f1b_makespan(fwd_h, bwd_h, p2p_h, 16)
    m17 = simulate_1f1b_makespan(fwd_h, bwd_h, p2p_h, 17)
    step_err = abs((m17 - m16) - 84.0)
    _check(
        "heterogeneous_steady_state_bottleneck",
        step_err < 1e-12,
        f"delta(M=17-16)={m17 - m16:.6f} ms vs bottleneck=84.0 ms (err={step_err:.2e})",
        results,
    )


def verify_dp_bruteforce_parity(results: List[Tuple[str, bool, str]]) -> None:
    parity = run_dp_bruteforce_parity_suite()
    n_pass = sum(1 for p in parity if p.exact_match)
    max_diff = max(p.abs_diff_ms for p in parity)
    _check(
        "dp_vs_bruteforce_exact_parity",
        n_pass == len(parity) and max_diff < 1e-11,
        f"{n_pass}/{len(parity)} exact matches, max_diff={max_diff:.2e} ms",
        results,
    )


def verify_primary_mixed_cluster(results: List[Tuple[str, bool, str]]) -> None:
    prim = run_primary_mixed_cluster_benchmark()
    u = prim["uniform"]
    h = prim["homogeneous_fallback"]
    g = prim["greedy_throughput"]
    d = prim["hetpipe_dp"]
    da = prim["hetpipe_dp_adaptive"]

    # Layer conservation check
    conservation_ok = all(sum(r.layers_per_stage) == 80 for r in prim.values())
    _check("primary_layer_conservation", conservation_ok, "all methods conserve L=80", results)

    # Dominance checks
    sp_u = u.sim_makespan_ms / d.sim_makespan_ms
    sp_h = h.sim_makespan_ms / d.sim_makespan_ms
    sp_g = g.sim_makespan_ms / d.sim_makespan_ms
    _check(
        "primary_hetpipe_dp_dominance",
        d.feasible and sp_u > 2.5 and sp_h > 1.5 and sp_g > 1.25,
        f"HetPipe-DP={d.sim_makespan_ms:.2f}ms ({d.throughput_tokens_per_s:.1f} tok/s): "
        f"{sp_u:.2f}x vs uniform, {sp_h:.2f}x vs homo, {sp_g:.2f}x vs greedy",
        results,
    )

    sp_adapt_u = u.sim_makespan_ms / da.sim_makespan_ms
    sp_adapt_h = h.sim_makespan_ms / da.sim_makespan_ms
    _check(
        "primary_hetpipe_dp_adaptive_gain",
        da.feasible and da.sim_makespan_ms < d.sim_makespan_ms and sp_adapt_u > 3.0,
        f"HetPipe-DP-Adaptive={da.sim_makespan_ms:.2f}ms (M={da.num_microbatches}, b={da.microbatch_size}, "
        f"{da.throughput_tokens_per_s:.1f} tok/s): {sp_adapt_u:.2f}x vs uniform, {sp_adapt_h:.2f}x vs homo",
        results,
    )

    # Graveyard F1 & F4 checks
    _check(
        "graveyard_f1_uniform_straggler_worse_than_homo",
        u.sim_makespan_ms > 1.7 * h.sim_makespan_ms,
        f"uniform={u.sim_makespan_ms:.2f}ms vs homo_fallback={h.sim_makespan_ms:.2f}ms ({u.sim_makespan_ms/h.sim_makespan_ms:.2f}x slower)",
        results,
    )


def verify_tight_hbm_oom(results: List[Tuple[str, bool, str]]) -> None:
    tight = run_tight_hbm_oom_benchmark()
    u = tight["uniform"]
    h = tight["homogeneous_fallback"]
    g = tight["greedy_throughput"]
    d = tight["hetpipe_dp"]

    _check(
        "graveyard_f2_greedy_oom_long_context",
        (not g.feasible) and len(g.oom_stages) >= 3 and g.max_mem_utilization > 1.40,
        f"greedy OOM on stages {list(g.oom_stages)} (peak_mem={g.max_mem_utilization*100:.1f}%)",
        results,
    )
    _check(
        "tight_hbm_uniform_oom",
        (not u.feasible) and u.max_mem_utilization > 1.90,
        f"uniform OOM on stages {list(u.oom_stages)} (peak_mem={u.max_mem_utilization*100:.1f}%)",
        results,
    )
    _check(
        "tight_hbm_hetpipe_dp_feasible_and_beats_homo",
        d.feasible and h.feasible and d.sim_makespan_ms < h.sim_makespan_ms and (h.sim_makespan_ms / d.sim_makespan_ms) > 1.35,
        f"HetPipe-DP={d.sim_makespan_ms:.2f}ms (mem={d.max_mem_utilization*100:.1f}%) vs "
        f"homo={h.sim_makespan_ms:.2f}ms ({h.sim_makespan_ms/d.sim_makespan_ms:.2f}x speedup)",
        results,
    )


def verify_early_stage_small_hbm_graveyard(results: List[Tuple[str, bool, str]]) -> None:
    res = run_early_stage_small_hbm_graveyard()
    au = res["ascending_uniform"]
    du = res["descending_uniform"]
    ag = res["ascending_greedy"]
    dg = res["descending_greedy"]
    dp = res["hetpipe_dp_auto"]

    _check(
        "graveyard_f3_early_stage_small_hbm_oom",
        (not au.feasible)
        and (au.max_mem_utilization > 2.5)
        and (au.max_mem_utilization > du.max_mem_utilization)
        and (not ag.feasible)
        and (0 in ag.oom_stages)
        and dg.feasible,
        f"asc_uniform={au.max_mem_utilization*100:.1f}% OOM vs desc_uniform={du.max_mem_utilization*100:.1f}%; "
        f"asc_greedy={ag.max_mem_utilization*100:.1f}% OOM(stage 0) vs desc_greedy={dg.max_mem_utilization*100:.1f}% OK",
        results,
    )
    _check(
        "early_stage_hetpipe_dp_beats_desc_greedy",
        dp.feasible and dp.sim_makespan_ms < dg.sim_makespan_ms and (dg.sim_makespan_ms / dp.sim_makespan_ms) > 1.35,
        f"HetPipe-DP={dp.sim_makespan_ms:.2f}ms vs desc_greedy={dg.sim_makespan_ms:.2f}ms ({dg.sim_makespan_ms/dp.sim_makespan_ms:.2f}x)",
        results,
    )


def verify_interconnect_alignment(results: List[Tuple[str, bool, str]]) -> None:
    ib = run_interconnect_alignment_benchmark()
    c = ib["contiguous_dp"]
    i = ib["interleaved_dp"]
    gain_pct = ((i.sim_makespan_ms - c.sim_makespan_ms) / i.sim_makespan_ms) * 100.0
    _check(
        "interconnect_contiguous_beats_interleaved",
        c.feasible and i.feasible and c.sim_makespan_ms < i.sim_makespan_ms,
        f"contiguous={c.sim_makespan_ms:.2f}ms vs interleaved={i.sim_makespan_ms:.2f}ms ({gain_pct:.2f}% faster)",
        results,
    )


def verify_claim_json(results: List[Tuple[str, bool, str]]) -> None:
    claim_path = os.path.join(_THIS_DIR, "claim.json")
    if not os.path.isfile(claim_path):
        _check("claim_json_schema", False, "claim.json missing", results)
        return
    with open(claim_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    req_top = {
        "schema_version",
        "lab",
        "audit_section",
        "verify_command",
        "exactness_contract",
        "claims",
    }
    top_ok = req_top.issubset(set(data.keys())) and data.get("schema_version") == "1.0"
    claims = data.get("claims", [])
    valid_verdicts = {"PROMISING", "MIXED", "NOT_PROMISING"}
    claims_ok = isinstance(claims, list) and len(claims) >= 6 and all(
        {"id", "pathway", "verdict", "metric", "regime"}.issubset(set(c.keys()))
        and c["verdict"] in valid_verdicts
        for c in claims
    )
    n_not_prom = sum(1 for c in claims if c.get("verdict") == "NOT_PROMISING")
    _check(
        "claim_json_schema",
        top_ok and claims_ok and n_not_prom >= 3,
        f"claims={len(claims)}, NOT_PROMISING={n_not_prom}, schema_v={data.get('schema_version')}",
        results,
    )


def verify_lean_proofs(results: List[Tuple[str, bool, str]]) -> None:
    proofs_path = os.path.join(_THIS_DIR, "proofs.lean")
    if not os.path.isfile(proofs_path):
        _check("lean_file_exists", False, "proofs.lean missing", results)
        return

    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    has_sorry = bool(re.search(r"\bsorry\b", code_only))
    has_mathlib = bool(re.search(r"\bimport\s+Mathlib", code_only))
    has_axiom = bool(re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE))
    n_theorems = len(re.findall(r"^\s*theorem\b", code_only, flags=re.MULTILINE))

    _check(
        "lean_pure_core_hygiene",
        (not has_sorry) and (not has_mathlib) and (not has_axiom) and (n_theorems >= 6),
        f"theorems={n_theorems}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        results,
    )

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.isfile(lean_bin):
        lean_bin = shutil.which("lean") or ""

    if not lean_bin:
        _check("lean_compile", False, "lean binary not found", results)
        return

    proc = subprocess.run(
        [lean_bin, proofs_path],
        capture_output=True,
        text=True,
        timeout=60,
    )
    ok = proc.returncode == 0
    detail = "exit=0" if ok else f"exit={proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}"
    _check("lean_compile", ok, detail, results)


def main() -> int:
    t0 = time.perf_counter()
    results: List[Tuple[str, bool, str]] = []

    verify_analytical_and_sim_invariants(results)
    verify_dp_bruteforce_parity(results)
    verify_primary_mixed_cluster(results)
    verify_tight_hbm_oom(results)
    verify_early_stage_small_hbm_graveyard(results)
    verify_interconnect_alignment(results)
    verify_claim_json(results)
    verify_lean_proofs(results)

    elapsed = time.perf_counter() - t0
    _check("runtime_budget_under_20s", elapsed < 20.0, f"elapsed={elapsed:.2f}s", results)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"=== heterogeneous-gpu-pipeline-sched verification ({passed}/{total} PASS, {elapsed:.2f}s) ===")
    for name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:44s} | {detail}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
