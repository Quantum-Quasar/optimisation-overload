"""Deterministic end-to-end verifier for tool-graph-parallel-sched (<20s, exits 0)."""

from __future__ import annotations

import json
import pathlib
import sys
import time
import numpy as np

# Ensure local imports work regardless of CWD
HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from workloads import (
    LatencyModel,
    build_chain_dag,
    build_fanout_mapreduce_dag,
    build_diamond_dag,
    build_conditional_branch_dag,
    sample_gilbert_elliott_bursts,
)
from scheduler import (
    graham_list_bounds,
    asymmetric_fanout_fifo_vs_cp_bound,
    speculative_breakeven_confidence,
    speculative_queue_stability_threshold,
    sample_dag_durations,
    simulate_dag_schedule,
    simulate_conditional_speculation_queue,
)
from semantic_cache import (
    sweep_semantic_thresholds,
    dag_silent_error_prob,
    exact_cached_latency_ms,
)
from retry_hedging import (
    metastable_fixed_points,
    retry_budget_stability_bound,
    simulate_transient_burst_retries,
    simulate_hedged_requests,
)


def assert_close(actual: float, expected: float, tol: float, label: str) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(
            f"[FAIL] {label}: actual={actual:.6f}, expected={expected:.6f}, tol={tol}"
        )


def run_verification() -> None:
    t0 = time.perf_counter()
    claim = json.loads((HERE / "claim.json").read_text())
    vc = claim["verified_claims"]

    # ------------------------------------------------------------------
    # 1. Critical-Path & List Scheduling on Asymmetric Fan-Out & Diamond
    # ------------------------------------------------------------------
    dag_fo = build_fanout_mapreduce_dag(
        num_short=6, short_ms=100.0, long_ms=600.0, llm_ms=200.0, tool_dist="deterministic"
    )
    durs_fo = {nid: n.latency.mean_ms for nid, n in dag_fo.nodes.items()}
    r_seq = simulate_dag_schedule(dag_fo, durs_fo, "sequential_react", concurrency_cap=3)
    r_fifo = simulate_dag_schedule(dag_fo, durs_fo, "static_llmcompiler_fifo", concurrency_cap=3)
    r_cp = simulate_dag_schedule(dag_fo, durs_fo, "cp_heft", concurrency_cap=3)
    fo_fifo, fo_cp, fo_stage_sp = asymmetric_fanout_fifo_vs_cp_bound(6, 100.0, 600.0, 3)
    gb = graham_list_bounds(dag_fo, concurrency_cap=3, durations=durs_fo)

    assert gb.lower_bound_ms - 1e-6 <= r_cp.makespan_ms <= gb.upper_bound_ms + 1e-6
    assert_close(r_seq.makespan_ms, vc["fanout_det_c3_seq_ms"], 1e-6, "fanout seq ms")
    assert_close(r_fifo.makespan_ms, vc["fanout_det_c3_fifo_ms"], 1e-6, "fanout fifo ms")
    assert_close(r_cp.makespan_ms, vc["fanout_det_c3_cp_heft_ms"], 1e-6, "fanout cp_heft ms")
    assert_close(r_fifo.makespan_ms - 400.0, fo_fifo, 1e-6, "fanout fifo stage exact bound")
    assert_close(r_cp.makespan_ms - 400.0, fo_cp, 1e-6, "fanout cp stage exact bound")
    assert_close(r_seq.makespan_ms / r_cp.makespan_ms, vc["fanout_det_c3_cp_vs_seq_speedup"], 1e-3, "cp vs seq")
    assert_close(r_fifo.makespan_ms / r_cp.makespan_ms, vc["fanout_det_c3_cp_vs_fifo_speedup"], 1e-3, "cp vs fifo")
    assert_close(fo_stage_sp, vc["fanout_det_c3_stage_cp_vs_fifo_speedup"], 1e-3, "stage cp vs fifo")

    # Stochastic Pareto Diamond DAG (C=2, 500 trials)
    dag_dia = build_diamond_dag(llm_ms=200.0, tool_dist="pareto")
    rng = np.random.default_rng(42)
    lat_seq, lat_fifo, lat_cp = [], [], []
    for _ in range(500):
        d = sample_dag_durations(dag_dia, rng)
        lat_seq.append(simulate_dag_schedule(dag_dia, d, "sequential_react", 2).makespan_ms)
        lat_fifo.append(simulate_dag_schedule(dag_dia, d, "static_llmcompiler_fifo", 2).makespan_ms)
        lat_cp.append(simulate_dag_schedule(dag_dia, d, "cp_heft", 2).makespan_ms)
    dia_sp = float(np.mean(lat_seq) / np.mean(lat_cp))
    assert float(np.mean(lat_cp)) < float(np.mean(lat_fifo)) < float(np.mean(lat_seq))
    assert_close(dia_sp, vc["diamond_pareto_c2_cp_vs_seq_speedup"], 1e-3, "diamond cp vs seq")

    # Verify chain DAG & correlated bursts execute cleanly
    dag_chain = build_chain_dag(steps=4, tool_dist="correlated_burst")
    bursts = sample_gilbert_elliott_bursts(10, rng=np.random.default_rng(7))
    d_chain = sample_dag_durations(dag_chain, np.random.default_rng(7), in_burst=bool(bursts.any()))
    r_chain_seq = simulate_dag_schedule(dag_chain, d_chain, "sequential_react", 4)
    r_chain_cp = simulate_dag_schedule(dag_chain, d_chain, "cp_heft", 4)
    assert_close(r_chain_seq.makespan_ms, r_chain_cp.makespan_ms, 1e-6, "chain has zero parallelism")

    # ------------------------------------------------------------------
    # 2. Speculative Tool Prefetch: Exact p* and Stability Threshold p_stab
    # ------------------------------------------------------------------
    p_star = speculative_breakeven_confidence(350.0, 0.02, 0.10, 0.0)
    p_stab = speculative_queue_stability_threshold(0.85)
    assert_close(p_star, vc["spec_breakeven_p_star"], 1e-3, "exact p*")
    assert_close(p_stab, vc["spec_queue_stability_p_stab_rho085"], 1e-3, "exact p_stab(0.85)")

    m_hi_no = simulate_conditional_speculation_queue(
        1500, 4.0, 10.0, 400.0, 350.0, 0.85, 0.02, 0.10, "no_spec", 4, seed=42
    )
    m_hi_gt = simulate_conditional_speculation_queue(
        1500, 4.0, 10.0, 400.0, 350.0, 0.85, 0.02, 0.10, "gated_spec", 4, seed=42
    )
    assert m_hi_gt.net_utility_usd > m_hi_no.net_utility_usd
    assert_close(
        m_hi_no.mean_latency_ms / m_hi_gt.mean_latency_ms,
        vc["spec_gated_high_conf_mean_speedup"],
        1e-3,
        "gated spec high-conf speedup",
    )

    # Low-confidence regime (p=0.25 < p*): blind regresses, gated abstains
    m_lo_no = simulate_conditional_speculation_queue(
        1500, 4.0, 10.0, 400.0, 350.0, 0.25, 0.02, 0.10, "no_spec", 4, seed=42
    )
    m_lo_bl = simulate_conditional_speculation_queue(
        1500, 4.0, 10.0, 400.0, 350.0, 0.25, 0.02, 0.10, "blind_spec", 4, seed=42
    )
    m_lo_gt = simulate_conditional_speculation_queue(
        1500, 4.0, 10.0, 400.0, 350.0, 0.25, 0.02, 0.10, "gated_spec", 4, seed=42
    )
    assert m_lo_bl.net_utility_usd < m_lo_no.net_utility_usd
    assert_close(m_lo_gt.mean_latency_ms, m_lo_no.mean_latency_ms, 1e-6, "gated abstains below p*")

    # Tight rate-limit regime (rho=0.85, p=0.60 < p_stab=0.8235): blind blows up, gated abstains
    m_tg_no = simulate_conditional_speculation_queue(
        1500, 8.5, 10.0, 400.0, 350.0, 0.60, 0.02, 0.10, "no_spec", 4, seed=42
    )
    m_tg_bl = simulate_conditional_speculation_queue(
        1500, 8.5, 10.0, 400.0, 350.0, 0.60, 0.02, 0.10, "blind_spec", 4, seed=42
    )
    m_tg_gt = simulate_conditional_speculation_queue(
        1500, 8.5, 10.0, 400.0, 350.0, 0.60, 0.02, 0.10, "gated_spec", 4, seed=42
    )
    assert m_tg_bl.effective_utilization > 1.0
    assert_close(
        m_tg_bl.mean_latency_ms / m_tg_no.mean_latency_ms,
        vc["spec_blind_tight_cap_mean_slowdown"],
        1e-2,
        "blind spec tight-cap mean slowdown",
    )
    assert_close(
        m_tg_bl.p99_latency_ms / m_tg_no.p99_latency_ms,
        vc["spec_blind_tight_cap_p99_slowdown"],
        1e-2,
        "blind spec tight-cap p99 slowdown",
    )
    assert_close(m_tg_gt.mean_latency_ms, m_tg_no.mean_latency_ms, 1e-6, "gated abstains under tight cap")

    # ------------------------------------------------------------------
    # 3. Semantic Tool-Result Caching & Cascading DAG Error Law
    # ------------------------------------------------------------------
    cres = sweep_semantic_thresholds([0.78, 0.84, 0.88, 0.92, 0.95], ttl_s=90.0, seed=123)
    c_no = cres["no_cache"]
    c_ex = cres["exact_ttl"]
    c_92 = cres["semantic_0.92"]
    c_78 = cres["semantic_0.78"]

    assert_close(c_ex.total_hit_rate, vc["cache_exact_ttl_hit_rate"], 1e-3, "exact_ttl hit rate")
    assert_close(
        c_no.effective_dag_latency_ms / c_ex.effective_dag_latency_ms,
        vc["cache_exact_ttl_eff_dag_speedup"],
        1e-2,
        "exact_ttl eff dag speedup",
    )
    assert_close(c_92.total_hit_rate, vc["cache_semantic_092_hit_rate"], 1e-3, "sem_0.92 hit rate")
    assert_close(c_92.empirical_dag_error_rate, vc["cache_semantic_092_dag_error_rate"], 1e-3, "sem_0.92 dag err")
    assert_close(
        c_no.mean_tool_latency_ms / c_92.mean_tool_latency_ms,
        vc["cache_semantic_092_tool_mean_speedup"],
        1e-2,
        "sem_0.92 tool mean speedup",
    )
    assert_close(
        c_no.effective_dag_latency_ms / c_92.effective_dag_latency_ms,
        vc["cache_semantic_092_eff_dag_speedup"],
        1e-2,
        "sem_0.92 eff dag speedup",
    )
    assert_close(c_78.false_positive_hit_rate, vc["cache_semantic_078_fp_rate"], 1e-3, "sem_0.78 fp rate")
    assert_close(c_78.empirical_dag_error_rate, vc["cache_semantic_078_dag_error_rate"], 1e-3, "sem_0.78 dag err")
    assert abs(c_78.empirical_dag_error_rate - c_78.analytical_dag_error_rate) < 0.03
    assert_close(
        c_78.effective_dag_latency_ms / c_no.effective_dag_latency_ms,
        vc["cache_semantic_078_eff_dag_slowdown_vs_nocache"],
        1e-2,
        "sem_0.78 slowdown vs no_cache",
    )

    # ------------------------------------------------------------------
    # 4. Retry Storms, Metastable Equilibria & Tail-at-Scale Hedging
    # ------------------------------------------------------------------
    eq = metastable_fixed_points(rho0=0.75, max_retries=5, overload_c=0.40)
    assert eq.has_metastable_collapse
    assert_close(eq.tipping_u, vc["retry_metastable_tipping_u_rho075_k5_c040"], 1e-3, "metastable tipping u")
    assert_close(eq.storm_u, vc["retry_metastable_storm_u_rho075_k5_c040"], 1e-3, "metastable storm u")
    u_max, safe = retry_budget_stability_bound(0.75, 0.15)
    assert safe
    assert_close(u_max, vc["retry_budget_b015_u_max"], 1e-4, "retry budget u_max")

    rr_fix = simulate_transient_burst_retries(policy="fixed_unjittered", seed=77)
    rr_jit = simulate_transient_burst_retries(policy="exp_backoff_full_jitter", seed=77)
    rr_cbb = simulate_transient_burst_retries(policy="circuit_breaker_budget", seed=77)
    assert not rr_fix.recovered_after_outage
    assert not rr_jit.recovered_after_outage
    assert rr_cbb.recovered_after_outage
    assert_close(rr_fix.post_outage_goodput_ratio, vc["retry_fixed_unjittered_post_goodput"], 0.005, "fixed post goodput")
    assert_close(rr_jit.post_outage_goodput_ratio, vc["retry_full_jitter_unbudgeted_post_goodput"], 0.005, "jitter post goodput")
    assert_close(rr_cbb.post_outage_goodput_ratio, vc["retry_circuit_breaker_budget_post_goodput"], 0.005, "cbb post goodput")
    assert_close(rr_cbb.overall_success_rate, vc["retry_circuit_breaker_budget_success_rate"], 0.005, "cbb success rate")

    pareto_tool = LatencyModel("pareto", mean_ms=200.0, alpha=1.8, min_ms=50.0)
    b_res, h_res = simulate_hedged_requests(pareto_tool, n_requests=20000, hedge_quantile=0.95, budget_cap=0.10, seed=99)
    assert abs(h_res.p99_ms - h_res.analytical_p99_ms) / h_res.analytical_p99_ms < 0.02
    assert_close(b_res.p99_ms / h_res.p99_ms, vc["hedged_p95_pareto_p99_speedup"], 0.01, "hedged p99 speedup")
    assert_close(h_res.extra_load_fraction * 100.0, vc["hedged_p95_pareto_extra_load_pct"], 0.05, "hedged extra load pct")

    elapsed = time.perf_counter() - t0
    print(f"PASS: tool-graph-parallel-sched verified all {len(vc)} claims in {elapsed:.2f}s")
    print(
        f"  [CP-HEFT] Fanout C=3: {r_seq.makespan_ms:.0f}ms (ReAct) -> {r_fifo.makespan_ms:.0f}ms (FIFO) "
        f"-> {r_cp.makespan_ms:.0f}ms (CP-HEFT, {r_seq.makespan_ms/r_cp.makespan_ms:.2f}x vs ReAct, {r_fifo.makespan_ms/r_cp.makespan_ms:.2f}x vs FIFO)"
    )
    print(
        f"  [SpecPrefetch] p*={p_star:.4f}, p_stab(0.85)={p_stab:.4f} | "
        f"Gated high-conf: {m_hi_no.mean_latency_ms/m_hi_gt.mean_latency_ms:.2f}x | "
        f"Blind tight-cap: {m_tg_bl.mean_latency_ms/m_tg_no.mean_latency_ms:.2f}x slowdown (p99 {m_tg_bl.p99_latency_ms/m_tg_no.p99_latency_ms:.2f}x)"
    )
    print(
        f"  [SemCache] Exact-TTL: {c_ex.total_hit_rate*100:.1f}% hit ({c_no.effective_dag_latency_ms/c_ex.effective_dag_latency_ms:.2f}x) | "
        f"Sem(0.92): {c_92.total_hit_rate*100:.1f}% hit, {c_92.empirical_dag_error_rate*100:.1f}% DAG err ({c_no.effective_dag_latency_ms/c_92.effective_dag_latency_ms:.2f}x) | "
        f"Sem(0.78): {c_78.false_positive_hit_rate*100:.1f}% FP -> {c_78.empirical_dag_error_rate*100:.1f}% DAG err ({c_78.effective_dag_latency_ms/c_no.effective_dag_latency_ms:.2f}x SLOWER)"
    )
    print(
        f"  [Retry/Hedge] Metastable u_crit={eq.tipping_u:.3f}, u*={eq.storm_u:.2f} | "
        f"Fixed/Jitter post-goodput={rr_fix.post_outage_goodput_ratio:.3f}/{rr_jit.post_outage_goodput_ratio:.3f} vs Budget+CB={rr_cbb.post_outage_goodput_ratio:.3f} | "
        f"Hedged p95: {b_res.p99_ms/h_res.p99_ms:.2f}x p99 speedup @ +{h_res.extra_load_fraction*100:.2f}% load"
    )


if __name__ == "__main__":
    run_verification()
