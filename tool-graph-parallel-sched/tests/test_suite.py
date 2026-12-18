"""Unit and analytical-vs-empirical parity tests for tool-graph-parallel-sched."""

from __future__ import annotations

import pathlib
import sys
import math
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    dag_silent_error_prob,
    effective_dag_latency_with_rework,
    exact_cached_latency_ms,
    sweep_semantic_thresholds,
)
from retry_hedging import (
    metastable_fixed_points,
    retry_budget_stability_bound,
    hedged_tail_survival,
    simulate_transient_burst_retries,
    simulate_hedged_requests,
)


def test_latency_models_exact_survival_and_quantile():
    for model in [
        LatencyModel("pareto", mean_ms=200.0, alpha=2.0, min_ms=40.0),
        LatencyModel("lognormal", mean_ms=150.0, sigma=0.6),
    ]:
        q95 = model.quantile(0.95)
        assert abs(model.survival(q95) - 0.05) < 1e-5
        rng = np.random.default_rng(11)
        samples = np.array([model.sample(rng) for _ in range(10000)])
        assert abs(float(np.percentile(samples, 95)) - q95) / q95 < 0.08


def test_graham_bounds_and_asymmetric_fanout_exact_parity():
    dag = build_fanout_mapreduce_dag(num_short=6, short_ms=100.0, long_ms=600.0, llm_ms=200.0, tool_dist="deterministic")
    durs = {nid: n.latency.mean_ms for nid, n in dag.nodes.items()}
    gb = graham_list_bounds(dag, concurrency_cap=3, durations=durs)
    r_seq = simulate_dag_schedule(dag, durs, "sequential_react", 3)
    r_fifo = simulate_dag_schedule(dag, durs, "static_llmcompiler_fifo", 3)
    r_cp = simulate_dag_schedule(dag, durs, "cp_heft", 3)

    assert gb.lower_bound_ms <= r_cp.makespan_ms <= gb.upper_bound_ms
    assert gb.lower_bound_ms <= r_fifo.makespan_ms <= gb.upper_bound_ms
    fifo_stage, cp_stage, sp = asymmetric_fanout_fifo_vs_cp_bound(6, 100.0, 600.0, 3)
    assert math.isclose(r_fifo.makespan_ms - 400.0, fifo_stage, rel_tol=1e-9)
    assert math.isclose(r_cp.makespan_ms - 400.0, cp_stage, rel_tol=1e-9)
    assert r_cp.makespan_ms < r_fifo.makespan_ms < r_seq.makespan_ms
    assert math.isclose(sp, 4.0 / 3.0, rel_tol=1e-9)


def test_chain_dag_has_no_parallel_gain():
    dag = build_chain_dag(steps=4, tool_dist="lognormal")
    durs = sample_dag_durations(dag, np.random.default_rng(5))
    r_seq = simulate_dag_schedule(dag, durs, "sequential_react", 4)
    r_cp = simulate_dag_schedule(dag, durs, "cp_heft", 4)
    assert math.isclose(r_seq.makespan_ms, r_cp.makespan_ms, rel_tol=1e-9)


def test_diamond_pareto_cp_heft_dominates_fifo_and_react():
    dag = build_diamond_dag(llm_ms=200.0, tool_dist="pareto")
    rng = np.random.default_rng(42)
    seq_l, fifo_l, cp_l = [], [], []
    for _ in range(250):
        d = sample_dag_durations(dag, rng)
        seq_l.append(simulate_dag_schedule(dag, d, "sequential_react", 2).makespan_ms)
        fifo_l.append(simulate_dag_schedule(dag, d, "static_llmcompiler_fifo", 2).makespan_ms)
        cp_l.append(simulate_dag_schedule(dag, d, "cp_heft", 2).makespan_ms)
    assert np.mean(cp_l) < np.mean(fifo_l) < np.mean(seq_l)


def test_speculative_breakeven_and_queue_stability_bounds():
    p_star = speculative_breakeven_confidence(350.0, 0.02, 0.10, 0.0)
    assert math.isclose(p_star, 0.02 / (0.035 + 0.02), rel_tol=1e-9)
    # Contention penalty strictly raises p*
    p_star_c = speculative_breakeven_confidence(350.0, 0.02, 0.10, 150.0)
    assert p_star_c > p_star

    assert speculative_queue_stability_threshold(0.50) == 0.0
    assert math.isclose(speculative_queue_stability_threshold(0.85), 2.0 - 1.0 / 0.85, rel_tol=1e-9)

    # Dead end: blind speculation under tight rate-limit cap causes severe queue blowup
    m_no = simulate_conditional_speculation_queue(
        800, 8.5, 10.0, 400.0, 350.0, 0.60, 0.02, 0.10, "no_spec", 4, seed=42
    )
    m_bl = simulate_conditional_speculation_queue(
        800, 8.5, 10.0, 400.0, 350.0, 0.60, 0.02, 0.10, "blind_spec", 4, seed=42
    )
    m_gt = simulate_conditional_speculation_queue(
        800, 8.5, 10.0, 400.0, 350.0, 0.60, 0.02, 0.10, "gated_spec", 4, seed=42
    )
    assert m_bl.mean_latency_ms > 5.0 * m_no.mean_latency_ms
    assert math.isclose(m_gt.mean_latency_ms, m_no.mean_latency_ms, rel_tol=1e-9)


def test_semantic_caching_and_cascading_error_law():
    assert math.isclose(dag_silent_error_prob(0.10, 6), 1.0 - 0.9 ** 6, rel_tol=1e-9)
    assert math.isclose(exact_cached_latency_ms(4.0, 0.8, 250.0), 54.0, rel_tol=1e-9)
    assert math.isclose(effective_dag_latency_with_rework(500.0, 0.5), 1000.0, rel_tol=1e-9)

    res = sweep_semantic_thresholds([0.78, 0.92], ttl_s=90.0, seed=123)
    c_no, c_ex, c_92, c_78 = res["no_cache"], res["exact_ttl"], res["semantic_0.92"], res["semantic_0.78"]

    # Tuned semantic cache beats exact_ttl and no_cache on effective latency
    assert c_92.total_hit_rate > c_ex.total_hit_rate + 0.15
    assert c_92.effective_dag_latency_ms < c_ex.effective_dag_latency_ms < c_no.effective_dag_latency_ms
    # Loose semantic cache causes silent error cascade and regresses vs no_cache
    assert c_78.empirical_dag_error_rate > 0.70
    assert abs(c_78.empirical_dag_error_rate - c_78.analytical_dag_error_rate) < 0.03
    assert c_78.effective_dag_latency_ms > c_no.effective_dag_latency_ms


def test_metastable_retry_storm_and_circuit_breaker_recovery():
    eq = metastable_fixed_points(rho0=0.75, max_retries=5, overload_c=0.40)
    assert eq.has_metastable_collapse
    assert 1.5 < eq.tipping_u < 2.0
    assert math.isclose(eq.storm_u, 4.5, rel_tol=1e-3)

    u_max, safe = retry_budget_stability_bound(0.75, 0.15)
    assert safe and u_max < 1.0

    rr_fix = simulate_transient_burst_retries(policy="fixed_unjittered", seed=77)
    rr_cbb = simulate_transient_burst_retries(policy="circuit_breaker_budget", seed=77)
    assert not rr_fix.recovered_after_outage
    assert rr_fix.post_outage_goodput_ratio < 0.05
    assert rr_cbb.recovered_after_outage
    assert rr_cbb.post_outage_goodput_ratio > 0.70


def test_hedged_requests_tail_reduction_matches_closed_form():
    model = LatencyModel("pareto", mean_ms=200.0, alpha=1.8, min_ms=50.0)
    t_h = model.quantile(0.95)
    assert hedged_tail_survival(t_h * 2.0, t_h, model) < model.survival(t_h * 2.0)

    b_res, h_res = simulate_hedged_requests(model, n_requests=15000, hedge_quantile=0.95, budget_cap=0.10, seed=99)
    assert b_res.p99_ms / h_res.p99_ms > 1.9
    assert h_res.extra_load_fraction < 0.06
    assert abs(h_res.p99_ms - h_res.analytical_p99_ms) / h_res.analytical_p99_ms < 0.03


def test_conditional_dag_and_burst_generator():
    dag = build_conditional_branch_dag()
    assert len(dag.topological_order()) == 4
    bursts = sample_gilbert_elliott_bursts(200, rng=np.random.default_rng(1))
    assert bursts.dtype == bool and len(bursts) == 200
