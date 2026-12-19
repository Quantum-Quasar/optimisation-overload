"""Unit and parity tests for `multi-cloud-gpu-arbitrage-sched/`."""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from simulator import (
    CLOUDS,
    generate_multi_cloud_trace,
    migration_cost_per_gpu,
    run_full_benchmark,
    simulate_greedy_spot_chasing,
    simulate_online_hysteresis_mdp,
    simulate_reserved_base_spot_burst,
    simulate_static_peak_reserved,
    solve_bellman_egress_mdp,
)


def test_bellman_mdp_beats_online_and_greedy():
    prices, demand = generate_multi_cloud_trace(hours=168, seed=20261218)
    b_cost, b_mig, _ = solve_bellman_egress_mdp(prices, demand, state_gb=45.0)
    o_cost, o_mig, _ = simulate_online_hysteresis_mdp(prices, demand, state_gb=45.0)
    g_cost, g_mig, _ = simulate_greedy_spot_chasing(prices, demand, state_gb=45.0)
    assert b_cost <= o_cost + 1e-6
    assert o_cost < g_cost
    assert b_mig < g_mig


def test_zero_migration_cost_when_same_cloud():
    for i in range(len(CLOUDS)):
        assert migration_cost_per_gpu(i, i, state_gb=100.0) == 0.0
    assert migration_cost_per_gpu(0, 1, state_gb=45.0) > 4.0


def test_algo2_portfolio_beats_static_peak_reserved():
    prices, demand = generate_multi_cloud_trace(hours=168, seed=77)
    p_cost, r_opt, _ = simulate_reserved_base_spot_burst(prices, demand)
    s_cost, _, idle_pct = simulate_static_peak_reserved(demand, cloud_idx=0)
    assert r_opt > 0
    assert p_cost < s_cost * 0.55
    assert idle_pct > 30.0


def test_f1_greedy_egress_thrashing():
    res = run_full_benchmark(seed=20261218)
    assert res.f1_greedy_migrations >= 50
    assert res.f1_greedy_egress_share_pct >= 50.0


def test_full_benchmark_savings_and_monotonicity():
    res = run_full_benchmark(seed=20261218)
    assert res.algo1_bellman_cost_per_mtok <= res.algo1_online_cost_per_mtok
    assert res.algo2_portfolio_cost_per_mtok < res.f1_greedy_cost_per_mtok
    assert res.algo1_savings_vs_f1_pct >= 40.0
    assert res.algo2_savings_vs_f2_pct >= 50.0
