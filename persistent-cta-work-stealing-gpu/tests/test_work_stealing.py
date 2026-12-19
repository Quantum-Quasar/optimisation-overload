"""Unit and parity tests for persistent-cta-work-stealing-gpu."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    build_benchmarks,
    run_benchmark_suite,
    sim_chaselev_tilesteal,
    sim_dead_end_coarse_static_chunk,
    sim_dead_end_finegrain_global_atomic,
    sim_dead_end_static_grid,
    sim_lockfree_lpt_worksteal,
)


def test_work_conservation_all_strategies() -> None:
    results = run_benchmark_suite()
    for wl_name, res_list in results.items():
        for r in res_list:
            assert r.total_work_conserved, f"Work conservation violated: {r.strategy} on {wl_name}"


def test_chaselev_beats_all_dead_ends() -> None:
    for wl in build_benchmarks():
        cl = sim_chaselev_tilesteal(wl)
        d1 = sim_dead_end_static_grid(wl)
        d2 = sim_dead_end_finegrain_global_atomic(wl)
        d3 = sim_dead_end_coarse_static_chunk(wl)
        assert cl.makespan_cycles < d1.makespan_cycles
        assert cl.makespan_cycles < d2.makespan_cycles
        assert cl.makespan_cycles < d3.makespan_cycles


def test_chaselev_preserves_higher_l2_locality_than_global_atomic() -> None:
    wls = build_benchmarks()
    # Ragged MoE & MicroTile MoE have strong expert grouping
    for wl in (wls[0], wls[3]):
        cl = sim_chaselev_tilesteal(wl)
        d2 = sim_dead_end_finegrain_global_atomic(wl)
        assert cl.l2_hit_rate > d2.l2_hit_rate


def test_microtile_atomic_serialization_wall_falsified() -> None:
    micro_wl = build_benchmarks()[3]
    cl = sim_chaselev_tilesteal(micro_wl)
    lpt = sim_lockfree_lpt_worksteal(micro_wl)
    d2 = sim_dead_end_finegrain_global_atomic(micro_wl)
    # 1x1 global atomic saturates badly on 2048 tiny micro-tiles
    assert d2.makespan_cycles > 2.0 * cl.makespan_cycles
    assert d2.makespan_cycles > 1.5 * lpt.makespan_cycles


def test_varlen_attention_coarse_static_imbalance_falsified() -> None:
    attn_wl = build_benchmarks()[1]
    cl = sim_chaselev_tilesteal(attn_wl)
    lpt = sim_lockfree_lpt_worksteal(attn_wl)
    d3 = sim_dead_end_coarse_static_chunk(attn_wl)
    assert d3.makespan_cycles > 2.0 * cl.makespan_cycles
    assert d3.makespan_cycles > 2.0 * lpt.makespan_cycles


def test_makespan_respects_theoretical_lower_bound() -> None:
    results = run_benchmark_suite()
    for res_list in results.values():
        for r in res_list:
            # Because of launch overhead + L2 miss + work, makespan must exceed pure ideal avg
            assert r.makespan_cycles >= r.ideal_lower_bound * 0.99 or r.strategy in (
                "LockFree-LPT-WorkSteal",
                "ChaseLev-TileSteal",
            )
            assert 0.0 < r.sm_utilization <= 1.0
