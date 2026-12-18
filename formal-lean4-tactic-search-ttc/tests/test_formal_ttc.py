"""Unit, Parity, and Falsification Tests for `formal-lean4-tactic-search-ttc`."""

from __future__ import annotations

import math
import os
import sys
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from proof_env import (
    DEFAULT_TIERS,
    HardwareConfig,
    ProofDAGInstance,
    benchmark_premise_retrieval,
)
from algorithms import (
    SearchConfig,
    allocate_portfolio_budget_greedy,
    allocate_subgoal_budget_greedy,
    analytical_best_of_n_pass_rate,
    bruteforce_subgoal_allocator,
    run_decomposed_async_puct,
    run_flat_best_of_n,
    run_puct_search,
    subgoal_solve_prob,
)


def test_hardware_roofline_and_sync_starvation() -> None:
    hw = HardwareConfig()
    assert math.isclose(hw.gpu_batch_ms(1), 18.45, rel_tol=1e-12)
    assert math.isclose(hw.gpu_batch_ms(32), 32.40, rel_tol=1e-12)
    assert math.isclose(hw.gpu_batch_ridge(), 40.0, rel_tol=1e-12)
    # Dead End 1: Sync 1-tactic starves GPU strictly below 15%
    sync_u = hw.sync_gpu_utilization(batch_size=1)
    assert sync_u < 0.15
    assert math.isclose(sync_u, 18.45 / 138.45, rel_tol=1e-12)
    # Async saturation threshold W* = 119 at B = 32
    assert hw.required_workers_for_saturation(32) == 119
    assert hw.async_pipeline_utilization(32, cpu_workers=118) < 1.0
    assert hw.async_pipeline_utilization(32, cpu_workers=119) == 1.0
    assert hw.async_pipeline_utilization(32, cpu_workers=128) == 1.0


def test_premise_retrieval_hybrid_dominance() -> None:
    rag = benchmark_premise_retrieval(n_queries=160, n_lemmas=2048, top_k=16, seed=42)
    assert rag["none"].recall_at_k == 0.0
    assert rag["hybrid_rrf_typefilter"].recall_at_k > rag["sparse_bm25"].recall_at_k + 0.10
    assert rag["hybrid_rrf_typefilter"].recall_at_k > rag["dense_biencoder"].recall_at_k + 0.10
    assert rag["hybrid_rrf_typefilter"].mrr > rag["sparse_bm25"].mrr
    assert rag["hybrid_rrf_typefilter"].mrr > rag["dense_biencoder"].mrr


@pytest.mark.parametrize(
    "rates,total_units",
    [
        ([1.80, 0.55, 0.22], 24),
        ([2.0, 0.4], 15),
        ([0.9, 0.6, 0.3, 0.15], 16),
    ],
)
def test_subgoal_logconcave_allocator_exact_parity_vs_bruteforce(
    rates: list[float], total_units: int
) -> None:
    g_alloc, g_joint = allocate_subgoal_budget_greedy(rates, total_units, quantum_s=0.25)
    bf_alloc, bf_joint = bruteforce_subgoal_allocator(rates, total_units, quantum_s=0.25)
    assert sum(g_alloc) == total_units
    assert g_alloc == bf_alloc
    assert abs(g_joint - bf_joint) <= 1e-15
    # Verify greedy beats or matches uniform allocation
    uni_alloc = [total_units // len(rates)] * len(rates)
    uni_alloc[-1] += total_units - sum(uni_alloc)
    uni_joint = math.prod(subgoal_solve_prob(r, b, 0.25) for r, b in zip(rates, uni_alloc))
    assert g_joint >= uni_joint - 1e-15


def test_flat_best_of_n_exponential_decay_deep_proofs() -> None:
    # For d=14 and p=0.56, p^14 < 3.5e-4 -> Pass@128 < 5%
    p_step = 0.56
    assert analytical_best_of_n_pass_rate(p_step, 3, 128) > 0.999
    assert analytical_best_of_n_pass_rate(p_step, 14, 128) < 0.05

    hw = HardwareConfig()
    comp = DEFAULT_TIERS["competition"]
    solved = sum(
        run_flat_best_of_n(comp, recall_at_k=1.0, hw=hw, budget_wall_s=1.8, seed=100 + i).solved
        for i in range(16)
    )
    assert solved / 16.0 <= 0.20


def test_transposition_dedup_prevents_competition_collapse() -> None:
    hw = HardwareConfig()
    comp = DEFAULT_TIERS["competition"]
    cfg_dedup = SearchConfig(
        name="dedup", pipeline_mode="async", batch_size=32, c_puct=1.5, use_transposition=True
    )
    cfg_nodedup = SearchConfig(
        name="nodedup", pipeline_mode="async", batch_size=32, c_puct=1.5, use_transposition=False
    )
    inst_a = ProofDAGInstance(comp, recall_at_k=1.0, seed=777)
    inst_b = ProofDAGInstance(comp, recall_at_k=1.0, seed=777)
    out_dedup = run_puct_search(inst_a, cfg_dedup, hw, budget_wall_s=1.8, seed=888)
    out_nodedup = run_puct_search(inst_b, cfg_nodedup, hw, budget_wall_s=1.8, seed=888)

    assert out_dedup.solved is True
    assert out_dedup.transposition_hits >= 1
    assert out_nodedup.solved is False
    assert out_nodedup.transposition_hits == 0
    assert out_nodedup.unique_states_expanded > 2 * out_dedup.unique_states_expanded


def test_uncalibrated_cpuct_extremes_fail_on_competition() -> None:
    hw = HardwareConfig()
    comp = DEFAULT_TIERS["competition"]
    for bad_cpuct in (0.01, 50.0):
        cfg_bad = SearchConfig(
            name=f"bad_{bad_cpuct}",
            pipeline_mode="async",
            batch_size=32,
            c_puct=bad_cpuct,
            use_transposition=True,
        )
        inst = ProofDAGInstance(comp, recall_at_k=1.0, seed=321)
        out = run_puct_search(inst, cfg_bad, hw, budget_wall_s=1.8, seed=654)
        assert out.solved is False

    cfg_good = SearchConfig(
        name="good_1.5", pipeline_mode="async", batch_size=32, c_puct=1.5, use_transposition=True
    )
    inst_good = ProofDAGInstance(comp, recall_at_k=1.0, seed=321)
    out_good = run_puct_search(inst_good, cfg_good, hw, budget_wall_s=1.8, seed=654)
    assert out_good.solved is True


def test_decomposed_async_puct_solves_and_reduces_medium_wall_time() -> None:
    hw = HardwareConfig()
    med = DEFAULT_TIERS["medium"]
    cfg = SearchConfig(
        name="alg12",
        pipeline_mode="async",
        batch_size=32,
        c_puct=1.5,
        use_transposition=True,
        use_subgoal_decomp=True,
    )
    out_sub = run_decomposed_async_puct(med, recall_at_k=1.0, cfg=cfg, hw=hw, budget_wall_s=1.8, seed=55)
    inst_mono = ProofDAGInstance(med, recall_at_k=1.0, seed=55)
    out_mono = run_puct_search(inst_mono, cfg, hw, budget_wall_s=1.8, seed=1055)
    assert out_sub.solved is True
    assert out_mono.solved is True
    assert out_sub.wall_time_s < out_mono.wall_time_s


def test_portfolio_budget_allocator_beats_uniform() -> None:
    curves = {
        "easy": [0.0, 0.95, 1.0, 1.0, 1.0],
        "hard": [0.0, 0.10, 0.45, 0.85, 0.95],
    }
    weights = {"easy": 0.5, "hard": 0.5}
    alloc, opt_val = allocate_portfolio_budget_greedy(curves, weights, total_budget_steps=2)
    uniform_val = 0.5 * curves["easy"][2] + 0.5 * curves["hard"][2]
    assert alloc["easy"] == 1 and alloc["hard"] == 3
    assert opt_val > uniform_val
