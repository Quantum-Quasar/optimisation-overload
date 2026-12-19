"""Unit and parity tests for activation-checkpoint-pareto-dp."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    best_recompute_under_budget,
    build_hybrid_stack,
    compute_exact_pareto_dp,
    prune_pareto_frontier,
    run_pareto_benchmark,
)


def test_pareto_pruning_strictly_monotone():
    pts = [(100, 500), (100, 400), (200, 450), (200, 300), (300, 350), (300, 100)]
    front = prune_pareto_frontier(pts)
    assert front == [(100, 400), (200, 300), (300, 100)]
    for i in range(len(front) - 1):
        assert front[i][0] < front[i + 1][0]
        assert front[i][1] > front[i + 1][1]


def test_exact_dp_matches_brute_force_on_small_stack():
    items = [(240, 420), (320, 160), (80, 140), (480, 180), (80, 140), (320, 160)]
    dp_front = compute_exact_pareto_dp(items)
    # Brute-force all 2^6 = 64 subsets
    brute = []
    for mask in range(1 << len(items)):
        m = sum(items[i][0] for i in range(len(items)) if (mask >> i) & 1)
        r = sum(items[i][1] for i in range(len(items)) if not ((mask >> i) & 1))
        brute.append((m, r))
    brute_front = prune_pareto_frontier(brute)
    assert dp_front == brute_front


def test_subop_dp_strictly_dominates_block_dp_uniform_and_greedy():
    res = run_pareto_benchmark(num_layers=32, budget_mb=5600)
    sub = res["SubOp-Selective-Pareto-DP"]
    blk = res["Exact-Block-Pareto-DP"]
    uni = res["Uniform-Stride-Hetero-Checkpoint"]
    grd = res["Greedy-Largest-Activation-Only"]
    assert sub["fits_budget"] == 1.0
    assert blk["fits_budget"] == 1.0
    assert sub["recomp_gflops"] < blk["recomp_gflops"]
    assert blk["recomp_gflops"] < uni["recomp_gflops"]
    assert blk["recomp_gflops"] < grd["recomp_gflops"]


def test_budget_monotonicity_across_hbm_sweep():
    blocks = build_hybrid_stack(16)
    items = [(op.act_mb, op.recomp_gflops) for b in blocks for op in b.ops]
    front = compute_exact_pareto_dp(items)
    prev_r = 10**18
    for budget in [1000, 2000, 3000, 4000, 5000, 6000]:
        _, r = best_recompute_under_budget(front, budget)
        assert r <= prev_r
        prev_r = r


def test_boundary_store_all_and_ckpt_all():
    res = run_pareto_benchmark(num_layers=32, budget_mb=5600)
    assert res["Store-All-NoCheckpoint"]["recomp_gflops"] == 0
    assert res["Store-All-NoCheckpoint"]["fits_budget"] == 0.0
    assert res["Checkpoint-All-Blocks"]["mem_mb"] == 0
    assert res["Checkpoint-All-Blocks"]["fits_budget"] == 1.0
