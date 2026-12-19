"""Unit and numerical-parity tests for `process-reward-mcts-kv-sharing/`."""

from __future__ import annotations

import sys
from pathlib import Path
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    CoWRadixKVTree,
    cascade_tree_attention_parity_check,
    find_f1_oom_threshold,
    simulate_mcts_tree_and_prm,
)


def test_cow_radix_tree_refcount_conservation() -> None:
    tree = CoWRadixKVTree(block_size=16)
    root = tree.create_root(1024)  # 64 blocks
    assert tree.live_blocks == 64

    children = [tree.fork_step(root, 128) for _ in range(8)]
    assert tree.live_blocks == 128
    assert tree.cow_block_copies == 0
    assert tree.total_naive_blocks_for_leaves() == 576
    for bid in tree.nodes[root].block_ids:
        assert tree.refcounts[bid] == 9

    for cid in children:
        tree.prune_leaf(cid)
    assert tree.live_blocks == 64
    for bid in tree.nodes[root].block_ids:
        assert tree.refcounts[bid] == 1

    tree.prune_subtree(root)
    assert tree.live_blocks == 0
    assert tree.total_blocks_allocated == tree.total_blocks_freed


def test_unaligned_step_incurs_single_tail_cow_copy() -> None:
    tree = CoWRadixKVTree(block_size=16)
    root = tree.create_root(1024)
    c1 = tree.fork_step(root, 130)
    assert tree.cow_block_copies == 0
    _ = tree.fork_step(c1, 130)
    assert tree.cow_block_copies == 1
    tree.prune_subtree(root)
    assert tree.live_blocks == 0


@pytest.mark.parametrize("n_rollouts,l_shared,l_private", [(16, 64, 32), (64, 128, 64), (128, 256, 32)])
def test_cascade_tree_attention_fp64_parity(n_rollouts: int, l_shared: int, l_private: int) -> None:
    res = cascade_tree_attention_parity_check(
        n_rollouts=n_rollouts,
        l_shared=l_shared,
        l_private=l_private,
        head_dim=64,
        seed=20261218,
    )
    assert res["max_abs_err"] < 1e-13
    assert res["hbm_read_reduction_x"] > 2.0


@pytest.mark.parametrize("n_rollouts", [64, 256, 1024, 2048])
def test_mcts_scale_invariants(n_rollouts: int) -> None:
    r = simulate_mcts_tree_and_prm(n_rollouts=n_rollouts)
    assert r.memory_reduction_x >= 2.99
    assert r.prm_speedup_x >= 25.0
    assert r.f3_recompute_blowup_x >= 16.0
    assert r.early_prune_topk_exact_match is True
    assert r.cow_block_copies == 0
    assert r.leaked_blocks_after_teardown == 0


def test_f1_oom_boundary_exactness() -> None:
    oom_n = find_f1_oom_threshold()
    assert oom_n == 525
    r1024 = simulate_mcts_tree_and_prm(n_rollouts=1024)
    assert r1024.naive_oom_node is True
    assert r1024.radix_fits_node is True
