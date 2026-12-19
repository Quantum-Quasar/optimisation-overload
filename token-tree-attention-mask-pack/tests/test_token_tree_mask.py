"""Unit and parity tests for token-tree-attention-mask-pack."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulator import (
    build_deep_256_tree,
    build_medusa_tree,
    build_unbalanced_eagle_tree,
    dfs_preorder_permutation,
    evaluate_tree,
    iter_set_bits,
    pack_ancestor_bitmasks,
)


def test_bitmask_word_count_bounds():
    for n, expected_words in [(64, 1), (65, 2), (128, 2), (192, 3), (256, 4)]:
        tree = build_unbalanced_eagle_tree(n)
        masks = pack_ancestor_bitmasks(tree.parents)
        assert len(masks) == n
        assert len(masks[0]) == expected_words


def test_exact_fp64_parity_under_12sigma_outliers():
    for tree in (build_medusa_tree(64), build_unbalanced_eagle_tree(192), build_deep_256_tree()):
        res = evaluate_tree(tree)
        assert res["bitpack64"].max_fp64_err < 1e-13
        assert res["topodfs_warp"].max_fp64_err < 1e-13


def test_zero_padding_and_16x_mask_compression():
    res = evaluate_tree(build_deep_256_tree())
    assert res["bitpack64"].padding_waste_pct == 0.0
    assert res["d1_dense_pad"].mask_bytes / res["bitpack64"].mask_bytes == 16.0


def test_dfs_permutation_is_valid_bijection_and_reduces_divergence():
    tree = build_unbalanced_eagle_tree(192)
    perm, new_parents = dfs_preorder_permutation(tree)
    assert sorted(perm) == list(range(192))
    assert new_parents[0] == -1
    assert all(0 <= new_parents[i] < i for i in range(1, 192))

    res = evaluate_tree(tree)
    assert res["topodfs_warp"].effective_kv_loads < res["d3_bfs_divergent"].effective_kv_loads * 0.55
    assert res["topodfs_warp"].warp_divergence_ratio < res["d3_bfs_divergent"].warp_divergence_ratio


def test_iter_set_bits_exactness():
    tree = build_medusa_tree(64)
    masks = pack_ancestor_bitmasks(tree.parents)
    for i in range(64):
        expected = []
        cur = i
        while cur >= 0:
            expected.append(cur)
            cur = tree.parents[cur]
        assert iter_set_bits(masks[i]) == sorted(expected)


def test_d2_balanced_padding_wastes_over_60pct():
    res = evaluate_tree(build_unbalanced_eagle_tree(192))
    assert res["d2_balanced_pad"].padding_waste_pct > 60.0
