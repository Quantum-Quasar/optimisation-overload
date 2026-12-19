"""Pytest suite for Knuth-Yao Quadrangle Inequality Speedup (O(N^3) -> O(N^2))."""

from __future__ import annotations

import pytest

from sim import (
    chunk_merge_knuth_yao,
    chunk_merge_naive,
    generate_weights,
    mcm_naive_vs_knuth_counterexample,
    obst_knuth_yao,
    obst_naive,
    quadratic_seg_knuth_yao,
    quadratic_seg_naive,
    verify_dp_quadrangle,
    verify_opt_monotonicity,
)


@pytest.mark.parametrize("n", [20, 50, 100])
def test_obst_exact_equivalence(n: int) -> None:
    freqs = generate_weights(n, seed=10 + n)
    res_n = obst_naive(freqs)
    res_k = obst_knuth_yao(freqs)
    assert res_n.cost == res_k.cost
    assert res_n.dp == res_k.dp


@pytest.mark.parametrize("n", [20, 50, 100])
def test_chunk_merge_exact_equivalence(n: int) -> None:
    chunks = generate_weights(n, seed=20 + n)
    res_n = chunk_merge_naive(chunks)
    res_k = chunk_merge_knuth_yao(chunks)
    assert res_n.cost == res_k.cost
    assert res_n.dp == res_k.dp


def test_convex_quadratic_segmentation_exact() -> None:
    weights = generate_weights(80, seed=303)
    res_n = quadratic_seg_naive(weights)
    res_k = quadratic_seg_knuth_yao(weights)
    assert res_n.cost == res_k.cost
    assert res_n.dp == res_k.dp


def test_skewed_zipf_and_nonuniform_weights() -> None:
    skewed = generate_weights(90, seed=999, skewed=True)
    # Extreme bimodal weights (adversarial for unbalanced split points)
    bimodal = [1 if i % 7 != 0 else 50000 for i in range(75)]

    for arr in (skewed, bimodal):
        assert obst_naive(arr).cost == obst_knuth_yao(arr).cost
        assert chunk_merge_naive(arr).cost == chunk_merge_knuth_yao(arr).cost
        assert quadratic_seg_naive(arr).cost == quadratic_seg_knuth_yao(arr).cost


def test_opt_monotonicity_invariant_100_percent() -> None:
    weights = generate_weights(120, seed=555, skewed=True)

    res_obst = obst_knuth_yao(weights)
    p1, t1 = verify_opt_monotonicity(res_obst.opt, len(weights), min_len=2)
    assert p1 == t1 and t1 > 0

    res_merge = chunk_merge_knuth_yao(weights)
    p2, t2 = verify_opt_monotonicity(res_merge.opt, len(weights), min_len=3)
    assert p2 == t2 and t2 > 0


def test_dp_quadrangle_inequality_exhaustive() -> None:
    weights = generate_weights(40, seed=1234)
    for ky_fn in (obst_knuth_yao, chunk_merge_knuth_yao, quadratic_seg_knuth_yao):
        res = ky_fn(weights)
        passed, total = verify_dp_quadrangle(res.dp, len(weights), sample_stride=1)
        assert passed == total and total > 0


def test_mcm_quadrangle_violation_counterexample() -> None:
    dims = [42, 32, 26, 14, 16, 3, 4]
    naive_cost, blind_ky_cost, violations = mcm_naive_vs_knuth_counterexample(dims)
    assert naive_cost == 8796
    assert blind_ky_cost == 33404
    assert blind_ky_cost > naive_cost
    assert violations >= 2


def test_asymptotic_comparison_collapse_and_scaling() -> None:
    w100 = generate_weights(100, seed=200)
    w200 = generate_weights(200, seed=300)

    r100_n, r100_k = obst_naive(w100), obst_knuth_yao(w100)
    r200_n, r200_k = obst_naive(w200), obst_knuth_yao(w200)

    assert r100_n.cost == r100_k.cost
    assert r200_n.cost == r200_k.cost

    # Naive grows ~8x when N doubles (O(N^3)), Knuth-Yao grows ~4x (O(N^2))
    naive_growth = r200_n.comparisons / r100_n.comparisons
    ky_growth = r200_k.comparisons / r100_k.comparisons
    assert naive_growth > 7.5
    assert ky_growth < 4.5
    assert r200_n.comparisons / r200_k.comparisons > 30.0


def test_telescoping_diagonal_bound_empirical() -> None:
    n = 150
    weights = generate_weights(n, seed=808)
    res_k = chunk_merge_knuth_yao(weights)
    # Exact theoretical bound proved in proofs.lean: total inner iterations <= 2 * N^2
    assert res_k.comparisons <= 2 * n * n
    # And empirically far below naive N^3 / 6
    assert res_k.comparisons * 20 < (n ** 3) // 6


def test_edge_cases_small_n_and_equal_weights() -> None:
    for arr in ([5], [5, 10], [7, 7, 7, 7, 7, 7, 7], [1, 2, 3]):
        assert obst_naive(arr).cost == obst_knuth_yao(arr).cost
        if len(arr) >= 2:
            assert chunk_merge_naive(arr).cost == chunk_merge_knuth_yao(arr).cost
            assert quadratic_seg_naive(arr).cost == quadratic_seg_knuth_yao(arr).cost
