"""Unit and exactness tests for Convex Hull Trick (CHT) & Li-Chao Segment Tree."""

from __future__ import annotations

import numpy as np

import sim


def test_integer_exact_bad_line_elimination():
    """Verify exact cross-multiplication eliminates dominated middle line without float division."""
    cht = sim.MonotoneDequeCHT()
    # L1: -2x + 10, L2: -4x + 25 (strictly above L1/L3 everywhere!), L3: -6x + 18
    cht.add_line(-2, 10)
    cht.add_line(-4, 25)
    cht.add_line(-6, 18)
    assert len(cht.hull) == 2
    assert (-4, 25) not in cht.hull
    for x in range(-10, 20):
        expected = min(-2 * x + 10, -4 * x + 25, -6 * x + 18)
        assert min(m * x + b for m, b in cht.hull) == expected


def test_parallel_lines_equal_slopes():
    """Parallel lines keep only the minimum intercept in both CHT and Li-Chao."""
    cht = sim.MonotoneDequeCHT()
    cht.add_line(-5, 100)
    cht.add_line(-5, 120)  # dominated -> ignored
    cht.add_line(-5, 40)   # dominates -> replaces (-5, 100)
    assert len(cht.hull) == 1
    assert cht.hull[0] == (-5, 40)

    xs = [-100, -10, 0, 10, 100]
    lc = sim.LiChaoSegmentTree(xs)
    for b in (100, 120, 40, 80):
        lc.add_line(-5, b)
    for x in xs:
        assert lc.query(x) == -5 * x + 40


def test_negative_coordinates_and_large_integers():
    """Cross-multiplication and Li-Chao remain bit-exact with huge 64-bit+ intercepts and negative x."""
    rng = np.random.default_rng(101)
    lines = [(int(m), int(b)) for m, b in zip(rng.integers(-10**6, 10**6, 200), rng.integers(-10**12, 10**12, 200))]
    queries = [int(x) for x in rng.integers(-10**6, 10**6, 300)]
    res = sim.solve_arbitrary_unordered_lines(lines, queries)
    assert res["lichao_max_diff"] == 0


def test_arbitrary_order_lichao_exact_vs_naive():
    rng = np.random.default_rng(202)
    lines = [(int(m), int(b)) for m, b in zip(rng.integers(-500, 500, 400), rng.integers(-100_000, 100_000, 400))]
    queries = [int(x) for x in rng.integers(-500, 500, 400)]
    lc = sim.LiChaoSegmentTree(queries)
    for m, b in lines:
        lc.add_line(m, b)
    for x in queries:
        assert lc.query(x) == min(m * x + b for m, b in lines)


def test_dynamic_batching_dp_exactness_int():
    S, C_setup = sim.generate_chunk_problem_int(N=600, seed=303)
    dp_naive, _ = sim.solve_dp_naive(S, C_setup)
    dp_cht, cht = sim.solve_dp_cht(S, C_setup)
    dp_lc, _ = sim.solve_dp_lichao(S, C_setup)
    assert dp_cht == dp_naive
    assert dp_lc == dp_naive
    assert cht.back_pops + cht.front_pops <= 601


def test_dynamic_batching_dp_fp64_exactness():
    rng = np.random.default_rng(404)
    S = [0.0] + np.cumsum(rng.uniform(0.1, 3.0, size=400)).tolist()
    C = 42.5
    dp_n, _ = sim.solve_dp_naive(S, C)
    dp_c, _ = sim.solve_dp_cht(S, C)
    dp_l, _ = sim.solve_dp_lichao(S, C)
    assert max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(dp_c, dp_n)) < 1e-12
    assert max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(dp_l, dp_n)) < 1e-12


def test_amortized_pop_bound_strictly_linear():
    S, C = sim.generate_chunk_problem_int(N=1000, seed=505)
    _, cht = sim.solve_dp_cht(S, C)
    total_pops = cht.back_pops + cht.front_pops
    assert total_pops + len(cht.hull) == cht.pushes
    assert total_pops <= cht.pushes


def test_massive_eval_collapse_at_n2000():
    S, C = sim.generate_chunk_problem_int(N=2000, seed=606)
    dp_n, evals_n = sim.solve_dp_naive(S, C)
    dp_c, cht = sim.solve_dp_cht(S, C)
    dp_l, lc = sim.solve_dp_lichao(S, C)
    assert dp_c == dp_n and dp_l == dp_n
    assert evals_n / cht.line_evals > 200.0
    assert evals_n / lc.line_evals > 15.0


def test_deque_cht_fails_on_non_monotone_slopes():
    """Confirm MonotoneDequeCHT requires monotone slopes while Li-Chao handles arbitrary slopes."""
    lines = [(0, 0), (-5, 10), (5, 10), (-1, 2), (3, -5)]
    queries = [-10, -5, 0, 5, 10]
    res = sim.solve_arbitrary_unordered_lines(lines, queries)
    assert res["lichao_max_diff"] == 0
    assert res["cht_wrong_queries"] > 0
