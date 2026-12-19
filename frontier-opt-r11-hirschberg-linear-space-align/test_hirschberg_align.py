"""
frontier-opt-r11-hirschberg-linear-space-align/test_hirschberg_align.py
Unit tests verifying exactness, edge cases, weighted costs, replay validity,
geometric time bound, and linear-space memory collapse for Hirschberg alignment.
"""

import numpy as np
import pytest

from sim import (
    generate_mutated_pair,
    hirschberg_align,
    replay_alignment,
    standard_nw_align,
)


def _assert_exact_match(a, b, sub_cost=1, del_cost=1, ins_cost=1):
    res_std = standard_nw_align(a, b, sub_cost=sub_cost, del_cost=del_cost, ins_cost=ins_cost)
    res_h = hirschberg_align(a, b, sub_cost=sub_cost, del_cost=del_cost, ins_cost=ins_cost)

    assert res_h.cost == res_std.cost, f"Cost mismatch: Hirschberg={res_h.cost} vs Std={res_std.cost}"

    src_s, tgt_s, cost_s = replay_alignment(res_std.ops, sub_cost, del_cost, ins_cost)
    assert src_s == list(a) and tgt_s == list(b) and cost_s == res_std.cost

    src_h, tgt_h, cost_h = replay_alignment(res_h.ops, sub_cost, del_cost, ins_cost)
    assert src_h == list(a) and tgt_h == list(b) and cost_h == res_h.cost
    return res_std, res_h


def test_empty_strings():
    _assert_exact_match([], [])
    _, rh1 = _assert_exact_match([1, 2, 3, 4], [])
    assert rh1.cost == 4
    _, rh2 = _assert_exact_match([], [5, 6, 7])
    assert rh2.cost == 3


def test_identical_strings():
    seq = [0, 1, 2, 3, 1, 0, 2, 3, 3, 2, 1, 0] * 10
    _, rh = _assert_exact_match(seq, seq)
    assert rh.cost == 0
    assert all(op[0] == "M" for op in rh.ops)


def test_completely_disjoint_strings():
    a = [0, 1, 2, 3] * 25
    b = [4, 5, 6, 7] * 25
    _, rh = _assert_exact_match(a, b)
    assert rh.cost == len(a)


def test_asymmetric_lengths_n_much_greater_than_m():
    rng = np.random.default_rng(101)
    a = rng.integers(0, 5, size=300).tolist()
    b = rng.integers(0, 5, size=19).tolist()
    res_std, res_h = _assert_exact_match(a, b)
    # Peak memory must scale with min(N, M) = 19, not N = 300
    assert res_h.peak_dp_bytes == 3 * (len(b) + 1) * 4
    assert res_std.peak_dp_bytes > 20 * res_h.peak_dp_bytes


def test_asymmetric_lengths_m_much_greater_than_n():
    rng = np.random.default_rng(202)
    a = rng.integers(0, 5, size=17).tolist()
    b = rng.integers(0, 5, size=310).tolist()
    res_std, res_h = _assert_exact_match(a, b, sub_cost=2, del_cost=1, ins_cost=3)
    # Orientation swap guarantees peak memory scales with min(N, M) = 17, not M = 310
    assert res_h.peak_dp_bytes == 3 * (len(a) + 1) * 4
    assert res_std.peak_dp_bytes > 20 * res_h.peak_dp_bytes


def test_weighted_and_asymmetric_costs():
    rng = np.random.default_rng(303)
    a = rng.integers(0, 4, size=85).tolist()
    b = rng.integers(0, 4, size=92).tolist()
    # Standard weighted substitution > indel, and asymmetric del vs ins costs
    _assert_exact_match(a, b, sub_cost=3, del_cost=1, ins_cost=1)
    _assert_exact_match(a, b, sub_cost=2, del_cost=5, ins_cost=1)
    _assert_exact_match(a, b, sub_cost=4, del_cost=2, ins_cost=3)


def test_odd_and_prime_lengths_no_off_by_one():
    rng = np.random.default_rng(404)
    for n, m in [(1, 1), (1, 7), (7, 1), (2, 3), (3, 2), (13, 29), (37, 19), (63, 65)]:
        a = rng.integers(0, 4, size=n).tolist()
        b = rng.integers(0, 4, size=m).tolist()
        _assert_exact_match(a, b)


def test_geometric_series_cell_bound_at_512():
    a, b = generate_mutated_pair(512, vocab=4, mutation_rate=0.15, seed=7)
    res_std, res_h = _assert_exact_match(a, b)
    ratio = res_h.cells_evaluated / res_std.cells_evaluated
    assert ratio <= 2.0, f"Geometric cell bound violated: {ratio:.4f} > 2.0"


def test_linear_space_memory_collapse_at_1024():
    a, b = generate_mutated_pair(1024, vocab=4, mutation_rate=0.15, seed=9)
    res_std, res_h = _assert_exact_match(a, b)
    mem_reduction = res_std.peak_dp_bytes / res_h.peak_dp_bytes
    assert mem_reduction > 300.0, f"Expected >300x memory collapse at N=1024, got {mem_reduction:.1f}x"
