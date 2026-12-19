"""Pytest suite (8 tests) for Tarjan SCC Condensation & Min-Peak-Memory DAG Scheduler."""

from __future__ import annotations

import numpy as np

from sim import (
    condense_dag,
    execute_dag_numerically,
    is_valid_topo_order,
    kosaraju_scc_iterative,
    make_binary_expression_tree,
    make_cyclic_test_graph,
    make_multibranch_transformer_dag,
    make_unet_multiscale_dag,
    probe_deep_chain_iterative_vs_recursive,
    schedule_bfs,
    schedule_min_peak_memory,
    simulate_peak_memory,
    tarjan_scc_iterative,
)


def test_tarjan_matches_kosaraju_on_cyclic_graph() -> None:
    """Tarjan O(V+E) SCC partition matches Kosaraju 100% on cyclic graph with 5 planted cycles."""
    adj = make_cyclic_test_graph(200)
    sccs_t, _ = tarjan_scc_iterative(200, adj)
    sccs_k = kosaraju_scc_iterative(200, adj)
    assert {frozenset(c) for c in sccs_t} == {frozenset(c) for c in sccs_k}
    # Verify planted cycle sizes (4, 7, 10, 15, 20) are preserved as SCCs
    sizes = sorted(len(c) for c in sccs_t if len(c) > 1)
    assert sizes == [4, 7, 10, 15, 20]


def test_tarjan_singletons_and_disconnected_components() -> None:
    """Handles isolated singletons, disconnected cycles, and self-loops accurately."""
    # 0, 1 isolated; 2<->3 cycle; 4->4 self-loop; 5->6->7->5 cycle
    adj = [[], [], [3], [2], [4], [6], [7], [5]]
    sccs, cid = tarjan_scc_iterative(8, adj)
    got = {frozenset(c) for c in sccs}
    expected = {frozenset({0}), frozenset({1}), frozenset({2, 3}), frozenset({4}), frozenset({5, 6, 7})}
    assert got == expected
    assert cid[2] == cid[3] and cid[5] == cid[6] == cid[7]


def test_condensation_dag_is_strictly_acyclic() -> None:
    """Contracting every SCC yields a strictly acyclic DAG with valid topological order."""
    adj = make_cyclic_test_graph(200)
    sccs, cid = tarjan_scc_iterative(200, adj)
    cond = condense_dag(200, adj, sccs, cid)
    order = schedule_bfs(len(sccs), cond)
    assert len(order) == len(sccs)
    assert is_valid_topo_order(len(sccs), cond, order)


def test_sethi_ullman_tree_exact_peak_memory_optimality() -> None:
    """On height-h binary trees, Sethi-Ullman hits h+2 peak (with parent+children live) vs 2^h+1 BFS."""
    for h in (4, 7, 10):
        n, adj, sizes = make_binary_expression_tree(h)
        bfs_ord = schedule_bfs(n, adj)
        opt_ord = schedule_min_peak_memory(n, adj, sizes)
        bfs_peak, _ = simulate_peak_memory(n, adj, sizes, bfs_ord)
        opt_peak, _ = simulate_peak_memory(n, adj, sizes, opt_ord)
        # During op execution, parent output + its 2 children are live -> h + 2 vs 2^h + 1
        assert opt_peak == float(h + 2)
        assert bfs_peak == float((1 << h) + 1)
        assert bfs_peak / opt_peak > (1 << h) / (h + 2)


def test_buffer_reuse_and_final_live_memory_exact() -> None:
    """All intermediate tensors are freed immediately after last consumer; only sink remains live."""
    n, adj, sizes = make_multibranch_transformer_dag(num_stages=8, branches=8, branch_depth=4)
    opt_ord = schedule_min_peak_memory(n, adj, sizes)
    peak, final_live = simulate_peak_memory(n, adj, sizes, opt_ord)
    # Only the single final sink node (size 4.0) should remain live at termination
    assert final_live == 4.0
    assert peak < sum(sizes) * 0.05


def test_numerical_execution_equivalence_bfs_vs_min_peak() -> None:
    """BFS and Min-Peak-Memory schedules produce identical floating-point outputs (< 1e-12)."""
    for n, adj, sizes in (
        make_binary_expression_tree(7),
        make_multibranch_transformer_dag(num_stages=8, branches=8, branch_depth=4),
        make_unet_multiscale_dag(num_blocks=16, branches=4),
    ):
        bfs_ord = schedule_bfs(n, adj)
        opt_ord = schedule_min_peak_memory(n, adj, sizes)
        v_bfs = execute_dag_numerically(n, adj, bfs_ord)
        v_opt = execute_dag_numerically(n, adj, opt_ord)
        assert float(np.max(np.abs(v_bfs - v_opt))) < 1e-12


def test_peak_memory_reduction_transformer_and_unet() -> None:
    """Min-Peak scheduler slashes peak activation RAM by >3x on Transformer MoE and >2x on U-Net."""
    n_t, adj_t, sz_t = make_multibranch_transformer_dag(num_stages=16, branches=8, branch_depth=4)
    p_bfs_t, _ = simulate_peak_memory(n_t, adj_t, sz_t, schedule_bfs(n_t, adj_t))
    p_opt_t, _ = simulate_peak_memory(n_t, adj_t, sz_t, schedule_min_peak_memory(n_t, adj_t, sz_t))
    assert p_bfs_t / p_opt_t > 3.5

    n_u, adj_u, sz_u = make_unet_multiscale_dag(num_blocks=36, branches=6)
    p_bfs_u, _ = simulate_peak_memory(n_u, adj_u, sz_u, schedule_bfs(n_u, adj_u))
    p_opt_u, _ = simulate_peak_memory(n_u, adj_u, sz_u, schedule_min_peak_memory(n_u, adj_u, sz_u))
    assert p_bfs_u / p_opt_u > 2.5


def test_iterative_tarjan_survives_deep_chain_where_recursive_overflows() -> None:
    """Iterative Tarjan succeeds on V=2500 linear chain while recursive Python DFS raises RecursionError."""
    iter_ok, rec_overflowed = probe_deep_chain_iterative_vs_recursive(2500)
    assert iter_ok is True
    assert rec_overflowed is True
