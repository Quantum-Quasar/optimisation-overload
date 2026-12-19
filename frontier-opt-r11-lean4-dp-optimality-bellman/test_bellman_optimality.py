"""Pytest suite for Lean 4 Bellman Principle of Optimality & Quadrangle DP Auditor."""

import pytest

import sim
import verify


def test_lean4_proofs_compile_pure_init() -> None:
    count = verify.verify_lean_proofs()
    assert count >= 16


def test_bellman_subpath_optimality_on_shortest_path_tree() -> None:
    edges = sim.make_random_graph(40, 200, allow_negative=False, seed=801)
    dist, pred = sim.dijkstra(40, edges, src=0)
    audit = sim.audit_shortest_path_certificate(40, edges, 0, dist, pred)
    assert audit["certified_optimal"] is True

    # Reconstruct path 0 -> ... -> v and verify every intermediate prefix matches shortest dist[u]
    edge_w = {}
    for u, v, w in edges:
        edge_w[(u, v)] = min(w, edge_w.get((u, v), w))
    for target in (10, 25, 39):
        path = []
        cur = target
        while cur is not None:
            path.append(cur)
            cur = pred[cur]
        path.reverse()
        assert path[0] == 0
        running = 0
        for a, b in zip(path, path[1:]):
            running += edge_w[(a, b)]
            assert running == dist[b]


def test_bellman_ford_signed_graph_dual_certificate() -> None:
    edges = sim.make_random_graph(64, 320, allow_negative=True, seed=402)
    dist, pred, has_neg_cycle = sim.bellman_ford(64, edges, src=0)
    assert has_neg_cycle is False
    audit = sim.audit_shortest_path_certificate(64, edges, 0, dist, pred)
    assert audit["certified_optimal"] is True
    assert audit["dual_violations"] == 0
    assert audit["tight_violations"] == 0


def test_negative_cycle_detection() -> None:
    cyc_edges = [(0, 1, 3), (1, 2, -7), (2, 0, 2)]
    _, _, has_neg = sim.bellman_ford(3, cyc_edges, src=0)
    assert has_neg is True


def test_dijkstra_fails_on_negative_edges_caught_by_auditor() -> None:
    diag = sim.run_graveyard_diagnostics()
    assert diag["dijkstra_neg_edge_certified"] is False
    assert diag["dijkstra_neg_edge_dist_v4"] == 5.0
    assert diag["bellman_ford_neg_edge_certified"] is True
    assert diag["bellman_ford_neg_edge_dist_v4"] == -4.0


def test_quadrangle_total_monotonicity_check() -> None:
    oracle = sim.MongeOracle(128, seed=911)
    assert sim.verify_monge_property(oracle, samples=3000, seed=1) is True


def test_smawk_and_dc_exact_match_vs_brute_force() -> None:
    for n in (128, 256):
        oracle = sim.MongeOracle(n, seed=700 + n)
        bf_arg, bf_min, bf_evals = sim.brute_force_row_minima(oracle)
        dc_arg, dc_min, dc_evals = sim.divide_and_conquer_row_minima(oracle)
        sm_arg, sm_min, sm_evals = sim.smawk_row_minima(oracle)

        assert all(bf_arg[i] <= bf_arg[i + 1] for i in range(n - 1))
        assert dc_min == bf_min
        assert sm_min == bf_min
        assert dc_evals < bf_evals / 10
        assert sm_evals < bf_evals / 10


def test_memoization_collapse_matches_lean_theorem17() -> None:
    val_n, naive_calls, val_m, memo_calls = sim.fib_call_counts(30)
    assert val_n == val_m == 832040
    assert naive_calls == 2692537
    assert memo_calls == 31
    assert naive_calls / memo_calls > 86000.0


def test_deterministic_reproducibility() -> None:
    r1 = sim.run_all_audits()
    r2 = sim.run_all_audits()
    assert r1 == r2
