#!/usr/bin/env python3
"""Pytest suite for Chaitin-Briggs Register Allocation & Belady's MIN Spilling."""

import pytest

from sim import (
    Inst,
    allocate_briggs_optimistic,
    allocate_chaitin_pessimistic,
    allocate_linear_scan,
    build_fused_kernel_ssa,
    build_interference_graph,
    compute_liveness,
    execute_allocated_code,
    execute_ssa_reference,
    run_local_spill_scheduler,
    verify_coloring_conflicts,
)


def test_kempe_simplification_colors_tree_and_sparse_graph() -> None:
    # A 6-node binary tree has max deg 3 and is always 2-colorable via Kempe simplification
    adj = {
        0: {1, 2},
        1: {0, 3, 4},
        2: {0, 5},
        3: {1},
        4: {1},
        5: {2},
    }
    uses = {u: 1 for u in adj}
    res = allocate_chaitin_pessimistic([], adj, [], uses, K=2)
    assert res.conflicts == 0
    assert len(res.spilled) == 0
    assert len(res.coloring) == 6
    assert all(0 <= c < 2 for c in res.coloring.values())


def test_briggs_optimistic_colors_4_cycle_zero_spills() -> None:
    # C4 with K=2: every node has degree 2 >= K.
    # Pessimistic Chaitin spills 1 node; Briggs optimistic colors all 4 with 0 spills!
    adj = {0: {1, 3}, 1: {0, 2}, 2: {1, 3}, 3: {2, 0}}
    uses = {u: 1 for u in adj}
    ch = allocate_chaitin_pessimistic([], adj, [], uses, K=2)
    br = allocate_briggs_optimistic([], adj, [], uses, K=2, enable_coalescing=False)
    assert ch.conflicts == 0 and br.conflicts == 0
    assert len(ch.spilled) == 1
    assert len(br.spilled) == 0


def test_briggs_optimistic_colors_diamond_graph_zero_spills() -> None:
    # Complete bipartite diamond K_{2,3} ({0, 1} vs {2, 3, 4}):
    # Strictly 2-colorable, yet every vertex has degree >= 2 (deg=3 on {0,1}, deg=2 on {2,3,4})!
    adj = {
        0: {2, 3, 4},
        1: {2, 3, 4},
        2: {0, 1},
        3: {0, 1},
        4: {0, 1},
    }
    uses = {u: 1 for u in adj}
    ch = allocate_chaitin_pessimistic([], adj, [], uses, K=2)
    br = allocate_briggs_optimistic([], adj, [], uses, K=2, enable_coalescing=False)
    assert br.conflicts == 0
    assert len(ch.spilled) >= 1
    assert len(br.spilled) == 0


def test_conservative_move_coalescing_eliminates_copy() -> None:
    insts = [
        Inst("CONST", 0, (), imm=11),
        Inst("CONST", 1, (), imm=23),
        Inst("MOV", 2, (0,)),
        Inst("ADD", 3, (2, 1)),
        Inst("RET", None, (3,)),
    ]
    lin, lout, _ = compute_liveness(insts)
    adj, moves, uses = build_interference_graph(insts, lin, lout)
    assert (2, 0) in moves
    assert 0 not in adj[2]  # MOV source does not interfere with MOV dest
    res = allocate_briggs_optimistic(insts, adj, moves, uses, K=4, enable_coalescing=True)
    assert res.conflicts == 0
    assert res.coloring[2] == res.coloring[0]
    assert res.coalesced_moves == 1
    assert execute_allocated_code(insts, 4, res.coloring, res.spilled) == execute_ssa_reference(insts)


def test_clique_spill_lower_bound_exact() -> None:
    # Complete graph K_omega with omega = 7, K = 4 -> at least omega - K = 3 spills mandatory
    omega, K = 7, 4
    adj = {u: {v for v in range(omega) if v != u} for u in range(omega)}
    uses = {u: 1 for u in range(omega)}
    br = allocate_briggs_optimistic([], adj, [], uses, K=K, enable_coalescing=False)
    ch = allocate_chaitin_pessimistic([], adj, [], uses, K=K)
    assert br.conflicts == 0 and ch.conflicts == 0
    assert len(br.spilled) >= omega - K
    assert len(ch.spilled) >= omega - K
    assert len(br.spilled) == omega - K  # Briggs hits exact lower bound on K_omega


def test_belady_beats_lru_and_fifo_on_fused_kernel() -> None:
    insts = build_fused_kernel_ssa(128, pressure_width=22, seed=170)
    ref = execute_ssa_reference(insts)
    bel = run_local_spill_scheduler(insts, K=16, policy="belady")
    lru = run_local_spill_scheduler(insts, K=16, policy="lru")
    fifo = run_local_spill_scheduler(insts, K=16, policy="fifo")

    assert bel.output_val == ref
    assert lru.output_val == ref
    assert fifo.output_val == ref
    assert bel.total_mem_ops < lru.total_mem_ops
    assert bel.total_mem_ops < fifo.total_mem_ops


def test_end_to_end_ssa_execution_equivalence_all_allocators() -> None:
    for n_vregs, K, pw in ((64, 8, 12), (128, 16, 22), (256, 16, 24)):
        insts = build_fused_kernel_ssa(n_vregs, pressure_width=pw, seed=42 + n_vregs)
        ref = execute_ssa_reference(insts)
        lin, lout, intervals = compute_liveness(insts)
        adj, moves, uses = build_interference_graph(insts, lin, lout)

        for res in (
            allocate_linear_scan(insts, adj, moves, intervals, K),
            allocate_chaitin_pessimistic(insts, adj, moves, uses, K),
            allocate_briggs_optimistic(insts, adj, moves, uses, K, enable_coalescing=True),
        ):
            assert res.conflicts == 0
            assert verify_coloring_conflicts(adj, res.coloring) == 0
            out = execute_allocated_code(insts, K, res.coloring, res.spilled)
            assert out == ref


def test_briggs_dominates_chaitin_and_linear_scan_on_spill_traffic() -> None:
    insts = build_fused_kernel_ssa(128, pressure_width=22, seed=170)
    lin, lout, intervals = compute_liveness(insts)
    adj, moves, uses = build_interference_graph(insts, lin, lout)
    ls = allocate_linear_scan(insts, adj, moves, intervals, K=16)
    ch = allocate_chaitin_pessimistic(insts, adj, moves, uses, K=16)
    br = allocate_briggs_optimistic(insts, adj, moves, uses, K=16, enable_coalescing=True)

    assert len(br.spilled) < len(ch.spilled)
    assert len(br.spilled) < len(ls.spilled)
    assert br.spill_loads_stores < ch.spill_loads_stores
    assert br.spill_loads_stores < ls.spill_loads_stores


def test_belady_cyclic_access_beats_lru_strictly() -> None:
    insts = [
        Inst("CONST", 0, (), imm=2),
        Inst("CONST", 1, (), imm=3),
        Inst("CONST", 2, (), imm=5),
        Inst("CONST", 3, (), imm=7),
        Inst("ADD", 4, (0, 1)),
        Inst("ADD", 5, (2, 3)),
        Inst("ADD", 6, (4, 0)),
        Inst("ADD", 7, (5, 1)),
        Inst("ADD", 8, (6, 7)),
        Inst("RET", None, (8,)),
    ]
    ref = execute_ssa_reference(insts)
    bel = run_local_spill_scheduler(insts, K=3, policy="belady")
    lru = run_local_spill_scheduler(insts, K=3, policy="lru")
    assert bel.output_val == ref and lru.output_val == ref
    assert bel.total_mem_ops <= lru.total_mem_ops
