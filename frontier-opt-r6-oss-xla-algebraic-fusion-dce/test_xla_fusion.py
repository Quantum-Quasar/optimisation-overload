"""Pytest suite for frontier-opt-r6-oss-xla-algebraic-fusion-dce."""

from __future__ import annotations

import numpy as np

from sim import (
    HloGraph,
    HloNode,
    execute_graph,
    optimize_graph,
    pass_algebraic_simplifier,
    pass_dce,
    run_benchmarks,
)
from verify import verify_lean_proofs


def test_lean4_proofs_compile_cleanly():
    n_thms = verify_lean_proofs()
    assert n_thms >= 10


def test_transpose_pair_cancellation_exact():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((4, 8, 16))
    g = HloGraph(
        name="t_pair",
        nodes=[
            HloNode("X", "PARAM", [], shape=(4, 8, 16)),
            HloNode("t1", "TRANSPOSE", ["X"], {"perm": (2, 0, 1)}, shape=(16, 4, 8)),
            HloNode("t2", "TRANSPOSE", ["t1"], {"perm": (1, 2, 0)}, shape=(4, 8, 16)),
        ],
        outputs=["t2"],
    )
    out0, st0 = execute_graph(g, {"X": X})
    g_opt = pass_dce(pass_algebraic_simplifier(g))
    out1, st1 = execute_graph(g_opt, {"X": X})
    assert np.max(np.abs(out0["t2"] - out1[g_opt.outputs[0]])) == 0.0
    assert st1.kernel_launches == 0 and st0.kernel_launches == 2


def test_reshape_chaining_and_identity_elimination():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((4, 8, 16))
    g = HloGraph(
        name="r_chain",
        nodes=[
            HloNode("X", "PARAM", [], shape=(4, 8, 16)),
            HloNode("r1", "RESHAPE", ["X"], {"shape": (32, 16)}, shape=(32, 16)),
            HloNode("r2", "RESHAPE", ["r1"], {"shape": (4, 8, 16)}, shape=(4, 8, 16)),
        ],
        outputs=["r2"],
    )
    out0, _ = execute_graph(g, {"X": X})
    g_opt = pass_dce(pass_algebraic_simplifier(g))
    out1, st1 = execute_graph(g_opt, {"X": X})
    assert np.max(np.abs(out0["r2"] - out1[g_opt.outputs[0]])) == 0.0
    assert st1.kernel_launches == 0


def test_broadcast_pushdown_cuts_elementwise_ops_exact():
    rng = np.random.default_rng(3)
    v = rng.standard_normal((4, 16))
    g = HloGraph(
        name="bcast_push",
        nodes=[
            HloNode("v", "PARAM", [], shape=(4, 16)),
            HloNode("b", "BROADCAST", ["v"], {"axis": 1, "repeats": 32}, shape=(4, 32, 16)),
            HloNode("u", "UNARY", ["b"], {"fn": "silu"}, shape=(4, 32, 16)),
        ],
        outputs=["u"],
    )
    out0, st0 = execute_graph(g, {"v": v})
    g_opt = pass_dce(pass_algebraic_simplifier(g))
    out1, st1 = execute_graph(g_opt, {"v": v})
    assert np.max(np.abs(out0["u"] - out1["u"])) < 1e-15
    assert st1.elementwise_ops == st0.elementwise_ops // 32


def test_dce_prunes_dead_subgraph_and_preserves_output():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((4, 16))
    g = HloGraph(
        name="dce_test",
        nodes=[
            HloNode("X", "PARAM", [], shape=(4, 16)),
            HloNode("live", "UNARY", ["X"], {"fn": "tanh"}, shape=(4, 16)),
            HloNode("dead_a", "UNARY", ["X"], {"fn": "silu"}, shape=(4, 16)),
            HloNode("dead_b", "BINARY", ["dead_a", "X"], {"fn": "add"}, shape=(4, 16)),
        ],
        outputs=["live"],
    )
    out0, st0 = execute_graph(g, {"X": X})
    g_dce = pass_dce(g)
    out1, st1 = execute_graph(g_dce, {"X": X})
    assert np.max(np.abs(out0["live"] - out1["live"])) == 0.0
    assert st1.node_count == 2 and st0.node_count == 4


def test_all_benchmarks_achieve_high_hbm_reduction_and_exact_parity():
    rows = run_benchmarks()
    assert len(rows) == 3
    for r in rows:
        assert r.max_abs_diff < 1e-12
        assert r.hbm_reduction >= 3.5
        assert r.opt_kernels == 1


def test_determinism_across_repeated_benchmark_runs():
    assert run_benchmarks() == run_benchmarks()
