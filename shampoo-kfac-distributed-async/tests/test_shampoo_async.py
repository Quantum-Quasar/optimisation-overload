"""Unit and parity tests for shampoo-kfac-distributed-async."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from simulator import (
    ClusterConfig,
    ProblemSpec,
    coupled_newton_inv_fourth_root_step,
    run_optimizer_benchmark,
    simulate_distributed_schedule,
    sym_inv_fourth_root,
)


def test_sym_inv_fourth_root_exactness():
    rng = np.random.default_rng(7)
    G = rng.standard_normal((8, 8))
    A = G @ G.T + 0.1 * np.eye(8)
    X = sym_inv_fourth_root(A, eps=0.0)
    X4 = X @ X @ X @ X
    err = np.linalg.norm(A @ X4 - np.eye(8))
    assert err < 1e-11


def test_coupled_newton_contracts_residual():
    rng = np.random.default_rng(11)
    G = rng.standard_normal((8, 8))
    A0 = G @ G.T + 1.0 * np.eye(8)
    A1 = A0 + 0.08 * np.eye(8)
    X0 = sym_inv_fourth_root(A0, eps=0.0)
    r0 = np.linalg.norm(np.eye(8) - A1 @ (X0 @ X0 @ X0 @ X0))
    X1 = coupled_newton_inv_fourth_root_step(A1, X0, damping=0.25)
    r1 = np.linalg.norm(np.eye(8) - A1 @ (X1 @ X1 @ X1 @ X1))
    assert r1 < r0


def test_async_coupled_newton_beats_adamw_and_stale_dead_end():
    res = run_optimizer_benchmark(ProblemSpec())
    async_lr = res["Async-Amortized-Shampoo-Coupled-Newton"]["loss_ratio"]
    adam_lr = res["AdamW-Diag"]["loss_ratio"]
    stale_lr = res["Unregularized-Stale-Shampoo"]["loss_ratio"]
    assert async_lr < adam_lr
    assert async_lr < 0.05
    assert stale_lr > 10.0 * async_lr


def test_block_kronecker_hybrid_converges_and_cuts_eig_calls():
    res = run_optimizer_benchmark(ProblemSpec())
    blk = res["Block-Kronecker-Async-KFAC-Hybrid"]
    sync = res["Sync-Exact-Shampoo"]
    assert blk["loss_ratio"] < res["AdamW-Diag"]["loss_ratio"]
    assert blk["eig_calls"] < sync["eig_calls"] / 10.0


def test_distributed_schedule_zero_stall_and_exact_block_ratios():
    sched = simulate_distributed_schedule(ClusterConfig())
    blk = sched["Block-Kronecker-Async-KFAC-Hybrid"]
    async_full = sched["Async-Amortized-Shampoo-Coupled-Newton"]
    sync_full = sched["Sync-AllReduce-Full-Shampoo"]
    assert blk["exposed_stall_ms"] == 0.0
    assert async_full["exposed_stall_ms"] == 0.0
    assert abs(blk["block_flop_reduction_x"] - 16.0) < 1e-12
    assert abs(blk["block_mem_reduction_x"] - 4.0) < 1e-12
    assert sync_full["step_ms"] > 2.0 * blk["step_ms"]
