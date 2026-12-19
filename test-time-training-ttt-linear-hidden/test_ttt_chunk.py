"""Unit and numerical-parity pytest suite for `test-time-training-ttt-linear-hidden`."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from sim import (
    evaluate_chunk_throughput,
    run_chunk_sweep,
    run_stability_sweep,
    ttt_dual_chunk,
    ttt_primal_chunk,
    verify_primal_dual_equivalence,
)


def test_primal_vs_dual_exact_fp64_parity() -> None:
    """Matches Theorem 1: Dual-form mini-batch matches Primal to <1e-13 across b in {1,16,32,64}."""
    eq = verify_primal_dual_equivalence(seq_len=512, d=64, chunk_sizes=(1, 16, 32, 64))
    for b, (o_err, w_err) in eq.items():
        assert o_err < 1e-13, f"Chunk b={b} output parity failed: {o_err}"
        assert w_err < 1e-13, f"Chunk b={b} state parity failed: {w_err}"


def test_primal_vs_dual_nonuniform_token_step_sizes() -> None:
    """Primal-vs-dual equivalence holds even with arbitrary token-varying step sizes eta_j."""
    rng = np.random.default_rng(123)
    d, b = 32, 24
    W0 = rng.normal(0.0, 0.2, size=(d, d))
    Q = rng.normal(0.0, 0.3, size=(d, b))
    K = rng.normal(0.0, 0.3, size=(d, b))
    V = rng.normal(0.0, 0.3, size=(d, b))
    etas = rng.uniform(0.01, 0.4, size=(b,))
    Op, Wp = ttt_primal_chunk(W0, Q, K, V, etas)
    Od, Wd = ttt_dual_chunk(W0, Q, K, V, etas)
    assert float(np.max(np.abs(Op - Od))) < 1e-13
    assert float(np.max(np.abs(Wp - Wd))) < 1e-13


def test_spectral_stability_boundary_at_two_over_L() -> None:
    """Matches Theorems 2 & 3: eta*L <= 1.90 stays bounded; eta*L >= 2.50 diverges exponentially."""
    rows = {r.label: r for r in run_stability_sweep()}
    assert rows["fixed_etaL_1.00"].diverged is False
    assert rows["fixed_etaL_1.90"].diverged is False
    assert rows["fixed_etaL_2.05"].final_mse > 10.0 * rows["fixed_etaL_1.90"].final_mse
    assert rows["fixed_etaL_2.50"].diverged is True
    assert rows["fixed_etaL_3.00"].diverged is True
    assert rows["tttchunk_stableopt"].diverged is False
    assert rows["tttchunk_stableopt"].max_state_norm < 10.0


def test_o1_hidden_state_memory_vs_kv_cache() -> None:
    """Matches Theorems 5 & 6: TTT state stays O(1) (1.00 MB) while KV cache scales linearly (1024x at 64K)."""
    m4k = evaluate_chunk_throughput(64, seq_len=4096)
    m64k = evaluate_chunk_throughput(64, seq_len=65536)
    assert abs(m4k.ttt_state_mb - m64k.ttt_state_mb) < 1e-12
    assert abs(m64k.kv_cache_mb - 16.0 * m4k.kv_cache_mb) < 1e-12
    assert abs(m64k.mem_reduction_x - 1024.0) < 1e-9


def test_chunk_throughput_speedup_and_ai_monotonicity() -> None:
    """Matches Theorems 7 & 8: AI increases monotonically with b; b=16..64 gives 15x-52x speedup vs b=1."""
    rows = {r.chunk_size: r for r in run_chunk_sweep()}
    assert rows[1].arith_intensity < rows[16].arith_intensity < rows[32].arith_intensity < rows[64].arith_intensity
    assert rows[16].speedup_vs_seq_b1 >= 15.0
    assert rows[32].speedup_vs_seq_b1 >= 28.0
    assert rows[64].speedup_vs_seq_b1 >= 50.0
    assert rows[64].tc_efficiency_pct == 100.0


def test_oversized_chunk_degrades_online_mse_via_stale_gradients() -> None:
    """Over-chunking to b=512 inflates drifting-target online MSE >10x vs b=64."""
    rows = {r.chunk_size: r for r in run_chunk_sweep()}
    assert rows[512].online_mse > 10.0 * rows[64].online_mse
    assert rows[512].online_mse > 25.0 * rows[32].online_mse
