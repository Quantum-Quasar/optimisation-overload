"""Unit and numerical-parity tests for `native-sparse-attn-nsa-bwd/`."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from nsa_kernels import (
    B200_SPEC,
    H100_SPEC,
    build_inverted_csr,
    deterministic_tree_sum,
    inv_csr_load_balanced_bwd_reduce,
    nsa_forward_and_backward,
    nsa_roofline_analysis,
    simulate_zipfian_backward_contention,
)
from verify import finite_diff_grad_check


def test_nsa_analytical_backward_matches_finite_diff():
    errs = finite_diff_grad_check(seed=7)
    assert errs["max_err_dQ"] < 1e-8
    assert errs["max_err_dK"] < 1e-8
    assert errs["max_err_dV"] < 1e-8
    assert errs["max_err_dg"] < 1e-8


def test_nsa_causality_invariance():
    """Modifying future K, V tokens (> t) must not affect output O[:, t, :]."""
    rng = np.random.default_rng(11)
    G, L, d = 4, 32, 8
    Q = rng.standard_normal((G, L, d))
    K = rng.standard_normal((L, d))
    V = rng.standard_normal((L, d))
    gates = rng.uniform(0.2, 0.8, size=(G, L, 3))
    Wk = np.ones(8) / 8.0
    Wv = np.ones(8) / 8.0
    dO = np.zeros_like(Q)

    out1 = nsa_forward_and_backward(Q, K, V, gates, Wk, Wv, dO)["O"]
    K2 = K.copy()
    V2 = V.copy()
    K2[16:] += 5.0
    V2[16:] -= 3.0
    out2 = nsa_forward_and_backward(Q, K2, V2, gates, Wk, Wv, dO)["O"]
    assert float(np.max(np.abs(out1[:, :16, :] - out2[:, :16, :]))) == 0.0


def test_inv_csr_edge_conservation_and_fp64_parity():
    rng = np.random.default_rng(99)
    N_q, B, k, d = 64, 32, 4, 12
    sel = [np.sort(rng.choice(B, size=k, replace=False)) for _ in range(N_q)]
    edge_dk = rng.standard_normal((N_q, k, d))

    indptr, q_idx, degs = build_inverted_csr(sel, B)
    assert int(indptr[-1]) == N_q * k
    assert int(np.sum(degs)) == N_q * k
    assert len(q_idx) == N_q * k

    dK_inv, stats = inv_csr_load_balanced_bwd_reduce(edge_dk, sel, B, tau_split=8, dtype=np.float64)
    dK_ref = np.zeros((B, d), dtype=np.float64)
    for q in range(N_q):
        for s, b in enumerate(sel[q]):
            dK_ref[int(b)] += edge_dk[q, s]
    assert float(np.max(np.abs(dK_inv - dK_ref))) < 1e-13
    assert stats["atomic_collisions"] == 0.0


def test_deterministic_tree_sum_exact():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((137, 8)).astype(np.float32)
    s1 = deterministic_tree_sum(x)
    s2 = deterministic_tree_sum(x)
    assert np.array_equal(s1, s2)
    assert float(np.max(np.abs(s1.astype(np.float64) - np.sum(x.astype(np.float64), axis=0)))) < 1e-4


def test_zipfian_contention_falsifies_atomic_and_unsplit():
    res = simulate_zipfian_backward_contention(
        num_queries=512, num_kv_blocks=512, top_n=16, zipf_alpha=1.35, tau_split=32, gpu=B200_SPEC, seed=42
    )
    assert res["inv_determinism_diff"] == 0.0
    assert res["atomic_nondet_max_diff"] > 1e-4
    assert res["speedup_vs_unsplit_x"] > 3.0
    assert res["speedup_vs_atomic_x"] > 50.0


def test_roofline_falsifies_per_head_independent_selection():
    b200 = nsa_roofline_analysis(seq_len=65_536, gqa_group_size=16, gpu=B200_SPEC)
    h100 = nsa_roofline_analysis(seq_len=65_536, gqa_group_size=16, gpu=H100_SPEC)
    assert b200["fine_kv_hbm_inflation_per_head_x"] == 16.0
    assert b200["speedup_gqa_vs_per_head_x"] > 2.5
    assert h100["speedup_gqa_vs_per_head_x"] > 2.5
    assert b200["speedup_gqa_vs_dense_x"] > 8.5
