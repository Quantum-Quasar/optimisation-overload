"""Unit and numerical-parity tests for `cross-layer-kv-sharing-mla-v2/`."""

from __future__ import annotations

import os
import sys
import numpy as np

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from mla_v2_kernels import (
    B200_SPEC,
    H100_SPEC,
    apply_rope,
    cross_layer_mla_v2_group_forward,
    dynrank_waterfill_allocator,
    falsify_coupled_rope_naive_absorb,
    generate_heterogeneous_layer_spectra,
    mla_materialized_reference,
    mla_v2_absorbed_forward,
    mla_v2_hbm_roofline_analysis,
)


def test_rope_relative_position_invariance():
    """Dot product <RoPE(q, t), RoPE(k, s)> depends only on relative offset (t - s)."""
    rng = np.random.default_rng(1)
    q = rng.standard_normal((1, 8, 16))
    k = rng.standard_normal((1, 8, 16))
    pos1 = np.arange(8, dtype=np.float64)
    pos2 = pos1 + 137.0
    d1 = np.einsum("bid,bjd->bij", apply_rope(q, pos1), apply_rope(k, pos1))
    d2 = np.einsum("bid,bjd->bij", apply_rope(q, pos2), apply_rope(k, pos2))
    assert float(np.max(np.abs(d1 - d2))) < 1e-12


def test_mla_v2_absorbed_exact_fp64_parity():
    rng = np.random.default_rng(7)
    n_h, L, d_h, d_v, d_c, d_r, d_model = 4, 32, 16, 12, 10, 8, 24
    pos = np.arange(L, dtype=np.float64)
    q_c = rng.standard_normal((n_h, L, d_h))
    q_r = rng.standard_normal((n_h, L, d_r))
    c_kv = rng.standard_normal((L, d_c))
    k_r = rng.standard_normal((L, d_r))
    W_UK = rng.standard_normal((n_h, d_h, d_c)) / np.sqrt(d_c)
    W_UV = rng.standard_normal((n_h, d_v, d_c)) / np.sqrt(d_c)
    W_O = rng.standard_normal((d_model, n_h, d_v)) / np.sqrt(n_h * d_v)

    ref = mla_materialized_reference(q_c, q_r, c_kv, k_r, W_UK, W_UV, W_O, pos)
    abs_out = mla_v2_absorbed_forward(q_c, q_r, c_kv, k_r, W_UK, W_UV, W_O, pos)
    assert float(np.max(np.abs(abs_out - ref))) < 1e-13


def test_cross_layer_sharing_group_exact_parity():
    rng = np.random.default_rng(19)
    S, n_h, L, d_h, d_v, d_c, d_r, d_model = 3, 4, 24, 12, 12, 8, 6, 16
    pos = np.arange(L, dtype=np.float64)
    c_kv = rng.standard_normal((L, d_c))
    k_r = rng.standard_normal((L, d_r))
    q_c_l = [rng.standard_normal((n_h, L, d_h)) for _ in range(S)]
    q_r_l = [rng.standard_normal((n_h, L, d_r)) for _ in range(S)]
    W_UK_l = [rng.standard_normal((n_h, d_h, d_c)) / np.sqrt(d_c) for _ in range(S)]
    W_UV_l = [rng.standard_normal((n_h, d_v, d_c)) / np.sqrt(d_c) for _ in range(S)]
    W_O_l = [rng.standard_normal((d_model, n_h, d_v)) / np.sqrt(n_h * d_v) for _ in range(S)]

    abs_outs, ref_outs = cross_layer_mla_v2_group_forward(
        q_c_l, q_r_l, c_kv, k_r, W_UK_l, W_UV_l, W_O_l, pos
    )
    for a, r in zip(abs_outs, ref_outs):
        assert float(np.max(np.abs(a - r))) < 1e-13


def test_coupled_rope_naive_absorb_falsified():
    res = falsify_coupled_rope_naive_absorb(L=48, n_h=4, d_h=16, d_c=8, seed=42)
    assert res["score_max_err_unrot"] > 1.0
    assert res["score_rel_l2_unrot"] > 0.75
    assert res["attn_tvd_unrot"] > 0.20


def test_dynrank_waterfill_strictly_beats_uniform():
    spectra = generate_heterogeneous_layer_spectra(num_layers=16, max_dim=1024)
    res = dynrank_waterfill_allocator(spectra, total_rank_budget=16 * 384)
    assert res["used_budget"] <= 16 * 384
    assert res["dyn_total_sq_err"] < res["unif_total_sq_err"]
    assert res["sq_err_reduction_x"] > 2.0
    # Early heavy-tail layer must receive strictly higher rank than late redundant layer
    assert res["allocated_ranks"][0] > res["allocated_ranks"][-1]


def test_hbm_roofline_and_batch_capacity():
    b200 = mla_v2_hbm_roofline_analysis(gpu=B200_SPEC)
    h100 = mla_v2_hbm_roofline_analysis(model_weights_gb=40.0, gpu=H100_SPEC)
    assert b200["compression_mla_v2_cla_x"] > 113.0
    assert b200["max_batch_mha"] == 0.0
    assert b200["max_batch_mla_v2_cla"] == 2.0 * b200["max_batch_mla_noshare"] or (
        b200["max_batch_mla_v2_cla"] >= 2.0 * b200["max_batch_mla_noshare"]
    )
    assert b200["decode_speedup_v2_vs_mha_x"] > 15.0
    assert h100["decode_speedup_v2_vs_mha_x"] > 15.0
