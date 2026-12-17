"""Unit tests for video-sparse-attn-lab (Pathways A, B, C, and D)."""

from __future__ import annotations

import numpy as np

from src.hybrid_sta import evaluate_hybrid_sta
from src.sage_sparge import (
    evaluate_sage_attention2,
    evaluate_sparge_attn,
    quantize_fp8_e4m3,
    quantize_int4_per_block,
)
from src.sparse_patterns import (
    analyze_asymptotic_scaling,
    evaluate_sta,
    evaluate_token_3d_window,
    flash_attention_3_dense,
)
from src.video_sim import (
    generate_video_attention_batch,
    make_3d_tile_permutation,
)


def test_3d_tile_permutation_roundtrip():
    perm, inv_perm, grid = make_3d_tile_permutation(8, 8, 8, (2, 4, 4))
    assert grid == (4, 2, 2)
    x = np.arange(8 * 8 * 8)
    assert np.array_equal(x[perm][inv_perm], x)


def test_flash_attention_3_exactness():
    batch = generate_video_attention_batch("smooth_local", T=4, H=8, W=8, D=32, seed=7)
    O_fa3, P_fa3 = flash_attention_3_dense(batch.Q, batch.K, batch.V, tile_size=32, return_probs=True)
    scores = (batch.Q @ batch.K.T) / np.sqrt(batch.D)
    scores -= np.max(scores, axis=1, keepdims=True)
    P_ref = np.exp(scores)
    P_ref /= np.sum(P_ref, axis=1, keepdims=True)
    O_ref = P_ref @ batch.V

    assert np.allclose(O_fa3, O_ref, atol=1e-5, rtol=1e-4)
    assert np.allclose(P_fa3, P_ref, atol=1e-6)


def test_sta_has_zero_wasted_compute_while_token_window_wastes():
    batch = generate_video_attention_batch("smooth_local", T=8, H=8, W=8, D=32, seed=11)
    O_exact, P_exact = flash_attention_3_dense(batch.Q, batch.K, batch.V, tile_size=64, return_probs=True)

    _, m_tok = evaluate_token_3d_window(
        batch, O_exact, P_exact, window_radius=(1, 2, 2), tile_size=64, tile_shape_for_reorder=None
    )
    _, m_sta = evaluate_sta(
        batch, O_exact, P_exact, tile_shape=(2, 4, 8), tile_window_radius=(1, 1, 0)
    )
    assert m_sta.wasted_masked_compute_pct == 0.0
    assert m_tok.wasted_masked_compute_pct > 25.0
    assert m_tok.tile_density_qk > m_tok.token_density


def test_radial_attention_scaling_temporal_vs_spatial():
    rows = analyze_asymptotic_scaling(tile_size=128)
    t_rows = [r for r in rows if r["sweep"] == "temporal_sweep"]
    s_rows = [r for r in rows if r["sweep"] == "spatial_sweep"]
    # As T increases at fixed S, Radial tile density decreases monotonically
    t_dens = [r["radial_tile_density"] for r in t_rows]
    assert all(t_dens[i] > t_dens[i + 1] for i in range(len(t_dens) - 1))
    # At large spatial resolution (S=1024 -> 2048), Radial density converges to O(1) (~0.23,
    # meaning quadratic O(S^2) FLOPs), while STA density halves (~O(S) linear)!
    s_large = [r for r in s_rows if r["S"] >= 1024]
    assert abs(s_large[0]["radial_tile_density"] - s_large[1]["radial_tile_density"]) < 0.03
    assert s_large[1]["sta_tile_density"] < s_large[0]["sta_tile_density"] * 0.6


def test_sage_attention2_smoothing_cures_dit_outliers():
    batch = generate_video_attention_batch(
        "smooth_local", T=4, H=8, W=8, D=64, seed=21, add_dit_outliers=True
    )
    O_exact, P_exact = flash_attention_3_dense(batch.Q, batch.K, batch.V, tile_size=64, return_probs=True)
    _, m_no = evaluate_sage_attention2(batch, O_exact, P_exact, tile_size=64, smooth_k=False, smooth_v=False)
    _, m_yes = evaluate_sage_attention2(batch, O_exact, P_exact, tile_size=64, smooth_k=True, smooth_v=True)
    assert m_yes.rel_l2_error < m_no.rel_l2_error * 0.6


def test_int4_and_fp8_quantization_bounds():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 3.0, size=(128, 64)).astype(np.float32)
    q, s = quantize_int4_per_block(x, tile_size=64)
    assert np.all(q >= -7.0) and np.all(q <= 7.0)
    assert s.shape == (2,)
    xf = quantize_fp8_e4m3(x)
    rel_err = np.linalg.norm(xf - x) / np.linalg.norm(x)
    assert rel_err < 0.05


def test_sparge_attn_stage1_monotonicity_and_stage2_pv_skipping():
    batch = generate_video_attention_batch("long_range_reentry", T=8, H=8, W=8, D=64, seed=31)
    O_exact, P_exact = flash_attention_3_dense(batch.Q, batch.K, batch.V, tile_size=64, return_probs=True)

    _, m85 = evaluate_sparge_attn(batch, O_exact, P_exact, (2, 4, 8), top_cdf=0.85, pv_skip_thresh=0.03)
    _, m95 = evaluate_sparge_attn(batch, O_exact, P_exact, (2, 4, 8), top_cdf=0.95, pv_skip_thresh=0.03)
    assert m95.tile_density_qk >= m85.tile_density_qk
    assert m95.attn_mass_recall >= m85.attn_mass_recall - 1e-6
    assert m85.tile_density_pv <= m85.tile_density_qk


def test_hybrid_sta_dual_rep_cures_both_hard_cuts_and_reentry():
    for regime, seed in [("hard_scene_cuts", 101), ("long_range_reentry", 102)]:
        batch = generate_video_attention_batch(regime, T=16, H=16, W=16, D=64, seed=seed)
        O_exact, P_exact = flash_attention_3_dense(batch.Q, batch.K, batch.V, tile_size=64, return_probs=True)

        _, m_sta = evaluate_sta(batch, O_exact, P_exact, (2, 4, 8), (1, 1, 1))
        _, m_hyb = evaluate_hybrid_sta(
            batch, O_exact, P_exact, (2, 4, 8), (1, 1, 1),
            anchor_budget_frac=0.05, strategy="dual_rep", use_sage2=False,
        )
        assert m_hyb.stress_rel_l2_error < m_sta.stress_rel_l2_error * 0.15
        assert m_hyb.effective_flop_reduction > 3.5
        assert m_hyb.wasted_masked_compute_pct == 0.0
