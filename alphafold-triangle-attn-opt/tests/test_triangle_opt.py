"""
Unit, numerical-parity, roofline, DAP-2D, and dead-end falsification tests for
`alphafold-triangle-attn-opt/`.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from kernels import (  # noqa: E402
    chunked_outer_product_mean,
    flashtri_dp_chunk_attention,
    fused_trimul_inplace,
    make_opm_weights,
    make_triangle_attn_weights,
    make_trimul_weights,
    naive_outer_product_mean,
    naive_triangle_attention,
    naive_triangle_multiplicative_update,
)
from roofline_dap import (  # noqa: E402
    B200_SXM,
    H100_SXM5,
    PairformerConfig,
    dap1d_block_step,
    dap2d_block_step,
    select_optimal_dap2d_grid,
    select_optimal_flashtri_tiles,
    simulate_triangle_attn_roofline,
    simulate_trimul_roofline,
    strided_column_bandwidth_efficiency,
    triangle_attn_peak_memory_bytes,
    trimul_and_opm_peak_memory_bytes,
)


@pytest.mark.parametrize("mode", ["starting", "ending"])
@pytest.mark.parametrize("tiles", [(1, 8, 8), (4, 7, 5), (6, 10, 9)])
def test_flashtri_exact_fp64_parity(mode: str, tiles: tuple[int, int, int]) -> None:
    rng = np.random.default_rng(123)
    N, c_z, H, d = 20, 24, 4, 6
    z = rng.standard_normal((N, N, c_z))
    w = make_triangle_attn_weights(c_z, H, d, seed=42)
    b_i, b_r, b_c = tiles

    o_ref, s_ref = naive_triangle_attention(z, w, mode=mode)
    o_opt, s_opt = flashtri_dp_chunk_attention(z, w, mode=mode, b_i=b_i, b_r=b_r, b_c=b_c)

    assert np.max(np.abs(o_ref - o_opt)) < 1e-13
    assert s_opt["peak_logit_prob_elems"] < s_ref["peak_logit_prob_elems"]
    if b_i >= 2:
        assert s_opt["bias_reads_elems"] < s_ref["bias_reads_elems"]


@pytest.mark.parametrize("mode", ["starting", "ending"])
def test_flashtri_adversarial_12sigma_outliers(mode: str) -> None:
    rng = np.random.default_rng(999)
    N, c_z, H, d = 16, 16, 4, 4
    z = rng.standard_normal((N, N, c_z))
    z[0, 5, :] = 12.0
    z[7, 12, :] = -12.0
    z[15, 0, :8] = 12.0
    w = make_triangle_attn_weights(c_z, H, d, seed=77)

    o_ref, _ = naive_triangle_attention(z, w, mode=mode)
    o_opt, _ = flashtri_dp_chunk_attention(z, w, mode=mode, b_i=4, b_r=5, b_c=3)
    assert np.all(np.isfinite(o_opt))
    assert np.max(np.abs(o_ref - o_opt)) < 1e-13


@pytest.mark.parametrize("mode", ["outgoing", "incoming"])
@pytest.mark.parametrize("c_block", [4, 7, 16])
def test_fused_trimul_exact_fp64_parity(mode: str, c_block: int) -> None:
    rng = np.random.default_rng(321)
    N, c_z, c = 18, 24, 16
    z = rng.standard_normal((N, N, c_z))
    w = make_trimul_weights(c_z, c, seed=101)

    o_ref, s_ref = naive_triangle_multiplicative_update(z, w, mode=mode)
    o_opt, s_opt = fused_trimul_inplace(z, w, mode=mode, c_block=c_block)

    assert np.max(np.abs(o_ref - o_opt)) < 1e-13
    assert s_ref["hbm_access_elems"] / s_opt["hbm_access_elems"] == pytest.approx(3.5)
    assert s_opt["peak_intermediate_elems"] < s_ref["peak_intermediate_elems"]


@pytest.mark.parametrize("b_i", [1, 4, 7])
def test_chunked_outer_product_mean_exact_fp64_parity(b_i: int) -> None:
    rng = np.random.default_rng(555)
    S, N, c_m, c_p, c_z = 12, 18, 24, 8, 16
    msa = rng.standard_normal((S, N, c_m))
    w = make_opm_weights(c_m, c_p, c_z, seed=202)

    o_ref, s_ref = naive_outer_product_mean(msa, w)
    o_opt, s_opt = chunked_outer_product_mean(msa, w, b_i=b_i)

    assert np.max(np.abs(o_ref - o_opt)) < 1e-13
    assert s_opt["peak_intermediate_elems"] < s_ref["peak_intermediate_elems"]


def test_dead_end_1_naive_cubic_oom_vs_flashtri_n5120() -> None:
    # Naive OOMs 80 GB H100 at N=1024 in training
    m_1024 = triangle_attn_peak_memory_bytes(PairformerConfig(n_res=1024), "naive", training=True)
    assert m_1024["total_bytes"] > H100_SXM5.hbm_bytes

    # FlashTri fits N=5120 comfortably in both H100-80GB and B200-192GB
    m_5120_flash = triangle_attn_peak_memory_bytes(PairformerConfig(n_res=5120), "flashtri_dp_chunk", training=True)
    assert m_5120_flash["cubic_bytes"] == 0.0
    assert m_5120_flash["total_bytes"] < H100_SXM5.hbm_bytes
    assert m_5120_flash["total_bytes"] < B200_SXM.hbm_bytes


def test_dead_end_2_strided_column_bandwidth_collapse() -> None:
    cfg = PairformerConfig(n_res=5120)
    eff = strided_column_bandwidth_efficiency(cfg.n_res, cfg.c_z, cfg.elem_bytes)
    assert eff < 0.25  # >4x HBM BW loss

    r_notr = simulate_triangle_attn_roofline(cfg, H100_SXM5, mode="ending", method="flashtri_no_transpose")
    r_flash = simulate_triangle_attn_roofline(cfg, H100_SXM5, mode="ending", method="flashtri_dp_chunk")
    assert r_flash["eff_hbm_bw_tbps"] / r_notr["eff_hbm_bw_tbps"] > 4.0
    assert r_flash["achieved_tflops"] / r_notr["achieved_tflops"] > 4.0


def test_dead_end_3_unchunked_trimul_opm_blowup() -> None:
    cfg = PairformerConfig(n_res=5120)
    naive = trimul_and_opm_peak_memory_bytes(cfg, fused_chunked=False)
    opt = trimul_and_opm_peak_memory_bytes(cfg, fused_chunked=True, b_i_opm=80)
    assert naive["combined_gb"] > 120.0
    assert opt["opm_gb"] < 1.0
    assert naive["combined_gb"] / opt["combined_gb"] > 5.5


@pytest.mark.parametrize("P,expected_grid", [(4, (2, 2)), (9, (3, 3)), (16, (4, 4)), (64, (8, 8))])
def test_dead_end_4_dap2d_strictly_dominates_dap1d(P: int, expected_grid: tuple[int, int]) -> None:
    cfg = PairformerConfig(n_res=4096)
    d1 = dap1d_block_step(cfg, P, H100_SXM5)
    d2 = select_optimal_dap2d_grid(cfg, P, H100_SXM5)
    assert (d2["p_r"], d2["p_c"]) == expected_grid
    assert d2["comm_bytes"] < d1["comm_bytes"]
    assert d2["t_total_ms"] < d1["t_total_ms"]
    # Exact algebraic TriMul SUMMA comm ratio = (sqrt(P) + 1) / 2
    s = int(round(P ** 0.5))
    d1_trimul = 2.0 * ((P - 1) / float(P)) * (cfg.n_res ** 2 * cfg.c_z * cfg.elem_bytes)
    assert d1_trimul / d2["trimul_comm_bytes"] == pytest.approx((s + 1) / 2.0)


def test_dp_tile_selector_respects_smem_cap() -> None:
    for gpu in (H100_SXM5, B200_SXM):
        for N in (1024, 2048, 4096, 5120):
            opt = select_optimal_flashtri_tiles(PairformerConfig(n_res=N), gpu)
            assert opt["smem_bytes"] <= int(0.85 * gpu.smem_per_sm_bytes)
            assert opt["b_i"] >= 16


def test_trimul_roofline_exact_3_5x_traffic_cut() -> None:
    cfg = PairformerConfig(n_res=5120)
    naive = simulate_trimul_roofline(cfg, H100_SXM5, method="naive")
    fused = simulate_trimul_roofline(cfg, H100_SXM5, method="fused_inplace")
    assert naive["hbm_bytes"] / fused["hbm_bytes"] == pytest.approx(3.5)
    assert fused["arithmetic_intensity"] / naive["arithmetic_intensity"] == pytest.approx(3.5)
