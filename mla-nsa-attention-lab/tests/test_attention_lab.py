"""Deterministic pytest verification suite for mla-nsa-attention-lab."""

from __future__ import annotations

import numpy as np
import pytest

from run_benchmarks import run_mla_parity_check
from src.baselines import GQAAttention, GQAConfig, swa_decode_step
from src.mla import demonstrate_coupled_rope_absorption_failure
from src.niah_benchmark import (
    run_gqa_swa_nsa_niah,
    run_hybrid_mla_nsa_niah,
    run_multi_needle_subgroup_ablation,
)
from src.nsa import NSAConfig, measure_ungrouped_hbm_penalty, nsa_decode_step
from src.roofline import B200_SXM, H100_SXM5, ModelRooflineSpec, model_decode_roofline


def test_mla_exact_matrix_absorption_parity():
    """Absorbed MLA must match Naive Materialized MLA within <1e-12 (fp64) and <1e-5 (fp32)."""
    parity = run_mla_parity_check()
    assert parity["fp64_logit_max_abs_err"] < 1e-12
    assert parity["fp64_weight_max_abs_err"] < 1e-12
    assert parity["fp64_output_max_abs_err"] < 1e-12
    assert parity["fp64_factored_vo_max_abs_err"] < 1e-12
    assert parity["fp32_logit_max_abs_err"] < 1e-5
    assert parity["fp32_output_max_abs_err"] < 1e-5
    assert parity["hybrid_full_coverage_max_abs_err"] < 1e-12


def test_coupled_rope_breaks_mla_absorption():
    """Un-decoupled RoPE fails to commute with W_UK^T, causing catastrophic logit error."""
    res = demonstrate_coupled_rope_absorption_failure()
    assert res["attempt_a_max_abs_logit_err"] > 2.0
    assert res["attempt_b_max_abs_logit_err"] > 2.0
    assert res["attempt_b_logit_cosine"] < 0.55
    assert res["commutator_rel_frobenius_err"] > 0.9


def test_gqa_and_swa_window_invariants():
    """GQA with window_size=L matches full GQA; SWA zeroes attention outside last W tokens."""
    cfg = GQAConfig(d_model=64, n_heads=8, n_kv_heads=2, head_dim=8)
    gqa = GQAAttention(cfg, seed=11)
    rng = np.random.default_rng(12)
    L = 128
    h = rng.standard_normal((L, cfg.d_model))
    h_q = rng.standard_normal((cfg.d_model,))
    k, v = gqa.project_kv(h, np.arange(L, dtype=np.int64))
    q = gqa.project_q(h_q, L)

    out_full, w_full = gqa.decode_step(q, k, v, window_size=None)
    out_win_all, w_win_all = gqa.decode_step(q, k, v, window_size=L)
    assert np.max(np.abs(out_full - out_win_all)) < 1e-12
    assert np.max(np.abs(w_full - w_win_all)) < 1e-12

    _, w_swa = swa_decode_step(q, k, v, window_size=32)
    assert np.all(w_swa[:, : L - 32] == 0.0)
    assert np.allclose(w_swa.sum(axis=-1), 1.0, atol=1e-12)


def test_nsa_group_shared_vs_ungrouped_hbm_penalty():
    """Ungrouped per-head selection on GQA-8 amplifies HBM block loads by >4.5x at rho=0.3."""
    rows = measure_ungrouped_hbm_penalty(n_slc_blocks=512, group_size=8, top_n=16)
    by_rho = {r["head_correlation_rho"]: r for r in rows}
    assert by_rho[0.0]["hbm_load_amplification"] > 6.5
    assert by_rho[0.3]["hbm_load_amplification"] > 4.5
    assert by_rho[0.95]["hbm_load_amplification"] < 2.5

    rng = np.random.default_rng(55)
    L = 1024
    cfg = NSAConfig(n_heads=16, n_kv_heads=2, head_dim=16, l_cmp=32, stride_d=16, l_slc=64, top_n=4, window_w=128)
    q = rng.standard_normal((cfg.n_heads, cfg.head_dim))
    k = rng.standard_normal((L, cfg.n_kv_heads, cfg.head_dim))
    v = rng.standard_normal((L, cfg.n_kv_heads, cfg.head_dim))
    res_shared = nsa_decode_step(q, k, v, cfg, group_shared=True)
    res_ungrouped = nsa_decode_step(q, k, v, cfg, group_shared=False)
    assert res_shared["unique_blocks_per_kv_group"] == 4.0
    assert res_ungrouped["unique_blocks_per_kv_group"] > res_shared["unique_blocks_per_kv_group"]


@pytest.mark.parametrize("gpu", [H100_SXM5, B200_SXM])
def test_roofline_compression_ai_and_naive_mla_inversion(gpu):
    """Verify KV bytes/tok, AI shift, naive MLA inversion, and Hybrid MLA+NSA speedup."""
    spec = ModelRooflineSpec()
    mha = model_decode_roofline("MHA", gpu, 131072, 8, spec)
    gqa = model_decode_roofline("GQA-8", gpu, 131072, 8, spec)
    mla_abs = model_decode_roofline("MLA-Absorbed", gpu, 131072, 8, spec)
    mla_naive = model_decode_roofline("MLA-Naive-Materialized", gpu, 131072, 8, spec)
    nsa = model_decode_roofline("NSA-GQA8", gpu, 131072, 8, spec)
    hyb = model_decode_roofline("Hybrid-MLA-NSA-1G", gpu, 131072, 8, spec)

    assert mha.kv_bytes_per_tok_layer == 32768.0
    assert gqa.kv_bytes_per_tok_layer == 4096.0
    assert mla_abs.kv_bytes_per_tok_layer == 1152.0
    assert hyb.kv_bytes_per_tok_layer == 1224.0
    assert pytest.approx(mha.kv_bytes_per_tok_layer / mla_abs.kv_bytes_per_tok_layer, rel=1e-4) == 28.4444
    assert pytest.approx(gqa.kv_bytes_per_tok_layer / mla_abs.kv_bytes_per_tok_layer, rel=1e-4) == 3.5556

    assert pytest.approx(gqa.attn_arithmetic_intensity, rel=1e-4) == 8.0
    assert pytest.approx(mla_abs.attn_arithmetic_intensity, rel=1e-4) == 120.8889
    assert mla_abs.bottleneck == "memory-bound"

    assert mla_naive.bottleneck == "compute-bound"
    assert mla_naive.attn_latency_us > 10.0 * gqa.attn_latency_us

    assert (gqa.attn_latency_us / hyb.attn_latency_us) > 45.0
    assert (gqa.attn_latency_us / nsa.attn_latency_us) > 13.0


def test_niah_and_multi_needle_subgroup_ablation():
    """SWA fails out-of-window NIAH (0.0 recall); NSA & Hybrid MLA+NSA hit 1.0 recall."""
    niah_gqa = run_gqa_swa_nsa_niah(seq_len=4096)
    assert niah_gqa["Dense-GQA"].needle_recall == 1.0
    assert niah_gqa["Dense-GQA"].needle_attn_mass > 0.70
    assert niah_gqa["SWA-512"].needle_recall == 0.0
    assert niah_gqa["SWA-512"].needle_attn_mass == 0.0
    assert niah_gqa["NSA-SalientPool"].needle_recall == 1.0
    assert niah_gqa["NSA-SalientPool"].output_cosine_vs_dense > 0.99

    niah_hyb = run_hybrid_mla_nsa_niah(seq_len=4096)
    assert niah_hyb["MLA-Absorbed-Dense"].needle_attn_mass > 0.70
    assert niah_hyb["Hybrid-MLA-NSA-1G"].needle_recall == 1.0
    assert niah_hyb["Hybrid-MLA-NSA-1G"].output_cosine_vs_dense > 0.95

    multi = run_multi_needle_subgroup_ablation(seq_len=4096)
    assert multi["recall_1group"] <= 0.50
    assert multi["recall_4group"] == 1.0
