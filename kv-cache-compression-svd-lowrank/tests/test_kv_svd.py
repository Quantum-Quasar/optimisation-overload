"""Unit and numerical-parity tests for Lab 2: kv-cache-compression-svd-lowrank."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    KVConfig,
    brand_incremental_svd,
    exact_attention,
    fused_lowrank_attention,
    generate_streaming_kv_and_queries,
    run_benchmark,
)


def test_fused_projection_exact_fp64_parity():
    cfg = KVConfig()
    K, V, Q = generate_streaming_kv_and_queries(cfg, seed=42)
    C_K, U_K, _ = brand_incremental_svd(K, cfg.block_size, cfg.base_rank, cfg.energy_threshold)
    C_V, U_V, _ = brand_incremental_svd(V, cfg.block_size, cfg.base_rank, cfg.energy_threshold)
    out_fused, logits_fused = fused_lowrank_attention(Q, C_K, U_K, C_V, U_V)
    out_decomp, logits_decomp = exact_attention(Q, C_K @ U_K.T, C_V @ U_V.T)
    assert np.max(np.abs(out_fused - out_decomp)) < 1e-12
    assert np.max(np.abs(logits_fused - logits_decomp)) < 1e-12


def test_brand_svd_basis_orthonormality():
    cfg = KVConfig()
    K, _, _ = generate_streaming_kv_and_queries(cfg, seed=42)
    _, U_K, _ = brand_incremental_svd(K, cfg.block_size, cfg.base_rank, cfg.energy_threshold)
    gram = U_K.T @ U_K
    assert np.max(np.abs(gram - np.eye(U_K.shape[1]))) < 1e-11


def test_brand_svd_tracks_subspace_drift_vs_static():
    res = run_benchmark(seed=42)
    assert res["Incremental-BrandSVD-FusedProj"].attn_out_rel_l2_err < 0.14
    assert res["Static-Prefill-Basis-NoUpdate"].attn_out_rel_l2_err > 0.35


def test_incremental_flops_beat_full_recompute():
    res = run_benchmark(seed=42)
    assert res["Full-Recompute-SVD-PerBlock"].compress_mflops > 7.0 * res["Incremental-BrandSVD-FusedProj"].compress_mflops
    assert res["Full-Recompute-SVD-PerBlock"].compress_mflops > 7.0 * res["Residual-Protected-Oja-LowRank"].compress_mflops


def test_naive_decompress_blows_up_hbm():
    res = run_benchmark(seed=42)
    assert res["Naive-Decompress-Before-Attn"].hbm_savings_vs_full < -1.0
    assert res["Incremental-BrandSVD-FusedProj"].hbm_savings_vs_full > 0.80


def test_deterministic_results():
    r1 = run_benchmark(seed=99)
    r2 = run_benchmark(seed=99)
    assert r1["Incremental-BrandSVD-FusedProj"].k_rel_frob_err == r2["Incremental-BrandSVD-FusedProj"].k_rel_frob_err
