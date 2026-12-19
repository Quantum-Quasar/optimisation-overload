"""Unit and parity tests for `cross-attention-encoder-kv-reuse`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    CrossAttnConfig,
    dead_end_lossy_2x2_pool_kv_fp64,
    evaluate_config,
    precomp_static_crosskv_fp64,
    reference_recompute_cross_attn_fp64,
    spatial_tile_sram_batchq_reuse_fp64,
    verify_numerical_parity,
)


def test_exact_fp64_parity_and_single_projection() -> None:
    res = verify_numerical_parity(seed=101)
    assert res["a1_max_err"] < 1e-12
    assert res["a2_max_err"] < 1e-12
    assert res["a1_projs"] == 1
    assert res["a2_projs"] == 1
    assert res["a2_passes"] == 1


def test_non_divisible_spatial_tile_size() -> None:
    rng = np.random.default_rng(19)
    N_enc, d_model, d_head = 53, 24, 16  # prime N_enc not divisible by tile_tokens
    h_enc = rng.standard_normal((N_enc, d_model))
    w_k = rng.standard_normal((d_model, d_head)) / 4.0
    w_v = rng.standard_normal((d_model, d_head)) / 4.0
    q_blocks = rng.standard_normal((5, 6, d_head))
    ref, _ = reference_recompute_cross_attn_fp64(h_enc, w_k, w_v, q_blocks)
    out_a2, projs, passes = spatial_tile_sram_batchq_reuse_fp64(h_enc, w_k, w_v, q_blocks, tile_tokens=11)
    assert projs == 1 and passes == 1
    assert np.max(np.abs(out_a2 - ref)) < 1e-12


def test_dead_end_d3_pooling_breaks_fine_spatial_ocr() -> None:
    res = verify_numerical_parity(seed=42)
    assert res["d3_max_err"] > 0.05


def test_dead_end_d1_recompute_falsified() -> None:
    cfg = CrossAttnConfig("VLM-4K", 64, 64, 4096, 8, 32, 128, 128, 4, 8)
    m = evaluate_config(cfg)
    assert m["d1"].proj_count == 512
    assert m["alg2"].proj_count == 1
    assert m["d1"].total_decode_ms / m["alg2"].total_decode_ms >= 5.0


def test_dead_end_d2_unbatched_stream_falsified() -> None:
    cfg = CrossAttnConfig("VLM-16K", 128, 128, 4096, 8, 64, 128, 64, 4, 16)
    m = evaluate_config(cfg)
    assert m["d2"].hbm_bytes_per_q_block > 10 * m["alg2"].hbm_bytes_per_q_block
    assert m["d2"].total_decode_ms / m["alg2"].total_decode_ms >= 4.0


def test_precomp_beats_recompute_multi_turn() -> None:
    cfg = CrossAttnConfig("Whisper", 30, 50, 1280, 20, 20, 64, 128, 2, 8)
    m = evaluate_config(cfg)
    assert m["alg1"].total_decode_ms < m["d1"].total_decode_ms
    assert m["alg2"].total_decode_ms < m["alg1"].total_decode_ms
