"""Unit and parity tests for asymmetric-int2-palette-dequant."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    SERVING_MODELS,
    fit_kmeans_1d_4,
    pack_int2_u32,
    run_palette_compression_benchmark,
    unpack_int2_u32,
    warp_shuffle_reglut_dequant,
)


def test_int2_pack_unpack_roundtrip():
    indices = [i % 4 for i in range(128)]
    packed = pack_int2_u32(indices)
    assert len(packed) == 8
    assert unpack_int2_u32(packed) == indices


def test_kmeans_exact_on_four_level_distribution():
    levels = [-2.0, -0.2, 0.7, 3.1]
    weights = [levels[i % 4] for i in range(64)]
    palette, idx = fit_kmeans_1d_4(weights, iters=10)
    recon = warp_shuffle_reglut_dequant(pack_int2_u32(idx), palette)
    mse = sum((a - b) ** 2 for a, b in zip(weights, recon)) / len(weights)
    assert mse < 1e-12


def test_kmeans_beats_uniform_baselines():
    res = run_palette_compression_benchmark(groups=24, group_size=256, seed=2026)
    assert res["mse_uniform_sym_d1"] > 2.5 * res["mse_kmeans2"]
    assert res["mse_uniform_asym"] > 1.8 * res["mse_kmeans2"]


def test_smem_bank_conflict_replay_wall():
    res = run_palette_compression_benchmark(groups=16, group_size=256, seed=2026)
    assert res["smem_bank_conflict_replay"] >= 6.0


def test_single_node_1t_serving_roofline():
    ws = SERVING_MODELS["Asym-INT2-WarpShuffle-G256"]
    fp16 = SERVING_MODELS["FP16-Baseline"]
    smem = SERVING_MODELS["SMEM-LUT-INT2-BankConflict"]
    assert ws.fits_single_8x80gb_node and not fp16.fits_single_8x80gb_node
    assert ws.decode_tok_s_1t_batch1 > 6.5 * fp16.decode_tok_s_1t_batch1
    assert ws.decode_tok_s_1t_batch1 > 2.2 * smem.decode_tok_s_1t_batch1
