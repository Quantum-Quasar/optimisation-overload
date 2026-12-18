"""Unit, bit-exactness, alignment, roofline, and dead-end falsification tests."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from roofline_selector import (  # noqa: E402
    B200_SXM,
    H100_SXM5,
    PROFILES,
    compute_exact_batch_crossover,
    evaluate_roofline,
    generate_test_tensors,
    run_transformer_perplexity_benchmark,
    select_optimal_format,
)
from splitplane_dequant import (  # noqa: E402
    FP6_E3M2_TABLE,
    compute_sqnr_db,
    fwht_block,
    naive_contiguous_pack_and_analyze,
    naive_contiguous_unpack,
    quantize_dequantize_group,
    quantize_to_codebook_rtne,
    simulate_smem_lut_bank_conflicts,
    splitplane_pack,
    splitplane_unpack,
    warprecon_fp6_to_bf16_as_fp32,
    warprecon_fp6_to_fp16,
    warprecon_int3_to_fp16,
    warprecon_int5_to_fp16,
)


def test_splitplane_fp6_exhaustive_bit_exact() -> None:
    codes = np.tile(np.arange(64, dtype=np.uint8), 2)
    packed = splitplane_pack(codes, 6)
    assert packed.is_128bit_aligned
    assert packed.hi_bytes == 64 and packed.lo_bytes == 32
    assert np.array_equal(splitplane_unpack(packed), codes)

    fp16_vals = warprecon_fp6_to_fp16(packed, scale=1.0).astype(np.float64)
    bf16_vals = warprecon_fp6_to_bf16_as_fp32(packed, scale=1.0).astype(np.float64)
    expected = FP6_E3M2_TABLE[codes]
    assert np.max(np.abs(fp16_vals - expected)) == 0.0
    assert np.max(np.abs(bf16_vals - expected)) == 0.0


def test_splitplane_int3_and_int5_exhaustive_bit_exact() -> None:
    c3 = np.tile(np.arange(8, dtype=np.uint8), 16)
    p3 = splitplane_pack(c3, 3)
    assert p3.is_128bit_aligned
    assert p3.hi_bytes == 32 and p3.lo_bytes == 16
    assert np.array_equal(splitplane_unpack(p3), c3)
    v3 = warprecon_int3_to_fp16(p3, scale=0.5).astype(np.float64)
    assert np.max(np.abs(v3 - 0.5 * (c3.astype(np.float64) - 4.0))) == 0.0

    c5 = np.tile(np.arange(32, dtype=np.uint8), 4)
    p5 = splitplane_pack(c5, 5)
    assert p5.is_128bit_aligned
    assert p5.hi_bytes == 64 and p5.lo_bytes == 16
    assert np.array_equal(splitplane_unpack(p5), c5)
    v5 = warprecon_int5_to_fp16(p5, scale=0.25).astype(np.float64)
    assert np.max(np.abs(v5 - 0.25 * (c5.astype(np.float64) - 16.0))) == 0.0


def test_naive_contiguous_straddles_and_roundtrip() -> None:
    for bw, expected_r32 in [(3, 0.0625), (5, 0.125), (6, 0.125)]:
        codes = np.arange(1024, dtype=np.uint8) % (1 << bw)
        words, rep = naive_contiguous_pack_and_analyze(codes, bw)
        assert np.array_equal(naive_contiguous_unpack(words, 1024, bw), codes)
        assert abs(rep.straddle_32bit_rate - expected_r32) < 1e-12
        assert rep.straddle_128bit_count > 0
        assert rep.alu_ops_per_weight > 5.0


def test_smem_scalar_lut_bank_conflicts() -> None:
    rng = np.random.default_rng(2026)
    g = rng.standard_normal(16384)
    codes = quantize_to_codebook_rtne(g * (28.0 / np.max(np.abs(g))), FP6_E3M2_TABLE)
    rep = simulate_smem_lut_bank_conflicts(codes)
    assert rep.avg_transactions_per_warp >= 3.5
    assert rep.max_transactions_per_warp >= 5
    assert rep.effective_cycles_per_weight > 12.0


def test_roofline_decode_win_and_batch_crossover() -> None:
    for gpu in (H100_SXM5, B200_SXM):
        b_star = compute_exact_batch_crossover(
            gpu, PROFILES["FP6_SplitPlane_WarpRecon"], PROFILES["FP8_Native_TC"]
        )
        assert 95 <= b_star <= 120
        # Below B* (B=1..64): FP6 SplitPlane beats FP8 Native TC and Naive Contiguous
        for b in (1, 16, 64):
            r_fp6 = evaluate_roofline(gpu, PROFILES["FP6_SplitPlane_WarpRecon"], b)
            r_fp8 = evaluate_roofline(gpu, PROFILES["FP8_Native_TC"], b)
            r_naive = evaluate_roofline(gpu, PROFILES["FP6_Naive_Contiguous"], b)
            r_lut = evaluate_roofline(gpu, PROFILES["FP6_SMEM_Scalar_LUT"], b)
            assert r_fp6.bottleneck == "HBM"
            assert r_fp6.t_total_us < r_fp8.t_total_us
            assert r_fp6.t_total_us < r_naive.t_total_us
            assert r_fp6.t_total_us < r_lut.t_total_us
        # Above B* (B=128, 256): Native FP8 Tensor Cores strictly beat FP6 weight-only dequant
        for b in (128, 256):
            r_fp6 = evaluate_roofline(gpu, PROFILES["FP6_SplitPlane_WarpRecon"], b)
            r_fp8 = evaluate_roofline(gpu, PROFILES["FP8_Native_TC"], b)
            assert r_fp8.t_total_us < r_fp6.t_total_us


def test_hadamard_int3_recovers_outliers_and_fp6_beats_int4() -> None:
    tensors = generate_test_tensors(2026)
    w_out = tensors["outlier_12sigma"]
    q_fp6, _ = quantize_dequantize_group(w_out, "fp6_e3m2", 128, False)
    q_int4, _ = quantize_dequantize_group(w_out, "int4", 128, False)
    q_i3_had, _ = quantize_dequantize_group(w_out, "int3", 128, True)
    q_i3_raw, _ = quantize_dequantize_group(w_out, "int3", 128, False)

    assert compute_sqnr_db(w_out, q_fp6) > 28.0
    assert compute_sqnr_db(w_out, q_fp6) - compute_sqnr_db(w_out, q_int4) > 15.0
    assert compute_sqnr_db(w_out, q_i3_had) - compute_sqnr_db(w_out, q_i3_raw) > 5.0

    # FWHT exact self-inverse check
    assert np.max(np.abs(fwht_block(fwht_block(w_out[:8, :128], 64), 64) - w_out[:8, :128])) < 1e-12


def test_transformer_perplexity_and_selector() -> None:
    res = run_transformer_perplexity_benchmark(2026)
    assert res["FP6_E3M2_SplitPlane"]["ppl_ratio_vs_ref"] < 1.02
    assert res["INT3_Naive_NoHad"]["ppl_ratio_vs_ref"] > 2.0
    assert res["INT3_Had64_SplitPlane"]["kl_div_nats"] < 0.5 * res["INT3_Naive_NoHad"]["kl_div_nats"]

    sqnr_map = {
        "INT3_SplitPlane_WarpRecon": res["INT3_Had64_SplitPlane"]["avg_weight_sqnr_db"],
        "INT4_Marlin_Baseline": res["INT4_G128"]["avg_weight_sqnr_db"],
        "INT5_SplitPlane_WarpRecon": res["INT5_SplitPlane"]["avg_weight_sqnr_db"],
        "FP6_SplitPlane_WarpRecon": res["FP6_E3M2_SplitPlane"]["avg_weight_sqnr_db"],
        "FP8_Native_TC": res["FP8_E4M3"]["avg_weight_sqnr_db"],
        "FP16_Baseline": res["FP16_Ref"]["avg_weight_sqnr_db"],
    }
    k_low, _ = select_optimal_format(H100_SXM5, 8, 25.0, sqnr_map)
    k_high, _ = select_optimal_format(H100_SXM5, 160, 25.0, sqnr_map)
    assert k_low == "FP6_SplitPlane_WarpRecon"
    assert k_high == "FP8_Native_TC"
