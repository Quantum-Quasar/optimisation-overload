"""Unit and bit-exactness parity tests for checkpoint-delta-compress-async."""

from __future__ import annotations

import array
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    benchmark_async_pipeline,
    benchmark_compression,
    decode_xor_exp_plane_bf16,
    decode_xor_exp_plane_fp32,
    encode_xor_exp_plane_bf16,
    encode_xor_exp_plane_fp32,
    generate_training_checkpoint_pair,
)


def test_bf16_codec_bit_exact_roundtrip_with_special_values() -> None:
    # Include 0x0000 (+0), 0x8000 (-0), 0x7F80 (+Inf), 0x7FC0 (NaN), subnormals
    prev = array.array("H", [0x0000, 0x3F80, 0x7F80, 0x7FC0, 0x0001, 0xBF80])
    curr = array.array("H", [0x8000, 0x3F81, 0xFF80, 0x7FC1, 0x0002, 0xBF80])
    enc, _ = encode_xor_exp_plane_bf16(prev, curr)
    dec = decode_xor_exp_plane_bf16(prev, enc)
    assert list(dec) == list(curr)


def test_fp32_codec_bit_exact_roundtrip_with_special_values() -> None:
    prev = array.array("I", [0x00000000, 0x3F800000, 0x7F800000, 0x7FC00000, 0xDEADBEEF])
    curr = array.array("I", [0x80000000, 0x3F800001, 0xFF800000, 0x7FC00001, 0xDEADBEEF])
    enc, _ = encode_xor_exp_plane_fp32(prev, curr)
    dec = decode_xor_exp_plane_fp32(prev, enc)
    assert list(dec) == list(curr)


def test_bf16_delta_achieves_4x_to_8x_compression() -> None:
    comp = benchmark_compression(num_params=65536, seed=42)
    assert comp["algo1_bf16"].bit_mismatches == 0
    assert comp["algo1_bf16"].compression_ratio >= 4.0


def test_raw_zlib_baseline_fails_4x_target() -> None:
    comp = benchmark_compression(num_params=65536, seed=42)
    assert comp["f1_raw_bf16"].compression_ratio < 1.5
    assert comp["f1_raw_fp32"].compression_ratio < 1.35


def test_exponent_plane_sparsity_above_95_percent() -> None:
    prev_bf16, curr_bf16, _, _ = generate_training_checkpoint_pair(num_params=32768, seed=7)
    _, zero_pct = encode_xor_exp_plane_bf16(prev_bf16, curr_bf16)
    assert zero_pct >= 95.0


def test_async_pipeline_beats_sync_and_bounds_recovery() -> None:
    comp = benchmark_compression(num_params=65536, seed=42)
    pipe = benchmark_async_pipeline(bf16_delta_ratio=comp["algo1_bf16"].compression_ratio)
    assert pipe["algo2_async_delta"].training_goodput_pct >= 99.0
    assert pipe["f2_sync_uncompressed"].training_goodput_pct < 85.0
    assert pipe["f3_unbounded_chain"].worst_case_recovery_sec > 2.5 * pipe["algo2_async_delta"].worst_case_recovery_sec
