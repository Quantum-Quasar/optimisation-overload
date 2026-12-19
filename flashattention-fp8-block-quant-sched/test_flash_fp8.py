"""Pytest unit & numerical parity tests for `flashattention-fp8-block-quant-sched/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    B200_SXM,
    E4M3_GRID,
    E5M2_GRID,
    FP8_E4M3_DYN_RANGE,
    FP8_E5M2_DYN_RANGE,
    H100_SXM5,
    exact_attention_fp64,
    make_attention_inputs,
    quantize_bf16,
    quantize_fp8_scaled,
    rademacher_hadamard,
    run_tiled_attention,
    simulate_roofline_schedule,
)


def test_fp8_e4m3_and_e5m2_roundtrip_and_dynamic_range() -> None:
    q4, uf4, of4 = quantize_fp8_scaled(E4M3_GRID, fmt="e4m3", scale=1.0)
    q5, uf5, of5 = quantize_fp8_scaled(E5M2_GRID, fmt="e5m2", scale=1.0)
    np.testing.assert_array_equal(q4, E4M3_GRID)
    np.testing.assert_array_equal(q5, E5M2_GRID)
    assert uf4 == 0.0 and of4 == 0.0 and uf5 == 0.0 and of5 == 0.0
    assert FP8_E5M2_DYN_RANGE / FP8_E4M3_DYN_RANGE == 16384.0


def test_incoherent_fwht_orthogonality_and_attention_score_invariance() -> None:
    h = rademacher_hadamard(128, seed=2026)
    assert np.max(np.abs(h.T @ h - np.eye(128))) < 1e-12
    q, k, _ = make_attention_inputs(seq_len=128, head_dim=128, outlier_sigma=12.0, seed=7)
    s_orig = q @ k.T
    s_rot = (q @ h) @ (k @ h).T
    assert np.max(np.abs(s_orig - s_rot)) < 1e-11


def test_power_of_two_block_scaling_zero_overflow() -> None:
    rng = np.random.default_rng(42)
    x = rng.standard_normal((64, 128)) * 5000.0
    _, _, of_e4 = quantize_fp8_scaled(x, fmt="e4m3", power_of_two_scale=True)
    _, _, of_e5 = quantize_fp8_scaled(x, fmt="e5m2", power_of_two_scale=True)
    assert of_e4 == 0.0
    assert of_e5 == 0.0


def test_block_fp8_beats_naive_and_tensor_fp8_on_12sigma_outliers() -> None:
    q, k, v = make_attention_inputs(seq_len=256, head_dim=128, outlier_sigma=12.0, seed=2026)
    res_naive = run_tiled_attention(q, k, v, mode="naive_e4m3")
    res_tensor = run_tiled_attention(q, k, v, mode="tensor_fp8")
    res_block = run_tiled_attention(q, k, v, mode="block_fp8_sched")

    assert res_block["qkv_overflow_pct"] == 0.0
    assert res_block["qkv_underflow_pct"] < 0.01
    assert res_block["rel_l2_err"] < res_tensor["rel_l2_err"] * 0.5
    assert res_block["rel_l2_err"] < res_naive["rel_l2_err"] * 0.35
    assert res_block["sqnr_db"] > res_tensor["sqnr_db"] + 6.0


def test_uniform_e5m2_graveyard_degrades_sqnr_vs_block_fp8_sched() -> None:
    q, k, v = make_attention_inputs(seq_len=256, head_dim=128, outlier_sigma=12.0, seed=2026)
    res_e5 = run_tiled_attention(q, k, v, mode="block_e5m2_uniform")
    res_block = run_tiled_attention(q, k, v, mode="block_fp8_sched")
    assert res_e5["sqnr_db"] < res_block["sqnr_db"] - 10.0


def test_h100_roofline_pingpong_speedup_and_bandwidth_savings() -> None:
    for seq_len in (4096, 16384, 65536):
        r = simulate_roofline_schedule(H100_SXM5, seq_len=seq_len)
        bp = r["block_fp8_sched"]
        assert bp["speedup_vs_bf16"] > 1.85
        assert bp["speedup_vs_lockstep"] > 1.80
        assert bp["hbm_reduction_x"] == pytest.approx(65536.0 / 32776.0, rel=1e-4)
        assert bp["bottleneck"] == "FP8-MMA"


def test_b200_sfu_crossover_wall_and_lockstep_inversion() -> None:
    r = simulate_roofline_schedule(B200_SXM, seq_len=32768)
    bp = r["block_fp8_sched"]
    assert bp["bottleneck"] == "SFU+Quant"
    # Lockstep FP8 is slower than BF16 Ping-Pong on B200!
    assert r["fp8_lockstep"]["tflops"] < r["bf16_pingpong"]["tflops"]
    # Ping-Pong BlockFP8 recovers >1.5x over Lockstep and still beats BF16
    assert bp["speedup_vs_lockstep"] > 1.50
    assert bp["tflops"] > r["bf16_pingpong"]["tflops"]


def test_bf16_tiled_matches_fp64_reference_tightly() -> None:
    q, k, v = make_attention_inputs(seq_len=128, head_dim=128, outlier_sigma=1.0, seed=11)
    res_bf16 = run_tiled_attention(q, k, v, mode="bf16", br=64, bc=64, causal=True)
    assert res_bf16["rel_l2_err"] < 0.005
    assert res_bf16["sqnr_db"] > 45.0
