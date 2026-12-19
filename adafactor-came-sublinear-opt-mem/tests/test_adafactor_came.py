"""Unit and parity tests for adafactor-came-sublinear-opt-mem."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    optimizer_state_bytes,
    quantize_fp8_e4m3_blockwise,
    quantize_fp8_e4m3_global,
    run_benchmark,
    run_optimizer,
)


def test_hbm_reduction_exceeds_6x():
    adamw_b = optimizer_state_bytes("FP32-AdamW", 128, 128)
    came_b = optimizer_state_bytes("CAME-ConfFP8", 128, 128)
    adaf_b = optimizer_state_bytes("Adafactor-BlockFP8-EMA", 128, 128)
    assert adamw_b / came_b >= 6.5
    assert adamw_b / adaf_b >= 7.0


def test_hbm_reduction_monotone_with_dimension():
    r128 = optimizer_state_bytes("FP32-AdamW", 128, 128) / optimizer_state_bytes("CAME-ConfFP8", 128, 128)
    r512 = optimizer_state_bytes("FP32-AdamW", 512, 512) / optimizer_state_bytes("CAME-ConfFP8", 512, 512)
    r1024 = optimizer_state_bytes("FP32-AdamW", 1024, 1024) / optimizer_state_bytes("CAME-ConfFP8", 1024, 1024)
    assert r128 < r512 < r1024


def test_blockwise_fp8_preserves_small_channels_under_outliers():
    x = np.full((16, 16), 0.01, dtype=np.float64)
    x[0, 0] = 5000.0  # extreme outlier
    q_blk = quantize_fp8_e4m3_blockwise(x, block_size=128)
    q_glb = quantize_fp8_e4m3_global(x)
    # Second block (entries 128..255) has no outlier; blockwise preserves 0.01 accurately while global underflows to 0
    err_blk = float(np.mean(np.abs(q_blk.reshape(-1)[128:] - 0.01)))
    err_glb = float(np.mean(np.abs(q_glb.reshape(-1)[128:] - 0.01)))
    assert err_blk < 0.002
    assert err_glb > 0.009


def test_stochastic_fp8_unbiased_expectation():
    rng = np.random.default_rng(7)
    val = np.full(128, 0.37, dtype=np.float64)
    samples = [quantize_fp8_e4m3_blockwise(val, block_size=128, rng=rng, stochastic=True)[0] for _ in range(400)]
    assert abs(float(np.mean(samples)) - 0.37) < 0.01


def test_novel_algorithms_beat_dead_ends():
    res = run_benchmark(rows=128, cols=128, steps=240, seed=42)
    assert res["CAME-ConfFP8"].final_loss < res["Naive-Adafactor-NoMomentum"].final_loss
    assert res["CAME-ConfFP8"].final_loss < res["Unscaled-Global-FP8-Moments"].final_loss
    assert res["CAME-ConfFP8"].final_loss < res["Static-INT4-Moments-NoConfidence"].final_loss
    assert res["Adafactor-BlockFP8-EMA"].final_loss < res["Unscaled-Global-FP8-Moments"].final_loss


def test_deterministic_reproducibility():
    r1 = run_optimizer("CAME-ConfFP8", rows=64, cols=64, steps=60, seed=99)
    r2 = run_optimizer("CAME-ConfFP8", rows=64, cols=64, steps=60, seed=99)
    assert r1.final_loss == r2.final_loss
    assert r1.state_bytes == r2.state_bytes
