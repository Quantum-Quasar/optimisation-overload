"""Unit and numerical parity tests for gradient-accumulation-microbatch-fp8."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    accum_buffer_bytes_per_param,
    accumulate_microbatches,
    round_bf16,
    run_descent_stall_check,
    run_microbatch_sweep,
)


def test_bf16_rtne_swamping_counterexample():
    # BF16 has 7 mantissa bits: ULP(1.0) = 2^-7 = 1/128; adding 2^-9 < ULP/2 rounds back to 1.0
    acc = np.array([1.0])
    g = np.array([2.0 ** -9])
    res = round_bf16(acc + g, stochastic=False)
    assert res[0] == 1.0


def test_bf16_sr_unbiased_expectation():
    rng = np.random.default_rng(7)
    x = np.full(1, 1.0 + 2.0 ** -9)
    samples = [round_bf16(x, rng=rng, stochastic=True)[0] for _ in range(2000)]
    assert abs(float(np.mean(samples)) - (1.0 + 2.0 ** -9)) < 5e-4


def test_tree_sr_and_kahan_fp8_beat_rtne_at_k4096():
    sweep = run_microbatch_sweep(K_list=(64, 4096), dim=128, seed=42)
    assert sweep["StochRound-BF16-TreeAccum"][4096].rel_l2_error < 0.01
    assert sweep["Compensated-FP8-Kahan-SR"][4096].rel_l2_error < 0.05
    assert sweep["Sequential-BF16-RTNE"][4096].rel_l2_error > 0.70
    assert sweep["Sequential-FP8-RTNE"][4096].rel_l2_error > 0.90


def test_memory_savings_vs_fp32():
    assert accum_buffer_bytes_per_param("StochRound-BF16-TreeAccum") == 2.0
    assert accum_buffer_bytes_per_param("Compensated-FP8-Kahan-SR") < 2.1
    assert accum_buffer_bytes_per_param("FP32-Exact-Accum") == 4.0


def test_descent_convergence_vs_stall():
    losses = run_descent_stall_check(K=1024, steps=30, dim=64, seed=123)
    assert losses["StochRound-BF16-TreeAccum"] < 1e-4
    assert losses["Compensated-FP8-Kahan-SR"] < 1e-4
    assert losses["Sequential-BF16-RTNE"] > losses["StochRound-BF16-TreeAccum"] * 10.0 and losses["Sequential-FP8-RTNE"] > 0.20


def test_deterministic_seed_reproducibility():
    rng = np.random.default_rng(11)
    mb = rng.uniform(0.5, 1.5, size=(128, 32)) / 128.0
    a = accumulate_microbatches("StochRound-BF16-TreeAccum", mb, seed=55)
    b = accumulate_microbatches("StochRound-BF16-TreeAccum", mb, seed=55)
    assert np.array_equal(a, b)
