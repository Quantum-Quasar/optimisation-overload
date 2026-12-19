"""Unit and numerical-parity tests for `fp8-delayed-scaling-amax-hist`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    FP8_E4M3_MAX,
    FP8_E4M3_MIN_SUBNORM,
    generate_moe_training_trace,
    quantize_fp8_e4m3_array,
    run_all_benchmarks,
    simulate_controller,
)


def test_fp8_e4m3_exact_overflow_and_underflow_detection() -> None:
    arr = np.array([0.0, 0.0005, 1.0, 448.0, 500.0, -600.0], dtype=np.float64)
    deq, n_ovf, n_udf = quantize_fp8_e4m3_array(arr, scale=1.0)
    assert n_ovf == 2
    assert n_udf == 1
    assert deq[0] == 0.0
    assert deq[2] == 1.0
    assert deq[3] == FP8_E4M3_MAX


def test_fp8_e4m3_subnormal_boundary() -> None:
    arr = np.array([FP8_E4M3_MIN_SUBNORM, FP8_E4M3_MIN_SUBNORM * 0.4], dtype=np.float64)
    deq, n_ovf, n_udf = quantize_fp8_e4m3_array(arr, scale=1.0)
    assert n_ovf == 0
    assert n_udf == 1
    assert deq[0] == FP8_E4M3_MIN_SUBNORM
    assert deq[1] == 0.0


def test_router_aware_controller_zero_overflows() -> None:
    tensors, amax, load = generate_moe_training_trace(seed=55, burst_strength=4.0)
    res = simulate_controller("MoE-Router-Aware-Predictive-FP8-Scaler", tensors, amax, load)
    assert res.overflow_steps == 0
    assert res.overflow_elem_rate == 0.0


def test_window1_naive_falsified_by_overflows() -> None:
    tensors, amax, load = generate_moe_training_trace(seed=55, burst_strength=4.0)
    res = simulate_controller("Window1-ZeroMargin-Naive", tensors, amax, load)
    assert res.overflow_steps >= 100


def test_stale_window_and_static_4bit_falsified_by_underflow() -> None:
    tensors, amax, load = generate_moe_training_trace(seed=77, burst_strength=3.5)
    a2 = simulate_controller("MoE-Router-Aware-Predictive-FP8-Scaler", tensors, amax, load)
    d2 = simulate_controller("LongWindow-256-StaleMax", tensors, amax, load)
    d3 = simulate_controller("Static-LargeMargin-4bit", tensors, amax, load)
    assert d2.underflow_elem_rate > a2.underflow_elem_rate * 1.4
    assert d3.underflow_elem_rate > a2.underflow_elem_rate * 2.5


def test_benchmarks_deterministic() -> None:
    r1 = run_all_benchmarks()
    r2 = run_all_benchmarks()
    assert len(r1) == 3
    for a, b in zip(r1, r2):
        assert a["alg2"].overflow_steps == b["alg2"].overflow_steps == 0
        assert a["alg2"].mean_rel_mse == b["alg2"].mean_rel_mse
