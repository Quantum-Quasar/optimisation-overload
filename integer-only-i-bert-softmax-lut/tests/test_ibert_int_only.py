"""Unit and parity tests for integer-only-i-bert-softmax-lut."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    EDGE_NPU_MODELS,
    exp_fixed_taylor3_unclamped_q16,
    gelu_fp64,
    gelu_int_only_q16,
    isqrt_newton_int,
    rmsnorm_fp64,
    rmsnorm_int_only_q16,
    run_nonlin_accuracy_suite,
    softmax_int_only_lut256,
)


def test_softmax_shift_invariance():
    scale_q16 = int(round(0.1 * 65536))
    q1 = [10, 5, 0, -20]
    q2 = [q + 100 for q in q1]
    assert softmax_int_only_lut256(q1, scale_q16) == softmax_int_only_lut256(q2, scale_q16)


def test_softmax_lut256_probability_conservation():
    scale_q16 = int(round(0.05 * 65536))
    probs = softmax_int_only_lut256([0, -2, -5, -15, -40], scale_q16)
    assert all(p >= 0 for p in probs)
    assert abs(sum(probs) - 65536) <= len(probs)


def test_isqrt_newton_exact_bounds():
    for n in [0, 1, 3, 4, 99, 100, 101, 999999, 2**40 + 123]:
        r = isqrt_newton_int(n)
        assert r * r <= n < (r + 1) * (r + 1)


def test_taylor3_negative_counterexample():
    val = exp_fixed_taylor3_unclamped_q16(-3 * 65536)
    assert val < 0


def test_gelu_and_rmsnorm_parity():
    for x in [-3.0, -1.0, 0.0, 0.5, 1.5, 3.0]:
        got = gelu_int_only_q16(int(round(x * 65536))) / 65536.0
        assert abs(got - gelu_fp64(x)) < 0.02
    xs = [1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 2.0, -0.75]
    got_rms = [v / 65536.0 for v in rmsnorm_int_only_q16([int(round(x * 65536)) for x in xs])]
    gt_rms = rmsnorm_fp64(xs)
    assert max(abs(a - b) for a, b in zip(got_rms, gt_rms)) < 1e-4


def test_full_suite_and_npu_gains():
    res = run_nonlin_accuracy_suite(seed=2026)
    assert res["softmax_lut256_max_err"] < 5e-4
    assert res["softmax_direct_d1_max_err"] > 100.0 * res["softmax_lut256_max_err"]
    assert EDGE_NPU_MODELS["Pure-INT32-LUT256-NPU"].fp32_units_required == 0
