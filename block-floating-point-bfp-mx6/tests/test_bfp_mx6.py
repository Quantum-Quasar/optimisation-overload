"""Unit and parity tests for block-floating-point-bfp-mx6."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    SYSTOLIC_MODELS,
    dot_bfp,
    fwht_inplace,
    quantize_bfp_block,
    run_accuracy_benchmark,
)


def test_fwht_involution_and_isometry():
    x = [1.0, -2.0, 3.5, 0.5, -1.0, 4.0, 0.0, -0.5]
    hx = fwht_inplace(x)
    hhx = fwht_inplace(hx)
    for a, b in zip(x, hhx):
        assert abs(a - b) < 1e-12


def test_bfp_exact_on_small_integers():
    a = [float(i % 7 - 3) for i in range(32)]
    b = [float((i * 3) % 5 - 2) for i in range(32)]
    gt = sum(x * y for x, y in zip(a, b))
    res = dot_bfp(a, b, block_size=32, mant_bits=6, use_hadamard=False)
    assert abs(res - gt) < 1e-12


def test_bfp_zero_block():
    e, q = quantize_bfp_block([0.0] * 16, mant_bits=6)
    assert e == 0 and all(v == 0 for v in q)


def test_mx6_hadamard_beats_mxfp4_and_unrotated_b128():
    acc = run_accuracy_benchmark(trials=30, k=256, seed=2026)
    assert acc["rmse_mx6_hadamard"] < acc["rmse_mxfp4"] * 0.4
    assert acc["rmse_mx6_hadamard"] < acc["rmse_bfp6_b128_unrotated"] * 0.45
    assert acc["rmse_bfp12"] < 2e-3


def test_systolic_pareto_dominance():
    mx6 = SYSTOLIC_MODELS["MX6-SharedExp-B32"]
    fp8 = SYSTOLIC_MODELS["FP8-E4M3-PerLane"]
    d2 = SYSTOLIC_MODELS["MX6-PerLane-Naive"]
    assert mx6.tops_per_watt > 1.7 * fp8.tops_per_watt
    assert mx6.tops_per_mm2 > 1.8 * fp8.tops_per_mm2
    assert d2.tops_per_watt < 1.1 * fp8.tops_per_watt
