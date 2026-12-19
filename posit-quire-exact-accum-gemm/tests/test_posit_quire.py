"""Unit and numerical-parity tests for posit-quire-exact-accum-gemm."""

from fractions import Fraction
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator import (
    POSIT8,
    POSIT16,
    dot_fp16_seq,
    dot_posit16_no_quire,
    dot_posit16_quire256,
    encode_decode_posit_exact,
    generate_catastrophic_cancellation_case,
    layernorm_variance_benchmark,
    posit_fraction_bits,
    run_outlier_posit8_benchmark,
)


def test_posit_tapered_precision_bits():
    assert posit_fraction_bits(POSIT16, 0) == 11
    assert posit_fraction_bits(POSIT16, 3) == 11
    assert posit_fraction_bits(POSIT8, 0) == 4
    assert posit_fraction_bits(POSIT8, 8) == 0


def test_posit_exact_powers_of_two():
    for e in [-8, -1, 0, 1, 4, 10]:
        val = 2.0 ** e
        assert encode_decode_posit_exact(val, POSIT16) == Fraction(val)
        assert encode_decode_posit_exact(-val, POSIT16) == Fraction(-val)


def test_quire_exact_cancellation_zero_error():
    a = [1024.0, 0.00390625, -1024.0]
    b = [1024.0, 1.0, 1024.0]
    res_f, res_exact = dot_posit16_quire256(a, b)
    assert res_exact == Fraction(1, 256)
    assert abs(res_f - 0.00390625) == 0.0
    assert dot_posit16_no_quire(a, b) == 0.0


def test_catastrophic_cancellation_benchmark():
    a, b, exact_gt = generate_catastrophic_cancellation_case(k=128, seed=2026)
    _, res_exact = dot_posit16_quire256(a, b)
    assert res_exact == exact_gt
    err_no_quire = abs(dot_posit16_no_quire(a, b) - float(exact_gt)) / abs(float(exact_gt))
    err_fp16 = abs(dot_fp16_seq(a, b) - float(exact_gt)) / abs(float(exact_gt))
    assert err_no_quire > 0.5
    assert err_fp16 > 0.5


def test_layernorm_variance_eliminates_cancellation():
    ln = layernorm_variance_benchmark(d=128, mean_shift=1024.0, seed=2026)
    assert ln["var_quire"] > 0.0
    assert ln["rel_err_quire"] < 0.25
    assert ln["var_no_quire"] < 0.0
    assert ln["var_fp16"] < 0.0


def test_posit8_centered_beats_unscaled_and_fp8():
    p8 = run_outlier_posit8_benchmark(trials=30, k=64, seed=2026)
    assert p8["gauss_rmse_posit8_centered"] < p8["gauss_rmse_fp8_e4m3"]
    assert p8["outlier_rmse_posit8_centered"] * 4.0 < p8["outlier_rmse_posit8_unscaled"]
    assert p8["outlier_rmse_posit8_unscaled"] > 0.15
