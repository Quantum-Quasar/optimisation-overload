"""Unit, parity, and falsification tests for `lean4-ieee754-fp-bounds-dyadic`."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from ieee754_formats import (
    FP4_E2M1,
    FP8_E5M2,
    FP8_E4M3,
    BF16,
    FP32,
    round_to_format_rtne,
    enumerate_all_finite_values,
)
from accumulation import (
    exact_dot,
    sequential_sum,
    pairwise_sum,
    kahan_sum,
    pairwise_tree_depth,
)
from validator import (
    validate_rounding_bounds,
    validate_chained_accumulations,
    validate_graveyard_thresholds,
    validate_robbins_monro_noise_floor,
)


def test_unit_roundoff_strict_ordering() -> None:
    assert FP32.unit_roundoff < BF16.unit_roundoff
    assert BF16.unit_roundoff < FP8_E4M3.unit_roundoff
    assert FP8_E4M3.unit_roundoff < FP8_E5M2.unit_roundoff
    assert FP8_E5M2.unit_roundoff < FP4_E2M1.unit_roundoff
    assert FP4_E2M1.unit_roundoff == Fraction(1, 4)
    assert FP8_E5M2.unit_roundoff == Fraction(1, 8)
    assert FP8_E4M3.unit_roundoff == Fraction(1, 16)
    assert BF16.unit_roundoff == Fraction(1, 256)


@pytest.mark.parametrize("fmt,expected_count", [(FP4_E2M1, 15), (FP8_E4M3, 253), (FP8_E5M2, 247)])
def test_exact_roundtrip_all_finite_codes(fmt, expected_count: int) -> None:
    vals = enumerate_all_finite_values(fmt)
    assert len(vals) == expected_count
    rt = round_to_format_rtne(vals, fmt)
    assert np.array_equal(vals, rt)


def test_bf16_tie_to_even_and_stagnation() -> None:
    # At 256.0, ulp(256.0) = 2.0, so 256.0 + 1.0 is an exact tie between 256 (even) and 258 (even? 0b..0 vs 0b..1)
    assert float(round_to_format_rtne(256.0 + 1.0, BF16)) == 256.0
    assert float(round_to_format_rtne(256.0 + 1.5, BF16)) == 258.0
    # Verify exact sequential stagnation on 512 ones
    ones = np.ones(512, dtype=np.float64)
    assert sequential_sum(ones, BF16) == 256.0
    assert pairwise_sum(ones, BF16) == 512.0
    assert kahan_sum(ones, BF16) == 512.0


def test_higham_gamma_poles_and_monotonicity() -> None:
    assert FP4_E2M1.higham_pole_n == 4
    assert FP8_E5M2.higham_pole_n == 8
    assert FP8_E4M3.higham_pole_n == 16
    assert BF16.higham_pole_n == 256
    with pytest.raises(ValueError):
        FP4_E2M1.higham_gamma(4)
    with pytest.raises(ValueError):
        BF16.higham_gamma(256)
    assert BF16.higham_gamma(4) < BF16.higham_gamma(16) < BF16.higham_gamma(64)


def test_pairwise_tree_depth() -> None:
    assert pairwise_tree_depth(16) == 4
    assert pairwise_tree_depth(64) == 6
    assert pairwise_tree_depth(256) == 8
    assert pairwise_tree_depth(1024) == 10
    assert pairwise_tree_depth(4096) == 12


def test_empirical_rounding_bounds_zero_violations() -> None:
    res = validate_rounding_bounds(n_per_bucket=2500)
    assert res["total_samples"] == 40000
    for fmt_name, stats in res["formats"].items():
        assert stats["normal_bound_violations"] == 0, fmt_name
        assert stats["subnormal_bound_violations"] == 0, fmt_name
        assert stats["subnormal_exceeds_u_count"] > 0, fmt_name


def test_chained_accumulations_and_graveyard() -> None:
    acc = validate_chained_accumulations()
    for row in acc["rows"]:
        assert row["pair_within_gamma"] is True
        assert row["seq_within_gamma"] is True

    gv = validate_graveyard_thresholds()
    assert gv["G2_bf16_const_one"]["stalled_at_256"] is True
    assert gv["G3_bf16_sgd_stagnation"]["update_flushed_to_zero"] is True
    assert gv["G4_fp8_e4m3_subnormal_blowup"]["exceeds_normal_bound"] is True


def test_robbins_monro_returns_finite_metrics() -> None:
    rm = validate_robbins_monro_noise_floor(steps=500)
    assert rm["const_fp32_tail_mse"] >= 0.0
    assert rm["const_bf16_tail_mse"] >= 0.0
    assert rm["rm_fp32_final_sq_err"] >= 0.0
    assert rm["rm_bf16_final_sq_err"] >= 0.0
