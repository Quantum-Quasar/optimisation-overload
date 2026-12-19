"""Unit and numerical parity tests for `hybrid-microscale-fp4-e5m2/`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from formats import (
    FP4_E2M1_POS_GRID,
    FP8_E4M3_DYN_RANGE,
    FP8_E5M2_DYN_RANGE,
    effective_bits_per_element,
    quantize_bf16,
    quantize_e8m0_ceil,
    quantize_fp4_e2m1,
    quantize_fp8_e4m3,
    quantize_fp8_e5m2,
    verify_exhaustive_format_roundtrips,
)
from quantizers import (
    apply_wht_1d_last_axis,
    apply_wht_2d_tiles,
    hadamard_matrix,
    quantize_hybmicro_fp4_backward,
    quantize_hybmicro_fp4_forward,
    quantize_nvfp4,
    quantize_ocp_mxfp4,
    quantize_two_level_fp4,
    quantize_weight_2d_hybmicro,
    rademacher_hadamard,
)
from training_sim import (
    evaluate_regime_matrix,
    run_falsification_sweeps,
    run_training_benchmark,
)


def test_exhaustive_format_roundtrips() -> None:
    res = verify_exhaustive_format_roundtrips()
    assert res["mismatches"] == 0
    assert res["total_codes"] == 770


def test_fp4_e2m1_rtne_ties_to_even() -> None:
    # Midpoints on [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    # 0.25 -> 0.0 (idx 0 even), 0.75 -> 1.0 (idx 2 even), 1.25 -> 1.0 (idx 2 even),
    # 1.75 -> 2.0 (idx 4 even), 2.5 -> 2.0 (idx 4 even), 3.5 -> 4.0 (idx 6 even), 5.0 -> 4.0 (idx 6 even)
    mids = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    expected = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    np.testing.assert_array_equal(quantize_fp4_e2m1(mids, stochastic=False), expected)
    np.testing.assert_array_equal(quantize_fp4_e2m1(-mids, stochastic=False), -expected)


def test_stochastic_rounding_unbiasedness() -> None:
    rng = np.random.default_rng(777)
    for target in (0.12, 0.37, 1.23, 2.71, 4.85):
        samples = np.full(40000, target, dtype=np.float64)
        q = quantize_fp4_e2m1(samples, stochastic=True, rng=rng)
        assert abs(float(np.mean(q)) - target) < 0.02


def test_dynamic_range_ratio_exact() -> None:
    assert FP8_E4M3_DYN_RANGE == 229376.0
    assert FP8_E5M2_DYN_RANGE == 3758096384.0
    assert FP8_E5M2_DYN_RANGE / FP8_E4M3_DYN_RANGE == 16384.0


def test_effective_bits_accounting() -> None:
    assert effective_bits_per_element(4, 8, 32) == pytest.approx(4.25)
    assert effective_bits_per_element(4, 8, 16) == pytest.approx(4.50)
    b_guarded = effective_bits_per_element(4, 8, 16, global_bits=32, num_elements=131072, row_guard_bits=8, row_width=1024)
    assert 4.50 < b_guarded < 4.51


def test_wht_1d_and_2d_orthogonality_and_gemm_invariance() -> None:
    rng = np.random.default_rng(99)
    for b in (16, 32):
        h = hadamard_matrix(b)
        assert np.max(np.abs(h.T @ h - np.eye(b))) < 1e-13
        q = rademacher_hadamard(b, seed=42)
        assert np.max(np.abs(q.T @ q - np.eye(b))) < 1e-13

    q16_r = rademacher_hadamard(16, seed=10)
    q16_c = rademacher_hadamard(16, seed=11)
    x = rng.standard_normal((32, 64))
    w = rng.standard_normal((64, 64))
    w_rot = apply_wht_2d_tiles(w, q16_r, q16_c)
    w_rec = apply_wht_2d_tiles(w_rot, q16_r.T, q16_c.T)
    assert np.max(np.abs(w - w_rec)) < 1e-13

    y_ref = x @ w.T
    y_rot = apply_wht_1d_last_axis(x, q16_r) @ apply_wht_1d_last_axis(w, q16_r).T
    assert np.max(np.abs(y_ref - y_rot)) < 1e-12


def test_subnormal_guard_eliminates_14_decade_underflow() -> None:
    rng = np.random.default_rng(123)
    exps = np.linspace(2.0, -12.0, 64)[:, None]
    g = rng.standard_normal((64, 256)) * (10.0 ** exps)

    res_nv = quantize_nvfp4(g)
    res_no_guard = quantize_hybmicro_fp4_backward(
        g, rng=np.random.default_rng(1), rotate_wht=True, stochastic=True, subnormal_guard=False
    )
    res_guarded = quantize_hybmicro_fp4_backward(
        g, rng=np.random.default_rng(2), rotate_wht=True, stochastic=True, subnormal_guard=True
    )

    assert res_nv.underflow_rate > 0.60
    assert res_no_guard.underflow_rate > 0.25
    assert res_guarded.underflow_rate < 0.01
    assert res_guarded.subnormal_guard_triggered_frac > 0.30
    assert res_guarded.mean_row_sqnr_db > 16.0


def test_layernorm_small_row_underflow_elimination() -> None:
    rng = np.random.default_rng(321)
    g = rng.standard_normal((64, 256))
    g[48:, :] *= 1e-7

    res_nv = quantize_nvfp4(g)
    res_hyb = quantize_hybmicro_fp4_backward(
        g, rng=np.random.default_rng(3), rotate_wht=True, stochastic=True, subnormal_guard=True
    )
    assert res_nv.small_row_underflow_rate == 1.0
    assert res_hyb.small_row_underflow_rate < 0.01


def test_dead_ends_falsification_thresholds() -> None:
    sweeps = run_falsification_sweeps(seed=2026)

    # E5M2 forward loses SQNR vs E4M3 forward
    assert sweeps["e5m2_forward_mantissa_loss"]["gaussian"]["e5m2_loss_db"] > 0.20
    assert sweeps["e5m2_forward_mantissa_loss"]["student_t3"]["e5m2_loss_db"] > 0.45

    # RTNE has 100% bias below 0.25 * scale while SR has < 3%
    b_map = {r["true_grad"]: r for r in sweeps["rtne_vs_sr_bias_drift"]}
    assert b_map[0.10]["rtne_rel_bias_pct"] == 100.0
    assert b_map[0.10]["sr_rel_bias_pct"] < 3.0


def test_training_benchmark_hybmicro_beats_nvfp4_and_mxfp4() -> None:
    res = run_training_benchmark(steps=60, seed=2026)
    assert res["nvfp4_b16"]["mean_bwd_uf_pct"] > 25.0
    assert res["hybmicro_fp4"]["mean_bwd_uf_pct"] < 1.0
    assert res["hybmicro_fp4"]["val_loss"] < res["nvfp4_b16"]["val_loss"]
    assert res["hybmicro_fp4"]["val_loss"] < res["ocp_mxfp4"]["val_loss"]
