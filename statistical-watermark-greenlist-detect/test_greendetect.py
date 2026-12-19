"""Pytest test suite for `statistical-watermark-greenlist-detect`."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from sim import run_attack_sweep, simulate_watermark_eval  # noqa: E402


def test_unwatermarked_null_hypothesis_calibration():
    """Unwatermarked text must have mean z near 0, ~0% FPR at z>=3.09, and exact 1.000x PPL."""
    m = simulate_watermark_eval("unwatermarked", seq_len=200, num_trials=40, edit_rate=0.0)
    assert abs(m.mean_z_score) < 0.5
    assert m.tpr_at_fpr_1e3 <= 0.05
    assert np.isclose(m.overall_ppl_ratio, 1.0, atol=1e-12)
    assert np.isclose(m.low_entropy_ppl_ratio, 1.0, atol=1e-12)


def test_greendetect_zero_low_entropy_distortion_and_high_tpr():
    """GreenDetect-WM achieves exact 1.0000x low-entropy PPL and 100% TPR at 0% edit rate."""
    m = simulate_watermark_eval("greendetect_wm", seq_len=200, num_trials=40, edit_rate=0.0)
    assert np.isclose(m.low_entropy_ppl_ratio, 1.0, atol=1e-12)
    assert m.low_entropy_accuracy >= 0.90
    assert m.tpr_at_fpr_1e3 >= 0.98
    assert m.mean_z_score >= 13.0


def test_fixed_high_delta_kgw_destroys_low_entropy_perplexity():
    """Fixed high-delta KGW (delta=4.0) blows up low-entropy PPL >5x vs GreenDetect-WM's 1.0000x."""
    kgw = simulate_watermark_eval("fixed_high_delta_kgw", seq_len=200, num_trials=40, edit_rate=0.0)
    gd = simulate_watermark_eval("greendetect_wm", seq_len=200, num_trials=40, edit_rate=0.0)
    assert kgw.low_entropy_ppl_ratio > 5.0
    assert kgw.low_entropy_accuracy < gd.low_entropy_accuracy - 0.20


def test_low_entropy_collapse_fails_detection():
    """Fixed moderate-delta KGW on 95% low-entropy text collapses detection TPR below 15%."""
    lowc = simulate_watermark_eval("low_entropy_collapse", seq_len=200, num_trials=40, edit_rate=0.0)
    assert lowc.tpr_at_fpr_1e3 < 0.15
    assert lowc.mean_z_score < 2.0


def test_gumbel_aaronson_distortion_free_property():
    """Pure Gumbel/Aaronson watermarking achieves exact 1.0000x marginal PPL and >99% TPR."""
    gumb = simulate_watermark_eval("gumbel_aaronson_pure", seq_len=200, num_trials=40, edit_rate=0.0)
    assert np.isclose(gumb.overall_ppl_ratio, 1.0, atol=1e-12)
    assert np.isclose(gumb.low_entropy_ppl_ratio, 1.0, atol=1e-12)
    assert gumb.tpr_at_fpr_1e3 >= 0.98


@pytest.mark.parametrize("edit_rate", [0.10, 0.20, 0.30, 0.40])
def test_paraphrase_substitution_survival_and_monotonic_decay(edit_rate: float):
    """Under 10%-40% substitution attacks, GreenDetect-WM maintains >=95% TPR while z decays smoothly."""
    m0 = simulate_watermark_eval("greendetect_wm", seq_len=200, num_trials=30, edit_rate=0.0)
    ma = simulate_watermark_eval("greendetect_wm", seq_len=200, num_trials=30, edit_rate=edit_rate)
    assert ma.mean_z_score < m0.mean_z_score
    assert ma.tpr_at_fpr_1e3 >= 0.95
    assert np.isclose(ma.low_entropy_ppl_ratio, 1.0, atol=1e-12)


def test_detection_power_grows_with_token_length():
    """Longer watermarked sequences (T=200 vs T=40) must achieve strictly higher mean z-score."""
    short = simulate_watermark_eval("greendetect_wm", seq_len=40, num_trials=40, edit_rate=0.10)
    long = simulate_watermark_eval("greendetect_wm", seq_len=200, num_trials=40, edit_rate=0.10)
    assert long.mean_z_score > short.mean_z_score * 1.8


def test_deterministic_reproducibility():
    """Identical seed must yield bit-identical WatermarkMetrics."""
    m1 = simulate_watermark_eval("greendetect_wm", seq_len=100, num_trials=20, edit_rate=0.20, seed=77)
    m2 = simulate_watermark_eval("greendetect_wm", seq_len=100, num_trials=20, edit_rate=0.20, seed=77)
    assert m1 == m2
