"""Unit and numerical parity tests for z-loss-logit-drift-stabilizer."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import FP8_EXP_LIMIT, rms_norm, run_all, softmax_and_logz


def test_softmax_shift_invariance_and_logz_shift():
    rng = np.random.default_rng(7)
    z = rng.standard_normal((8, 16))
    c = 7.5
    p1, lz1 = softmax_and_logz(z)
    p2, lz2 = softmax_and_logz(z + c)
    assert np.allclose(p1, p2, atol=1e-13)
    assert np.allclose(lz2 - lz1, c, atol=1e-13)


def test_qknorm_bounds_attention_logits_below_fp8_ceiling():
    res = run_all(seed=42)
    assert res["Exact-ZLoss-QKNorm-Guard"].fp8_overflow_layers == 0
    assert res["Exact-ZLoss-QKNorm-Guard"].max_attn_logit_l128 < FP8_EXP_LIMIT


def test_softcap_strictly_bounded_below_cap():
    res = run_all(seed=42)
    assert res["SoftCap-ZLoss-Adaptive"].fp8_overflow_layers == 0
    assert res["SoftCap-ZLoss-Adaptive"].max_attn_logit_l128 < 5.5


def test_unregularized_fp8_explodes_in_128_layers():
    res = run_all(seed=42)
    assert res["Unregularized-FP8-Deep128"].diverged
    assert res["Unregularized-FP8-Deep128"].fp8_overflow_layers >= 50


def test_hard_clamp_and_overreg_hurt_ce_loss():
    res = run_all(seed=42)
    a1 = res["Exact-ZLoss-QKNorm-Guard"].final_ce_loss
    assert res["Hard-Logit-Clamp-NoGrad"].final_ce_loss > a1 * 3.0
    assert res["Excessive-ZLoss-OverReg"].final_ce_loss > a1 * 3.0


def test_rms_norm_unit_mean_square():
    x = np.array([[3.0, -4.0, 5.0, -2.0]])
    y = rms_norm(x, eps=0.0)
    assert abs(float(np.mean(y * y)) - 1.0) < 1e-12
