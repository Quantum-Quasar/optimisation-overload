"""Pytest suite for `stochastic-rounding-fp8-master-free` (Wave 24)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    BF16_FMT,
    FP8_E4M3_FMT,
    quantize_residual_int8_sr,
    run_lr_sweep,
    run_optimizer_trajectory,
    verify_sr_monte_carlo_unbiasedness,
)
from verify import verify_lean_proofs  # noqa: E402


def test_ulp_grid_spacings_exact() -> None:
    x = np.array([1.0, 2.0, 0.5])
    assert np.allclose(BF16_FMT.ulp(x), [2.0 ** -7, 2.0 ** -6, 2.0 ** -8])
    assert np.allclose(FP8_E4M3_FMT.ulp(x), [2.0 ** -3, 2.0 ** -2, 2.0 ** -4])


def test_sr_unbiasedness_and_variance_upper_bound() -> None:
    mc = verify_sr_monte_carlo_unbiasedness(num_samples=50000, seed=123)
    assert mc["abs_bias"] < 5e-5
    assert mc["empirical_var"] <= mc["var_upper_bound"] * 1.02


def test_rtne_swamping_deadlock_below_half_ulp() -> None:
    # At w = 1.0, BF16 half-ULP = 2^-8 = 0.00390625; step = 0.001 < half-ULP must swamp
    w = np.array([1.0])
    w_rtne = BF16_FMT.round_rtne(w + 0.001)
    assert float(w_rtne[0]) == 1.0

    # At lr=1e-5 and lr=1e-4, RTNE-BF16 and RTNE-FP8 make 0% progress
    r_bf16 = run_optimizer_trajectory("RTNE-BF16", lr=1e-4, num_steps=200, seed=42)
    r_fp8 = run_optimizer_trajectory("RTNE-FP8", lr=1e-3, num_steps=200, seed=42)
    assert r_bf16["mean_nonzero_step_frac"] == 0.0
    assert r_fp8["mean_nonzero_step_frac"] == 0.0


def test_int8_sr_residual_quantization_unbiased() -> None:
    rng = np.random.default_rng(99)
    half_ulp = np.full(40000, 0.5 * (2.0 ** -7))
    rem = np.full(40000, 1.37e-5)  # Smaller than INT8 grid spacing (~3.08e-5)
    q_rem = quantize_residual_int8_sr(rem, half_ulp, rng)
    assert abs(float(np.mean(q_rem)) - 1.37e-5) < 5e-7


def test_srkahan_bf16_matches_fp32_master_and_beats_rtne() -> None:
    sweep = run_lr_sweep(lrs=(1e-5, 1e-4, 1e-3), num_steps=500, seed=42)
    for lr in (1e-5, 1e-4, 1e-3):
        fp32_l = sweep[lr]["FP32-Master"]["final_loss"]
        srk_l = sweep[lr]["SRKahan-BF16"]["final_loss"]
        assert srk_l <= fp32_l * 1.015
    assert sweep[1e-3]["RTNE-BF16"]["final_loss"] > 25.0 * sweep[1e-3]["SRKahan-BF16"]["final_loss"]
    assert sweep[1e-3]["SRKahan-BF16"]["final_loss"] < sweep[1e-3]["Pure-SR-BF16"]["final_loss"]


def test_srkahan_fp8_beats_pure_sr_fp8_and_rtne_fp8() -> None:
    sweep = run_lr_sweep(lrs=(1e-4, 1e-3), num_steps=500, seed=42)
    assert sweep[1e-4]["SRKahan-FP8"]["final_loss"] < sweep[1e-4]["Pure-SR-FP8"]["final_loss"]
    assert sweep[1e-3]["SRKahan-FP8"]["final_loss"] < 0.70 * sweep[1e-3]["Pure-SR-FP8"]["final_loss"]
    assert sweep[1e-3]["RTNE-FP8"]["final_loss"] > 10.0 * sweep[1e-3]["SRKahan-FP8"]["final_loss"]


def test_hbm_memory_savings_accounting() -> None:
    r_fp32 = run_optimizer_trajectory("FP32-Master", lr=1e-3, num_steps=5, seed=1)
    r_srk_bf16 = run_optimizer_trajectory("SRKahan-BF16", lr=1e-3, num_steps=5, seed=1)
    r_srk_fp8 = run_optimizer_trajectory("SRKahan-FP8", lr=1e-3, num_steps=5, seed=1)
    assert math.isclose(r_fp32["bytes_per_param"] / r_srk_bf16["bytes_per_param"], 2.0)
    assert math.isclose(r_fp32["bytes_per_param"] / r_srk_fp8["bytes_per_param"], 3.0)


def test_lean4_proofs_compile_cleanly() -> None:
    ok, n_thms, msg = verify_lean_proofs(LAB_DIR / "proofs.lean")
    assert ok, f"Lean 4 proofs failed: {msg}"
    assert n_thms >= 8
