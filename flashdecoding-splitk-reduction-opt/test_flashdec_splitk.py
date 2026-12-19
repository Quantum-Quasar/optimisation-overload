"""Unit and numerical parity tests for `flashdecoding-splitk-reduction-opt`."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from sim import (
    H100_PROFILE,
    evaluate_splitk,
    flash_decoding_splitk_numpy,
    run_benchmark_sweep,
    select_optimal_splitk,
    standard_attention_numpy,
    verify_lse_numerical_parity,
)


def test_lse_splitk_exact_fp64_parity() -> None:
    """Split-K associative LSE reduction matches monolithic Softmax to <1e-13 across splits."""
    errs = verify_lse_numerical_parity(L=2048, D=128, splits=(1, 2, 7, 16, 32, 64), logit_scale=8.0)
    assert errs[1] == 0.0
    for s, err in errs.items():
        assert err < 1e-13, f"Split S={s} exceeded FP64 parity tolerance: {err}"


def test_lse_splitk_extreme_logit_stability() -> None:
    """Max-shift rescaling prevents FP64 overflow even when logits exceed +/- 800."""
    rng = np.random.default_rng(42)
    q = rng.normal(0.0, 80.0, size=(64,))
    k = rng.normal(0.0, 1.5, size=(512, 64))
    v = rng.normal(0.0, 1.0, size=(512, 64))
    ref = standard_attention_numpy(q, k, v)
    out = flash_decoding_splitk_numpy(q, k, v, num_splits=17)
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out - ref))) < 1e-12


def test_unsplit_fa2_underutilizes_h100_at_low_batch() -> None:
    """At B=1 (N0=8), unsplit FA2 uses only 8/132 = 6.1% of H100 SMs; OptSplitK hits 97-100%."""
    fa2 = evaluate_splitk("fa2", B=1, L_kv=524288, S=1)
    s_opt, _ = select_optimal_splitk(B=1, L_kv=524288)
    opt = evaluate_splitk("opt", B=1, L_kv=524288, S=s_opt, fa2_ref_us=fa2.total_us)
    assert fa2.active_sm_util_pct < 7.0
    assert opt.active_sm_util_pct == 100.0
    assert opt.speedup_vs_fa2 > 15.0


def test_optimal_splitk_monotone_in_kv_length() -> None:
    """Longer KV lengths never decrease the closed-form optimal split count S*."""
    for B in (1, 4, 16):
        s_vals = [select_optimal_splitk(B, L)[0] for L in (4096, 16384, 65536, 262144, 524288)]
        assert all(s_vals[i] <= s_vals[i + 1] for i in range(len(s_vals) - 1)), f"Non-monotone for B={B}: {s_vals}"


def test_reduction_overhead_and_scratchpad_strictly_monotone_in_S() -> None:
    """Matches Theorems 6 & 7: both Pass-2 reduce_us and FP32 scratchpad grow strictly in S >= 2."""
    prev_red = 0.0
    prev_mb = 0.0
    for S in (2, 4, 8, 16, 32, 64, 128):
        m = evaluate_splitk("chk", B=16, L_kv=65536, S=S)
        assert m.reduce_us > prev_red
        assert m.partial_scratchpad_mb > prev_mb
        prev_red = m.reduce_us
        prev_mb = m.partial_scratchpad_mb


def test_opt_splitk_dominates_all_baselines_across_full_grid() -> None:
    """Across all 20 (B, L_kv) configs, OptSplitK-FlashDec <= min(FA2, Fixed-S32, OverSplit-S256)."""
    sweep = run_benchmark_sweep()
    assert len(sweep) == 20
    for row in sweep:
        opt = row["opt_splitk"]
        for bname in ("fa2_unsplit", "fixed_s32", "oversplit_s256"):
            base = row[bname]
            assert opt.total_us <= base.total_us + 1e-9, (
                f"OptSplitK ({opt.total_us:.2f}) lost to {bname} ({base.total_us:.2f}) at B={opt.B}, L={opt.L_kv}"
            )


def test_saturated_batch_selects_unsplit_and_avoids_fixed_split_regression() -> None:
    """At B=16/64 and L_kv=4K..64K, OptSplitK selects S*=1, avoiding Fixed-S32 and S=256 slowdowns."""
    for B in (16, 64):
        for L in (4096, 16384, 65536):
            s_opt, _ = select_optimal_splitk(B, L)
            assert s_opt == 1
            m_s32 = evaluate_splitk("s32", B, L, 32)
            m_s256 = evaluate_splitk("s256", B, L, min(256, L // H100_PROFILE.kv_tile_size))
            assert m_s32.speedup_vs_fa2 < 1.0
            assert m_s256.speedup_vs_fa2 < 0.80


def test_zero_wave_tail_lcm_property() -> None:
    """At B=1, S*=33 yields 8 * 33 = 264 = 2 * 132 blocks -> exact 100.0% wave efficiency."""
    m = evaluate_splitk("lcm", B=1, L_kv=524288, S=33)
    assert m.total_blocks == 264
    assert m.waves == 2
    assert m.wave_eff_pct == 100.0
    assert m.active_sm_util_pct == 100.0
