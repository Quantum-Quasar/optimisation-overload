"""Unit and parity tests for `grouped-query-attn-gqa-mqa-ratio`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    B200,
    H100,
    RUBIN,
    evaluate_gqa_point,
    naive_repeat_interleave_gqa_fp64,
    roofline_ridge_gqa_codesigner,
    verify_numerical_parity,
    zerocopy_gqa_mma_grouped_fp64,
)


def test_zerocopy_gqa_exact_fp64_parity() -> None:
    res = verify_numerical_parity(seed=77)
    assert res["a1_max_err"] < 1e-12
    assert res["a1_kv_factor"] == 1
    assert res["d2_kv_factor"] == 17


def test_gqa_parity_across_multiple_ratios() -> None:
    rng = np.random.default_rng(13)
    for G in (1, 2, 4, 8, 16):
        Hq, Hkv = 16, 16 // G
        q = rng.standard_normal((2, Hq, 16))
        k = rng.standard_normal((2, Hkv, 24, 16))
        v = rng.standard_normal((2, Hkv, 24, 16))
        ref, _ = naive_repeat_interleave_gqa_fp64(q, k, v)
        out, factor = zerocopy_gqa_mma_grouped_fp64(q, k, v)
        assert factor == 1
        assert np.max(np.abs(out - ref)) < 1e-12


def test_dead_end_d1_mha_falsified() -> None:
    d1 = evaluate_gqa_point(H100, 64, 1, 16, 8192)
    a2 = roofline_ridge_gqa_codesigner(H100, 64, 16, 8192)
    assert d1.kv_hbm_bytes == a2.group_ratio * a2.kv_hbm_bytes
    assert d1.decode_time_us / a2.decode_time_us >= 7.0


def test_dead_end_d2_repeat_interleave_falsified() -> None:
    a1 = evaluate_gqa_point(B200, 64, 8, 32, 16384, repeat_materialize=False)
    d2 = evaluate_gqa_point(B200, 64, 8, 32, 16384, repeat_materialize=True)
    assert d2.kv_hbm_bytes == 17 * a1.kv_hbm_bytes
    assert d2.decode_time_us / a1.decode_time_us >= 12.0


def test_dead_end_d3_mqa_quality_penalty() -> None:
    a2 = roofline_ridge_gqa_codesigner(RUBIN, 64, 64, 32768)
    d3 = evaluate_gqa_point(RUBIN, 64, 64, 64, 32768)
    assert a2.quality_penalty_ppl <= 0.05
    assert d3.quality_penalty_ppl >= 0.35


def test_arch_ridge_ordering() -> None:
    assert RUBIN.ridge_flop_per_byte > H100.ridge_flop_per_byte
    assert B200.hbm_bw_tbps > H100.hbm_bw_tbps
