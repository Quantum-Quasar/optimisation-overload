"""Unit and numerical parity tests for `flash-decoding-split-k-reduction`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    FlashDecodeConfig,
    eval_alg1_wave_quantized_splitk,
    eval_alg2_tree_lse_fused_splitk,
    eval_dead_end_d1_no_splitk,
    eval_dead_end_d2_max_oversplit,
    verify_exact_splitk_tree_lse_parity,
)


def test_exact_fp64_tree_lse_parity_16_splits():
    res = verify_exact_splitk_tree_lse_parity(seed=7, seq_len=512, head_dim=64, num_splits=16, logit_scale=50.0)
    assert res["max_err_fp64"] < 1e-13
    assert res["alg2_fp32_nan_count"] == 0.0


def test_exact_fp64_tree_lse_parity_odd_splits():
    res = verify_exact_splitk_tree_lse_parity(seed=19, seq_len=500, head_dim=32, num_splits=13, logit_scale=30.0)
    assert res["max_err_fp64"] < 1e-13


def test_d3_unstabilized_exp_overflows_to_nan():
    res = verify_exact_splitk_tree_lse_parity(seed=42, seq_len=1024, head_dim=64, num_splits=16)
    assert res["d3_fp32_nan_count"] == 64.0
    assert res["alg2_fp32_nan_count"] == 0.0


def test_d1_no_splitk_starves_h100_sms():
    cfg = FlashDecodeConfig("t", batch_size=1, h_q=64, h_kv=8, seq_len=131072, num_sms=132)
    d1 = eval_dead_end_d1_no_splitk(cfg)
    a2 = eval_alg2_tree_lse_fused_splitk(cfg)
    assert d1.sm_utilization_pct < 7.0
    assert a2.sm_utilization_pct > 90.0
    assert d1.total_latency_us / a2.total_latency_us >= 10.0


def test_d2_oversplit_explodes_stage2_and_scratchpad():
    cfg = FlashDecodeConfig("t", batch_size=1, h_q=64, h_kv=8, seq_len=131072, num_sms=132)
    d2 = eval_dead_end_d2_max_oversplit(cfg)
    a2 = eval_alg2_tree_lse_fused_splitk(cfg)
    assert d2.num_splits == 2048
    assert d2.total_latency_us / a2.total_latency_us >= 1.8
    assert d2.scratchpad_mb / a2.scratchpad_mb >= 50.0


def test_alg2_tree_beats_or_matches_alg1_linear():
    cfg = FlashDecodeConfig("t", batch_size=2, h_q=64, h_kv=8, seq_len=65536, num_sms=132)
    a1 = eval_alg1_wave_quantized_splitk(cfg)
    a2 = eval_alg2_tree_lse_fused_splitk(cfg)
    assert a2.total_latency_us <= a1.total_latency_us
