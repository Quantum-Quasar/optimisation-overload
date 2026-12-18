"""Unit, parity, crossover, thermal, and falsification tests for memory-centric-pim-hbm4-sim."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from algorithms import (
    bank_local_int4_dequant_gemv,
    bank_tile_stream_attention,
    closed_form_ai_crossover,
    closed_form_dense_batch_crossover,
    evaluate_policy,
    evaluate_prefill_policy,
    exact_reference_attention,
    find_empirical_batch_crossover,
    find_empirical_context_crossover,
    naive_fp16_softmax_attention,
    quantize_int4_groupwise,
)
from hardware import (
    B200_SXM,
    RUBIN_HBM4_GPU,
    RUBIN_HBM4_PIM_DEFAULT,
    make_rubin_hbm4_pim,
)
from models import DEEPSEEK_671B_MOE, LLAMA3_70B_DENSE


def test_closed_form_crossovers() -> None:
    i_fp16 = closed_form_ai_crossover(RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    b_fp16 = closed_form_dense_batch_crossover(RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    b_int4 = closed_form_dense_batch_crossover(RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "int4")
    assert math.isclose(i_fp16, 16.0, rel_tol=1e-9)
    assert math.isclose(b_fp16, 16.0, rel_tol=1e-9)
    assert 4.8 < b_int4 < 5.0


def test_thermal_tdp_invariance_across_sweep() -> None:
    for alpha in [4.0, 6.0, 8.0]:
        for tdp in [15.0, 20.0, 25.0]:
            pim = make_rubin_hbm4_pim(internal_bw_multiplier=alpha, tdp_per_stack_watts=tdp)
            for ai in [0.5, 1.0, 4.0, 8.0, 16.0, 64.0]:
                bw = pim.thermal_feasible_bw_tbps(ai, "fp16")
                p = pim.stack_power_watts(bw, ai, "fp16")
                assert p <= tdp + 1e-9
                assert bw <= pim.agg_internal_bw_tbps + 1e-9


def test_hybrid_strictly_dominates_both_pure_regimes_at_large_b_long_l() -> None:
    r_gpu = evaluate_policy("pure_gpu", LLAMA3_70B_DENSE, 64, 131072, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    r_pim = evaluate_policy("pure_pim_gated", LLAMA3_70B_DENSE, 64, 131072, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    r_hyb = evaluate_policy("roofline_dispatch_pim", LLAMA3_70B_DENSE, 64, 131072, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    assert r_hyb.tpot_ms < r_pim.tpot_ms < r_gpu.tpot_ms
    assert r_hyb.pim_ops == ("kv_cache_attn",)
    assert set(r_hyb.gpu_ops) == {"qkv_o_proj", "dense_ffn"}
    assert not r_hyb.thermal_violation


def test_moe_extends_batch_crossover_far_beyond_dense() -> None:
    b_dense = find_empirical_batch_crossover(
        LLAMA3_70B_DENSE, 1024, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16"
    )
    b_moe = find_empirical_batch_crossover(
        DEEPSEEK_671B_MOE, 1024, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16"
    )
    assert b_dense == 18
    assert b_moe == 299
    assert b_moe > 15 * b_dense


def test_context_crossover_monotonicity() -> None:
    l24 = find_empirical_context_crossover(
        LLAMA3_70B_DENSE, 24, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16"
    )
    l32 = find_empirical_context_crossover(
        LLAMA3_70B_DENSE, 32, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16"
    )
    l48 = find_empirical_context_crossover(
        LLAMA3_70B_DENSE, 48, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16"
    )
    assert l24 is not None and l32 is not None and l48 is not None
    assert l24 < l32 < l48


def test_bank_tile_stream_attention_exact_parity_with_outliers() -> None:
    rng = np.random.default_rng(123)
    d_head = 128
    seq_len = 8192
    q = rng.standard_normal(d_head)
    k = rng.standard_normal((seq_len, d_head))
    v = rng.standard_normal((seq_len, d_head))
    # Inject +/-12 sigma outlier logits
    k[777] = q * (12.0 / math.sqrt(d_head)) * 12.0
    k[5555] = -q * (12.0 / math.sqrt(d_head)) * 12.0

    ref = exact_reference_attention(q, k, v)
    out, pin_words = bank_tile_stream_attention(q, k, v, num_stacks=8, banks_per_stack=16)
    naive, naive_pin = naive_fp16_softmax_attention(q, k, v)

    assert np.max(np.abs(out - ref)) < 1e-12
    assert pin_words == 8 * (d_head + 2)
    assert naive_pin == seq_len
    assert pin_words < naive_pin
    assert not np.all(np.isfinite(naive)), "Naive FP16 softmax should overflow to Inf/NaN"


def test_bank_local_int4_dequant_gemv_exact_parity() -> None:
    rng = np.random.default_rng(99)
    w = rng.standard_normal((256, 1024)) * 0.25
    x = rng.standard_normal(1024)
    qw, sc, zp = quantize_int4_groupwise(w, group_size=128)
    w_ref = (qw.astype(np.float64) * sc[:, :, None] + zp[:, :, None]).reshape(256, 1024)
    y_ref = w_ref @ x
    y_pim = bank_local_int4_dequant_gemv(x, qw, sc, zp, num_stacks=8)
    assert np.max(np.abs(y_pim - y_ref)) < 1e-13


def test_all_four_dead_ends_falsified() -> None:
    # 1. Prefill + large-batch dense GEMM compute-bound regression
    pf_gpu = evaluate_prefill_policy("pure_gpu", LLAMA3_70B_DENSE, 2048, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT)
    pf_pim = evaluate_prefill_policy("pure_pim_gated", LLAMA3_70B_DENSE, 2048, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT)
    pf_hyb = evaluate_prefill_policy("roofline_dispatch_pim", LLAMA3_70B_DENSE, 2048, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT)
    assert pf_pim.tpot_ms / pf_gpu.tpot_ms > 13.0
    assert pf_hyb.tpot_ms == pf_gpu.tpot_ms

    # 2. Ungated thermal throttling
    hyb = evaluate_policy("roofline_dispatch_pim", LLAMA3_70B_DENSE, 1, 8192, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT)
    ung = evaluate_policy("dead_end_ungated_thermal", LLAMA3_70B_DENSE, 1, 8192, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT)
    assert ung.thermal_violation
    assert ung.tpot_ms / hyb.tpot_ms > 2.0

    # 3. Unaligned cross-stack pin reduction
    unal = evaluate_policy("dead_end_unaligned_pin", LLAMA3_70B_DENSE, 1, 8192, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT)
    assert unal.tpot_ms / hyb.tpot_ms > 2.3

    # 4. Naive FP16 softmax latency blowup on long context
    hyb_l = evaluate_policy("roofline_dispatch_pim", LLAMA3_70B_DENSE, 64, 131072, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT)
    ns_l = evaluate_policy("dead_end_naive_fp16_softmax", LLAMA3_70B_DENSE, 64, 131072, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT)
    assert ns_l.tpot_ms / hyb_l.tpot_ms > 1.4


def test_energy_per_token_dominance_over_b200_and_rubin() -> None:
    b200 = evaluate_policy("pure_gpu", LLAMA3_70B_DENSE, 1, 8192, B200_SXM, RUBIN_HBM4_PIM_DEFAULT)
    rubin = evaluate_policy("pure_gpu", LLAMA3_70B_DENSE, 1, 8192, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT)
    hyb = evaluate_policy("roofline_dispatch_pim", LLAMA3_70B_DENSE, 1, 8192, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT)
    assert rubin.energy_mj_per_token / hyb.energy_mj_per_token > 9.5
    assert b200.tpot_ms / hyb.tpot_ms > 7.0
