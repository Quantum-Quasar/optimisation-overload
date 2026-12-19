"""Unit, parity, NIAH, crossover, and falsification tests for subquad-blocksparse-crossover."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from src.attention import (
    apply_rope,
    build_rope_block_envelope,
    compute_block_upper_bounds,
    compute_niah_recall,
    exact_dense_attention,
    fixed_stride_block_sparse_attention,
    generate_flat_spectrum_workload,
    generate_niah_workload,
    naive_unaligned_topk_attention,
    normalized_attention_entropy,
    relative_l2_error,
    sa_fmm_wave12_baseline,
    tc_rope_block_fmm_attention,
    tiled_online_softmax_attention,
)
from src.hardware_model import (
    B200_SXM,
    H100_SXM5,
    estimate_attention_cost,
    find_crossover_L,
    wgmma_padding_efficiency,
)


def test_rope_preserves_l2_norm():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((128, 64))
    y = apply_rope(x)
    np.testing.assert_allclose(np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("block_m,block_n", [(64, 64), (128, 64)])
def test_tiled_online_softmax_fp64_parity(block_m: int, block_n: int):
    w = generate_niah_workload(L=256, d=128, d_nope=64, num_needles=2, beta=8.0, seed=11)
    exact, _ = exact_dense_attention(w["Q"], w["K"], w["V"], causal=True)
    tiled = tiled_online_softmax_attention(w["Q"], w["K"], w["V"], block_m=block_m, block_n=block_n, causal=True)
    assert relative_l2_error(tiled, exact) < 1e-13


def test_tc_fmm_exact_when_no_blocks_pruned():
    w = generate_niah_workload(L=256, d=128, d_nope=64, num_needles=1, beta=4.0, seed=19)
    exact, _ = exact_dense_attention(w["Q"], w["K"], w["V"], causal=True)
    out, stats = tc_rope_block_fmm_attention(w["Q"], w["K"], w["V"], d_nope=64, tau=1e6, causal=True)
    assert stats["active_block_frac"] == 1.0
    assert relative_l2_error(out, exact) < 1e-13


def test_two_level_rope_envelope_zero_violations():
    w = generate_niah_workload(L=512, d=128, d_nope=64, num_needles=4, beta=12.0, seed=23)
    env = build_rope_block_envelope(w["K"], w["V"], d_nope=64, block_size=64, super_factor=4, num_bands=8)
    U_super, U_block = compute_block_upper_bounds(w["Q"], env, envelope_slack=1.0)
    logits = (w["Q"] @ w["K"].T) / np.sqrt(128.0)

    for b in range(env.num_blocks):
        s, e = b * 64, min((b + 1) * 64, 512)
        assert np.all(np.max(logits[:, s:e], axis=1) <= U_block[:, b] + 1e-12)

    for sb in range(env.num_super):
        s, e = sb * 256, min((sb + 1) * 256, 512)
        assert np.all(np.max(logits[:, s:e], axis=1) <= U_super[:, sb] + 1e-12)


@pytest.mark.parametrize("num_needles", [1, 4])
@pytest.mark.parametrize("beta", [4.0, 8.0, 12.0])
def test_tc_rope_block_fmm_niah_exact_recall(num_needles: int, beta: float):
    w = generate_niah_workload(L=1024, d=128, d_nope=64, num_needles=num_needles, beta=beta, seed=42 + num_needles)
    exact, _ = exact_dense_attention(w["Q"], w["K"], w["V"], causal=True)
    out, _ = tc_rope_block_fmm_attention(w["Q"], w["K"], w["V"], d_nope=64, causal=True)
    recall, needle_err = compute_niah_recall(out, exact, w["query_positions"], w["needle_values"])
    assert recall == 1.0
    assert needle_err < 1e-3
    assert relative_l2_error(out, exact) < 0.005


def test_fixed_stride_fails_off_stride_niah():
    w = generate_niah_workload(L=1024, d=128, d_nope=64, num_needles=4, beta=8.0, seed=46)
    exact, _ = exact_dense_attention(w["Q"], w["K"], w["V"], causal=True)
    out, _ = fixed_stride_block_sparse_attention(w["Q"], w["K"], w["V"], causal=True)
    recall, _ = compute_niah_recall(out, exact, w["query_positions"], w["needle_values"])
    assert recall == 0.0


def test_baselines_finite_and_well_shaped():
    w = generate_niah_workload(L=512, d=128, d_nope=64, num_needles=1, beta=8.0, seed=42)
    sa_out, _ = sa_fmm_wave12_baseline(w["Q"], w["K"], w["V"], causal=True)
    nk_out, _ = naive_unaligned_topk_attention(w["Q"], w["K"], w["V"], top_k=64, causal=True)
    assert sa_out.shape == w["V"].shape and np.all(np.isfinite(sa_out))
    assert nk_out.shape == w["V"].shape and np.all(np.isfinite(nk_out))


def test_hardware_crossover_below_1024():
    l_h100 = find_crossover_L("tc_rope_block_fmm", hw=H100_SXM5)
    l_b200 = find_crossover_L("tc_rope_block_fmm", hw=B200_SXM)
    assert l_h100 <= 1024
    assert l_b200 <= 1024
    assert find_crossover_L("sa_fmm_wave12", hw=H100_SXM5) == 3859
    assert find_crossover_L("sa_fmm_wave12", hw=B200_SXM) == 3747


def test_adversarial_unaligned_16x16_wgmma_waste():
    assert wgmma_padding_efficiency(64, 64, H100_SXM5) == 1.0
    assert wgmma_padding_efficiency(128, 64, H100_SXM5) == 1.0
    assert abs(wgmma_padding_efficiency(16, 16, H100_SXM5) - 0.0625) < 1e-12
    assert find_crossover_L("unaligned_16x16", hw=H100_SXM5) > 4096


def test_adversarial_flat_spectrum_vanishing_sparsity():
    wf = generate_flat_spectrum_workload(L=512, d=128, d_nope=64, seed=123)
    _, weights = exact_dense_attention(wf["Q"], wf["K"], wf["V"], causal=True)
    assert normalized_attention_entropy(weights) > 0.95
    _, st = tc_rope_block_fmm_attention(wf["Q"], wf["K"], wf["V"], d_nope=64, causal=True)
    assert st["active_block_frac"] == 1.0


def test_adversarial_slack_pruning_causes_needle_miss():
    w = generate_niah_workload(L=1024, d=128, d_nope=64, num_needles=4, beta=12.0, seed=46)
    exact, _ = exact_dense_attention(w["Q"], w["K"], w["V"], causal=True)
    out_slack, _ = tc_rope_block_fmm_attention(w["Q"], w["K"], w["V"], d_nope=64, causal=True, envelope_slack=0.0)
    recall, _ = compute_niah_recall(out_slack, exact, w["query_positions"], w["needle_values"])
    assert recall == 0.0
    assert relative_l2_error(out_slack, exact) > 0.50


def test_adversarial_short_sequence_loses_to_fa3():
    for L_short in (64, 128, 256):
        t_fa3 = estimate_attention_cost("fa3", L_short, H100_SXM5)["latency_ms"]
        t_tc = estimate_attention_cost("tc_rope_block_fmm", L_short, H100_SXM5)["latency_ms"]
        assert t_tc > t_fa3
