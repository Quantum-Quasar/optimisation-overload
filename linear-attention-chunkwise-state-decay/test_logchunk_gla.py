"""Thorough unit and numerical-parity tests for LogChunk-GLA."""

from __future__ import annotations

import numpy as np
import pytest

import sim


def test_bf16_quantizer_special_values_and_rounding():
    x = np.array([0.0, 1.0, -3.5, 1e-38, 1e38, np.inf, -np.inf, np.nan], dtype=np.float32)
    y = sim.to_bf16(x)
    assert y[0] == 0.0
    assert y[1] == 1.0
    assert y[2] == -3.5
    assert np.isposinf(y[5])
    assert np.isneginf(y[6])
    assert np.isnan(y[7])
    # Relative rounding error for normal values <= 2^-7
    rng = np.random.default_rng(1)
    vals = rng.uniform(0.1, 10.0, size=1024).astype(np.float32)
    q = sim.to_bf16(vals)
    rel = np.max(np.abs(q - vals) / np.abs(vals))
    assert rel <= 2.0 ** -7 + 1e-7


@pytest.mark.parametrize("chunk_size", [16, 32, 64, 128])
def test_exact_fp64_equivalence_recurrent_parallel_chunkwise(chunk_size: int):
    Q, K, V, la = sim.make_synthetic_gla_inputs(
        seq_len=256, d_k=24, d_v=24, decay_min=-0.50, decay_max=-0.01, seed=77
    )
    O_rec, S_rec = sim.gla_recurrent(Q, K, V, la)
    O_par = sim.gla_parallel(Q, K, V, la)
    O_chk, S_chk = sim.gla_chunkwise_logspace(Q, K, V, la, chunk_size=chunk_size, precision="fp64")

    assert np.max(np.abs(O_par - O_rec)) < 1e-12
    assert np.max(np.abs(O_chk - O_rec)) < 1e-12
    assert np.max(np.abs(S_chk - S_rec)) < 1e-12


def test_logchunk_gla_zero_nan_inf_in_fp16_steep_decay():
    Q, K, V, la = sim.make_synthetic_gla_inputs(
        seq_len=512, d_k=32, d_v=32, decay_min=-0.80, decay_max=-0.20, seed=42
    )
    O_ref, _ = sim.gla_recurrent(Q, K, V, la)
    for C in (64, 128, 256):
        O_log, H_log = sim.gla_chunkwise_logspace(Q, K, V, la, chunk_size=C, precision="fp16")
        assert np.all(np.isfinite(O_log))
        assert np.all(np.isfinite(H_log))
        rel = np.linalg.norm(O_log - O_ref) / np.linalg.norm(O_ref)
        assert rel < 1e-2


def test_logchunk_gla_zero_nan_inf_in_bf16_long_chunks():
    Q, K, V, la = sim.make_synthetic_gla_inputs(
        seq_len=512, d_k=32, d_v=32, decay_min=-0.80, decay_max=-0.20, seed=42
    )
    O_ref, _ = sim.gla_recurrent(Q, K, V, la)
    for C in (256, 512):
        O_log, H_log = sim.gla_chunkwise_logspace(Q, K, V, la, chunk_size=C, precision="bf16")
        assert np.all(np.isfinite(O_log))
        assert np.all(np.isfinite(H_log))
        rel = np.linalg.norm(O_log - O_ref) / np.linalg.norm(O_ref)
        assert rel < 1e-2


def test_naive_cumprod_and_exp_factor_fail_in_fp16():
    Q, K, V, la = sim.make_synthetic_gla_inputs(
        seq_len=512, d_k=32, d_v=32, decay_min=-0.80, decay_max=-0.20, seed=42
    )
    o_div = sim.gla_chunkwise_naive_cumprod_div(Q, K, V, la, chunk_size=64, precision="fp16")
    o_fac = sim.gla_chunkwise_naive_exp_factor(Q, K, V, la, chunk_size=64, precision="fp16")
    # Both naive methods produce >50% NaN/Inf corruption in FP16 at C=64
    assert np.mean(~np.isfinite(o_div)) > 0.50
    assert np.mean(~np.isfinite(o_fac)) > 0.50


def test_midpoint_anchor_survives_bf16_c256_but_breaks_at_c512():
    Q, K, V, la = sim.make_synthetic_gla_inputs(
        seq_len=512, d_k=32, d_v=32, decay_min=-0.80, decay_max=-0.20, seed=42
    )
    o_mid_256 = sim.gla_chunkwise_midpoint_anchor(Q, K, V, la, chunk_size=256, precision="bf16")
    o_mid_512 = sim.gla_chunkwise_midpoint_anchor(Q, K, V, la, chunk_size=512, precision="bf16")
    assert np.all(np.isfinite(o_mid_256))
    assert np.mean(~np.isfinite(o_mid_512)) > 0.25


def test_chunk_size_roofline_crossover_h100_and_b200():
    pts = sim.chunk_size_roofline_sweep()
    by_c = {p.chunk_size: p for p in pts}
    # H100 optimal C* = 128 beats both C=16 (memory/launch bound) and C=512 (FLOP/SRAM spill)
    assert by_c[128].h100_ms < by_c[16].h100_ms
    assert by_c[128].h100_ms < by_c[512].h100_ms
    assert by_c[16].h100_ms / by_c[128].h100_ms > 4.0
    # B200 optimal C* = 256 beats both C=16 and C=512
    assert by_c[256].b200_ms < by_c[16].b200_ms
    assert by_c[256].b200_ms < by_c[512].b200_ms
    # All LogChunk-GLA points stay finite and accurate in FP16 & BF16
    for p in pts:
        assert p.fp16_rel_err < 1e-3
        assert p.bf16_rel_err < 1e-2


def test_zero_decay_identity_matches_unweighted_linear_attention():
    Q, K, V, _ = sim.make_synthetic_gla_inputs(seq_len=64, d_k=16, d_v=16, seed=9)
    la_zero = np.zeros_like(Q)
    O_rec, S_rec = sim.gla_recurrent(Q, K, V, la_zero)
    O_chk, S_chk = sim.gla_chunkwise_logspace(Q, K, V, la_zero, chunk_size=16, precision="fp64")
    # With gamma=0, final state equals K^T @ V exactly
    assert np.max(np.abs(S_rec - (K.T @ V))) < 1e-13
    assert np.max(np.abs(S_chk - (K.T @ V))) < 1e-13
    assert np.max(np.abs(O_chk - O_rec)) < 1e-13
