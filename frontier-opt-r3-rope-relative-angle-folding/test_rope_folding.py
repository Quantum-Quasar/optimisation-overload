"""Unit and numerical parity tests for RoPE Relative-Angle Folding & Chebyshev Recurrence."""

import numpy as np
import pytest

from sim import (
    apply_rope,
    attention_logits_naive_rope,
    attention_logits_relative_folded,
    decode_step_relative_folded,
    rope_inv_freq,
    trig_table_chebyshev_naive,
    trig_table_naive,
    trig_table_reinsch_chebyshev,
)


def test_rope_orthogonality_and_norm_preservation():
    """Verify R_m is strictly orthogonal: ||R_m x||_2 == ||x||_2 to machine precision."""
    rng = np.random.default_rng(1)
    theta = rope_inv_freq(128)
    cos_t, sin_t, _ = trig_table_reinsch_chebyshev(64, theta)
    x = rng.standard_normal((64, 128))
    x_rot = apply_rope(x, cos_t, sin_t)
    assert np.max(np.abs(np.linalg.norm(x_rot, axis=-1) - np.linalg.norm(x, axis=-1))) < 1e-13


@pytest.mark.parametrize("S", [256, 1024, 4096])
def test_reinsch_chebyshev_exact_parity_and_transcendental_count(S):
    """Reinsch-Chebyshev matches naive sin/cos to <1e-12 with Sx fewer transcendentals."""
    theta = rope_inv_freq(128)
    c_ref, s_ref, n_naive = trig_table_naive(S, theta)
    c_rc, s_rc, n_rc = trig_table_reinsch_chebyshev(S, theta)

    assert n_naive == 2 * S * 64
    assert n_rc == 128
    assert np.max(np.abs(c_rc - c_ref)) < 1e-12
    assert np.max(np.abs(s_rc - s_ref)) < 1e-12


def test_reinsch_beats_naive_chebyshev_near_small_theta():
    """Reinsch-Chebyshev eliminates small-angle catastrophic cancellation at S=4096."""
    theta = rope_inv_freq(128)
    c_ref, s_ref, _ = trig_table_naive(4096, theta)
    c_rc, s_rc, _ = trig_table_reinsch_chebyshev(4096, theta)
    c_nc, s_nc, _ = trig_table_chebyshev_naive(4096, theta)

    err_rc = max(np.max(np.abs(c_rc - c_ref)), np.max(np.abs(s_rc - s_ref)))
    err_nc = max(np.max(np.abs(c_nc - c_ref)), np.max(np.abs(s_nc - s_ref)))
    assert err_rc < 1e-12
    assert err_nc > 100.0 * err_rc  # >100x cancellation improvement


def test_relative_angle_folding_full_attention_parity():
    """Verify (R_m Q)(R_n K)^T == Q^T R_{n-m} K to <1e-12 using unrotated K."""
    rng = np.random.default_rng(42)
    theta = rope_inv_freq(128)
    Q = rng.standard_normal((64, 128))
    K = rng.standard_normal((64, 128))

    logits_naive, _ = attention_logits_naive_rope(Q, K, theta, pos_offset=0)
    c_rel, s_rel, _ = trig_table_reinsch_chebyshev(64, theta)
    logits_folded = attention_logits_relative_folded(Q, K, c_rel, s_rel)
    assert np.max(np.abs(logits_folded - logits_naive)) < 1e-12


def test_prefix_shift_invariance_zero_kv_rerotation():
    """Shifting absolute position offset by +1000 leaves relative-folded logits exact (<1e-12)."""
    rng = np.random.default_rng(7)
    theta = rope_inv_freq(128)
    Q = rng.standard_normal((64, 128))
    K = rng.standard_normal((64, 128))

    logits_shifted, _ = attention_logits_naive_rope(Q, K, theta, pos_offset=1000)
    c_rel, s_rel, _ = trig_table_reinsch_chebyshev(64, theta)
    logits_folded = attention_logits_relative_folded(Q, K, c_rel, s_rel)
    assert np.max(np.abs(logits_folded - logits_shifted)) < 1e-12


def test_decode_step_relative_folded_1k_context():
    """Verify single-query decode over 1024 unrotated cached keys matches naive RoPE to <1e-12."""
    rng = np.random.default_rng(99)
    S = 1024
    theta = rope_inv_freq(128)
    K_cache = rng.standard_normal((S, 128))
    q_m = rng.standard_normal((128,))

    c_ref, s_ref, _ = trig_table_naive(S, theta)
    dec_ref = apply_rope(K_cache, c_ref, s_ref) @ apply_rope(q_m, c_ref[S - 1], s_ref[S - 1])

    c_rc, s_rc, _ = trig_table_reinsch_chebyshev(S, theta)
    dec_folded, saved_flops = decode_step_relative_folded(q_m, S - 1, K_cache, c_rc, s_rc)
    assert np.max(np.abs(dec_folded - dec_ref)) < 1e-12
    assert saved_flops == 6 * S * 64


def test_fp32_unanchored_chebyshev_graveyard_drift():
    """Verify FP32 un-anchored textbook Chebyshev drifts > 0.1 at S=4096."""
    theta = rope_inv_freq(128)
    c_ref, s_ref, _ = trig_table_naive(4096, theta)
    c_fp32, s_fp32, _ = trig_table_chebyshev_naive(4096, theta, dtype=np.float32)
    drift = max(np.max(np.abs(c_fp32 - c_ref)), np.max(np.abs(s_fp32 - s_ref)))
    assert drift > 0.1
