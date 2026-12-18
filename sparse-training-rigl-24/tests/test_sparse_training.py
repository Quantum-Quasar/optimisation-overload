"""Unit and numerical-parity tests for `sparse-training-rigl-24`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from masks import (
    TRANSPOSABLE_24_PATTERNS_U8,
    exact_transposable_24_mask,
    frobenius_retention,
    greedy_transposable_24_mask,
    hysteresis_transposable_24_mask,
    is_valid_row_24,
    is_valid_transposable_24,
    pack_24_metadata,
    random_unstructured_mask,
    rigl_update_mask,
    row_24_mask,
    unpack_24_metadata,
)
from roofline import (
    B200_SXM,
    H100_SXM5,
    ideal_amdahl_3gemm_speedup,
    training_step_roofline,
    unstructured_rigl_crossover_sparsity,
)
from trainers import (
    forward_backward,
    init_block_weights,
    make_synthetic_dataset,
    run_training_regime,
)


def test_transposable_pattern_enumeration_exact_90_and_uniform_45():
    assert TRANSPOSABLE_24_PATTERNS_U8.shape == (90, 16)
    # Every pattern must be a valid 4x4 transposable 2:4 mask AND its transpose must also be valid
    for i in range(90):
        mat = TRANSPOSABLE_24_PATTERNS_U8[i].reshape(4, 4)
        assert is_valid_transposable_24(mat)
        assert is_valid_transposable_24(mat.T)
    # Every cell (r, c) appears in exactly 45 of 90 patterns -> >= 50% Frobenius retention lower bound
    col_counts = TRANSPOSABLE_24_PATTERNS_U8.sum(axis=0)
    assert np.all(col_counts == 45)


def test_pack_unpack_24_metadata_bit_exact():
    rng = np.random.default_rng(11)
    W = rng.normal(0.0, 2.0, (64, 128)).astype(np.float16)
    mask = exact_transposable_24_mask(W.astype(np.float64))
    assert is_valid_row_24(mask)
    assert is_valid_transposable_24(mask)
    assert is_valid_transposable_24(mask.T)

    vals, meta = pack_24_metadata(W, mask)
    W_rec, mask_rec = unpack_24_metadata(vals, meta, W.shape)
    W_exp = np.where(mask == 1, W, np.float16(0.0))
    assert np.array_equal(W_rec.view(np.uint16), W_exp.view(np.uint16))
    assert np.array_equal(mask_rec, mask)
    assert (vals.nbytes + meta.nbytes) * 16 == W.nbytes * 9
    assert (vals.nbytes + meta.nbytes) * 8 == vals.nbytes * 9


def test_exact_t24_global_optimality_and_50pct_lower_bound():
    rng = np.random.default_rng(77)
    W = rng.normal(0.0, 1.0, (32, 32))
    m_exact = exact_transposable_24_mask(W, metric="l2")
    assert is_valid_transposable_24(m_exact)
    assert frobenius_retention(W, m_exact) >= 0.50

    # Verify global optimality on every 4x4 block by brute-force checking all 90 patterns
    for bi in range(8):
        for bj in range(8):
            blk = W[4 * bi : 4 * bi + 4, 4 * bj : 4 * bj + 4]
            chosen = m_exact[4 * bi : 4 * bi + 4, 4 * bj : 4 * bj + 4]
            chosen_score = float(np.sum((blk * chosen) ** 2))
            for p in range(90):
                cand = TRANSPOSABLE_24_PATTERNS_U8[p].reshape(4, 4)
                cand_score = float(np.sum((blk * cand) ** 2))
                assert chosen_score + 1e-12 >= cand_score


def test_greedy_deadlock_and_suboptimality_counterexamples():
    W_deadlock = np.array(
        [
            [10.0, 9.0, 1.0, 1.0],
            [8.0, 1.0, 7.0, 1.0],
            [1.0, 6.0, 5.0, 1.0],
            [1.0, 1.0, 1.0, 4.0],
        ],
        dtype=np.float64,
    )
    m_ex = exact_transposable_24_mask(W_deadlock)
    m_gr, dead = greedy_transposable_24_mask(W_deadlock)
    assert is_valid_transposable_24(m_ex) and int(m_ex.sum()) == 8
    assert not is_valid_transposable_24(m_gr) and int(m_gr.sum()) == 7 and dead == 1

    W_subopt = np.array(
        [
            [4.0, 6.0, 0.0, 6.0],
            [1.0, 1.0, 8.0, 2.0],
            [9.0, 0.0, 9.0, 9.0],
            [1.0, 0.0, 8.0, 3.0],
        ],
        dtype=np.float64,
    )
    m_ex2 = exact_transposable_24_mask(W_subopt)
    m_gr2, dead2 = greedy_transposable_24_mask(W_subopt)
    assert dead2 == 0 and is_valid_transposable_24(m_gr2)
    assert frobenius_retention(W_subopt, m_ex2) > frobenius_retention(W_subopt, m_gr2) + 0.10


def test_hysteresis_suppresses_small_perturbations():
    rng = np.random.default_rng(5)
    S = rng.uniform(0.5, 2.0, (16, 16))
    m0, p0 = hysteresis_transposable_24_mask(S, None, hysteresis_tau=0.05)
    assert is_valid_transposable_24(m0)
    # Perturb by 0.5% -> hysteresis tau=5% must suppress all flips
    S_noisy = S * (1.0 + rng.uniform(-0.005, 0.005, S.shape))
    m1, p1 = hysteresis_transposable_24_mask(S_noisy, p0, hysteresis_tau=0.05)
    assert np.array_equal(m0, m1)
    assert np.array_equal(p0, p1)


def test_rigl_update_preserves_exact_sparsity():
    rng = np.random.default_rng(31)
    W = rng.normal(0.0, 1.0, (32, 32))
    grad = rng.normal(0.0, 1.0, (32, 32))
    for sp in (0.50, 0.75, 0.90):
        m0 = random_unstructured_mask(W.shape, sp, rng)
        m1 = rigl_update_mask(W * m0, grad, m0, drop_fraction=0.25)
        assert int(m1.sum()) == int(m0.sum())
        assert not np.array_equal(m0, m1)


def test_attention_mlp_backward_finite_difference_parity():
    """Verify exact analytical gradients in forward_backward against central finite differences."""
    rng = np.random.default_rng(101)
    X = rng.normal(0.0, 0.5, (2, 4, 8))
    Y = rng.normal(0.0, 0.5, (2, 4, 8))
    w = init_block_weights(8, 16, rng).as_dict()
    _, grads = forward_backward(X, Y, w, use_bf16=False)

    eps = 1e-6
    for name in ("wq", "wk", "wv", "wo", "w1", "w2"):
        for r, c in ((0, 0), (1, 3)):
            w[name][r, c] += eps
            lp, _ = forward_backward(X, Y, w, use_bf16=False)
            w[name][r, c] -= 2 * eps
            lm, _ = forward_backward(X, Y, w, use_bf16=False)
            w[name][r, c] += eps
            num_grad = (lp - lm) / (2 * eps)
            assert abs(num_grad - grads[name][r, c]) < 1e-7, (
                f"Grad mismatch in {name}[{r},{c}]: num={num_grad}, ana={grads[name][r, c]}"
            )


def test_amdahl_and_roofline_bounds():
    assert pytest.approx(ideal_amdahl_3gemm_speedup(1), rel=1e-12) == 6.0 / 5.0
    assert pytest.approx(ideal_amdahl_3gemm_speedup(2), rel=1e-12) == 3.0 / 2.0
    assert pytest.approx(ideal_amdahl_3gemm_speedup(3), rel=1e-12) == 2.0

    for gpu in (H100_SXM5, B200_SXM):
        res = training_step_roofline(4096, 4096, 4096, gpu)
        assert res["fwd_only_24_srste"]["speedup"] < 1.15
        assert res["exact_t24_hyst_ste"]["speedup"] > res["transposable_24_naive"]["speedup"]
        assert res["exact_t24_hyst_ste"]["speedup"] < 1.50
        assert res["rigl_unstructured_50"]["speedup"] < 0.25
        assert res["rigl_unstructured_75"]["speedup"] < 0.35
        assert res["rigl_unstructured_90"]["speedup"] < 0.75
        s_star = unstructured_rigl_crossover_sparsity(4096, 4096, 4096, gpu)
        assert s_star > 0.90


def test_short_training_exact_t24_hyst_beats_undamped():
    X_tr, Y_tr, X_val, Y_val = make_synthetic_dataset(64, 32, 6, 16, 32, seed=42)
    init_w = init_block_weights(16, 32, np.random.default_rng(99))
    r_undamped = run_training_regime(
        "exact_t24_undamped", X_tr, Y_tr, X_val, Y_val, init_w, steps=240, batch_size=16, seed=7
    )
    r_hyst = run_training_regime(
        "exact_t24_hyst_ste", X_tr, Y_tr, X_val, Y_val, init_w, steps=240, batch_size=16, seed=7
    )
    assert r_hyst["t24_valid_step_ratio"] == 1.0
    assert r_hyst["mean_mask_flip_rate"] < r_undamped["mean_mask_flip_rate"] / 5.0
    assert r_hyst["val_loss"] < r_undamped["val_loss"]
