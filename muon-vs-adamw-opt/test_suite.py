"""
test_suite.py — Unit tests verifying mathematical and numerical correctness of:
  1. IEEE-754 BF16 round-to-nearest-even simulator
  2. Remez minimax odd quintic equioscillation & Polar-Express convergence
  3. TransformerLM exact analytic gradients (central finite differences)
  4. Split QKV vs. Fused QKV forward & backward mathematical equivalence
  5. Blockwise int8 momentum quantization bounds & optimizer state accounting
  6. Schedule-Free eval_mode/train_mode parameter integrity
"""

from __future__ import annotations

import numpy as np
import pytest

from optimizers import (
    AdamW,
    LowRankMuon,
    Muon,
    SOAP,
    ScheduleFreeAdamW,
    dequantize_int8_blockwise,
    quantize_int8_blockwise,
)
from polar_poly import (
    eval_odd_poly,
    exact_polar_factor,
    get_schedule,
    newton_schulz_polar,
    solve_minimax_odd_quintic,
    to_bf16,
)
from transformer_lm import ModelConfig, TransformerLM, make_lm_dataset


def test_bf16_round_to_nearest_even():
    # 1.0 + 2^-8 is exactly halfway between 1.0 (even LSB=0) and 1.0 + 2^-7 (odd LSB=1)
    # RTNE must round down to 1.0
    x_even_tie = np.array([1.0 + 2.0**-8], dtype=np.float32)
    assert to_bf16(x_even_tie)[0] == np.float32(1.0)

    # 1.0 + 2^-7 + 2^-8 is halfway between odd (1.0 + 2^-7) and even (1.0 + 2^-6)
    # RTNE must round UP to 1.0 + 2^-6
    x_odd_tie = np.array([1.0 + 2.0**-7 + 2.0**-8], dtype=np.float32)
    assert to_bf16(x_odd_tie)[0] == np.float32(1.0 + 2.0**-6)

    # Low 16 bits must be zero
    rng = np.random.default_rng(0)
    arr = rng.standard_normal(1000).astype(np.float32)
    b = to_bf16(arr)
    assert np.all((b.view(np.uint32) & np.uint32(0xFFFF)) == 0)

    # NaN preserved
    nan_arr = np.array([np.nan], dtype=np.float32)
    assert np.isnan(to_bf16(nan_arr)[0])


def test_remez_minimax_equioscillation():
    l, u = 0.05, 1.0
    a, b, c, delta = solve_minimax_odd_quintic(l, u)
    grid = np.linspace(l, u, 5000)
    err = eval_odd_poly(grid, a, b, c) - 1.0
    # Endpoints must hit -delta and +delta
    assert abs(err[0] + delta) < 1e-4
    assert abs(err[-1] - delta) < 1e-4
    assert abs(np.max(np.abs(err)) - delta) < 1e-4


def test_polar_express_beats_jordan_well_conditioned():
    rng = np.random.default_rng(7)
    U, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    V, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    G = ((U * np.geomspace(1.0, 0.1, 64)) @ V.T).astype(np.float32)
    P = exact_polar_factor(G)

    X_j5 = newton_schulz_polar(G, get_schedule("jordan_5"))
    X_pe5 = newton_schulz_polar(G, get_schedule("polar_express_5"))
    err_j5 = np.linalg.norm(X_j5 - P)
    err_pe5 = np.linalg.norm(X_pe5 - P)
    assert err_pe5 < 0.05 * err_j5


def test_transformer_analytic_gradients():
    cfg = ModelConfig(vocab_size=12, seq_len=6, d_model=8, n_heads=2, n_layers=1, d_ff=16, split_qkv=True, seed=11)
    model = TransformerLM(cfg)
    rng = np.random.default_rng(12)
    idx = rng.integers(0, cfg.vocab_size, size=(2, cfg.seq_len), dtype=np.int32)
    tgt = rng.integers(0, cfg.vocab_size, size=(2, cfg.seq_len), dtype=np.int32)

    _, grads = model.forward_backward(idx, tgt, compute_grads=True)
    eps = 1e-3
    for name, p in model.params.items():
        # Check 4 random entries per parameter tensor
        flat = p.reshape(-1)
        g_flat = grads[name].reshape(-1)
        check_idx = rng.choice(flat.size, size=min(4, flat.size), replace=False)
        for ci in check_idx:
            orig = flat[ci]
            flat[ci] = orig + eps
            lp, _ = model.forward_backward(idx, tgt, compute_grads=False)
            flat[ci] = orig - eps
            lm, _ = model.forward_backward(idx, tgt, compute_grads=False)
            flat[ci] = orig
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = float(g_flat[ci])
            assert abs(num_g - ana_g) < 3e-3 + 2e-2 * abs(ana_g), (
                f"Grad mismatch in {name}[{ci}]: analytic={ana_g:.6f}, numeric={num_g:.6f}"
            )


def test_split_vs_fused_qkv_equivalence():
    cfg_split = ModelConfig(vocab_size=16, seq_len=8, d_model=16, n_heads=2, n_layers=2, d_ff=32, split_qkv=True, seed=99)
    cfg_fused = ModelConfig(vocab_size=16, seq_len=8, d_model=16, n_heads=2, n_layers=2, d_ff=32, split_qkv=False, seed=99)
    m_split = TransformerLM(cfg_split)
    m_fused = TransformerLM(cfg_fused)

    rng = np.random.default_rng(5)
    idx = rng.integers(0, 16, size=(4, 8), dtype=np.int32)
    tgt = rng.integers(0, 16, size=(4, 8), dtype=np.int32)

    loss_s, gs = m_split.forward_backward(idx, tgt)
    loss_f, gf = m_fused.forward_backward(idx, tgt)
    assert abs(loss_s - loss_f) < 1e-6

    for l in range(2):
        g_cat = np.concatenate([gs[f"l{l}.W_q"], gs[f"l{l}.W_k"], gs[f"l{l}.W_v"]], axis=0)
        assert np.allclose(g_cat, gf[f"l{l}.W_qkv"], atol=1e-5)


def test_int8_quantizer_and_optimizer_memory_ordering():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((64, 256)).astype(np.float32)
    q, sc, sh = quantize_int8_blockwise(x, block_size=64)
    x_hat = dequantize_int8_blockwise(q, sc, sh)
    rel_err = np.linalg.norm(x - x_hat) / np.linalg.norm(x)
    assert rel_err < 0.015

    cfg = ModelConfig(vocab_size=32, seq_len=16, d_model=32, n_heads=2, n_layers=1, d_ff=128, split_qkv=True)
    m = TransformerLM(cfg)
    b_adam = AdamW(m.params).state_bytes()
    b_muon_fp32 = Muon(m.params, m.is_2d_hidden, momentum_dtype="fp32").state_bytes()
    b_muon_bf16 = Muon(m.params, m.is_2d_hidden, momentum_dtype="bf16").state_bytes()
    b_muon_i8 = Muon(m.params, m.is_2d_hidden, momentum_dtype="int8_block64").state_bytes()
    b_soap = SOAP(m.params, m.is_2d_hidden, one_sided=False).state_bytes()
    b_soap_1s = SOAP(m.params, m.is_2d_hidden, one_sided=True).state_bytes()
    b_lr_muon = LowRankMuon(m.params, m.is_2d_hidden, rank_ratio=0.25).state_bytes()

    assert b_muon_i8 < b_muon_bf16 < b_muon_fp32 < b_adam < b_soap_1s < b_soap
    assert b_lr_muon < b_muon_fp32


def test_schedule_free_eval_train_toggle():
    cfg = ModelConfig(vocab_size=64, seq_len=16, d_model=16, n_heads=2, n_layers=1, d_ff=32)
    m = TransformerLM(cfg)
    opt = ScheduleFreeAdamW(m.params, lr=1e-2, warmup_steps=5)
    X, Y = make_lm_dataset(8, seq_len=16, vocab_size=64, seed=1)
    for _ in range(5):
        _, g = m.forward_backward(X, Y)
        opt.step(g)
    y_snap = m.params["l0.W_q"].copy()
    opt.eval_mode()
    x_snap = m.params["l0.W_q"].copy()
    assert not np.allclose(y_snap, x_snap)
    opt.train_mode()
    assert np.allclose(m.params["l0.W_q"], y_snap, atol=1e-6)
