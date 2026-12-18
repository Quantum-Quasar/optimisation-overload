"""Unit & Numerical-Parity Tests for `test-time-training-ttt-layers`."""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from models import (
    compute_spectral_gated_eta,
    gelu,
    gelu_grad,
    layer_norm,
    layer_norm_vjp,
    ttt_linear_dual_chunk,
    ttt_linear_forward,
    ttt_linear_primal_chunk,
    ttt_mlp_dual_chunk,
    ttt_mlp_forward,
    ttt_mlp_primal_chunk,
)
from roofline import (
    B200_SXM,
    H100_SXM5,
    LayerConfig,
    decode_step_roofline,
    state_memory_crossover_L,
    ttt_prefill_roofline,
)
from benchmarks import (
    run_mqar_capacity_suite,
    run_outlier_and_stability_suite,
    run_overwrite_staleness_suite,
    run_parity_suite,
)


def test_gelu_and_layernorm_finite_diff_gradients():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((8, 16))
    eps = 1e-6

    # GELU derivative check
    g_analytic = gelu_grad(x)
    g_num = (gelu(x + eps) - gelu(x - eps)) / (2.0 * eps)
    assert np.max(np.abs(g_analytic - g_num)) < 1e-8

    # LayerNorm VJP check
    dy = rng.standard_normal((8, 16))
    dx_analytic = layer_norm_vjp(x, dy)
    dx_num = np.zeros_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            xp = x.copy()
            xm = x.copy()
            xp[i, j] += eps
            xm[i, j] -= eps
            dx_num[i, j] = np.sum((layer_norm(xp) - layer_norm(xm)) * dy) / (2.0 * eps)
    assert np.max(np.abs(dx_analytic - dx_num)) < 1e-7


@pytest.mark.parametrize("b", [1, 16, 64, 256])
def test_dualchunk_ttt_linear_exact_fp64_parity(b: int):
    rng = np.random.default_rng(100 + b)
    d = 16
    Q = rng.standard_normal((b, d)) * 0.25
    K = rng.standard_normal((b, d)) * 0.25
    V = rng.standard_normal((b, d)) * 0.25
    W0 = rng.standard_normal((d, d)) * 0.1
    eta = rng.uniform(0.05, 0.5, size=b)

    yp, wp = ttt_linear_primal_chunk(Q, K, V, W0, eta, use_ln_residual=True)
    yd, wd = ttt_linear_dual_chunk(Q, K, V, W0, eta, use_ln_residual=True)
    assert np.max(np.abs(yp - yd)) < 1e-13
    assert np.max(np.abs(wp - wd)) < 1e-13


@pytest.mark.parametrize("b", [1, 16, 64, 256])
def test_dualchunk_ttt_mlp_exact_fp64_parity(b: int):
    rng = np.random.default_rng(200 + b)
    d, dm = 16, 64
    Q = rng.standard_normal((b, d)) * 0.25
    K = rng.standard_normal((b, d)) * 0.25
    V = rng.standard_normal((b, d)) * 0.25
    W1_0 = rng.standard_normal((dm, d)) * (1.0 / np.sqrt(d))
    W2_0 = rng.standard_normal((d, dm)) * (1.0 / np.sqrt(dm))
    eta1 = rng.uniform(0.05, 0.4, size=b)
    eta2 = rng.uniform(0.05, 0.4, size=b)

    yp, w1p, w2p = ttt_mlp_primal_chunk(Q, K, V, W1_0, W2_0, eta1, eta2, use_ln_residual=True)
    yd, w1d, w2d = ttt_mlp_dual_chunk(Q, K, V, W1_0, W2_0, eta1, eta2, use_ln_residual=True)
    assert np.max(np.abs(yp - yd)) < 1e-13
    assert np.max(np.abs(w1p - w1d)) < 1e-13
    assert np.max(np.abs(w2p - w2d)) < 1e-13


def test_spectral_gate_contraction_on_extreme_outliers():
    rng = np.random.default_rng(303)
    b, d = 32, 16
    K = rng.standard_normal((b, d))
    # Inject extreme +-50 sigma outlier keys
    K[0] *= 50.0
    K[15] *= -100.0
    eta_base = np.full(b, 1.5, dtype=np.float64)
    eta_gated = compute_spectral_gated_eta(K, eta_base, rho_max=1.6)

    # Check every per-token product eta_i * ||k_i||^2 < 2.0
    knorm2 = np.sum(K * K, axis=-1)
    assert np.all(eta_gated * knorm2 < 2.0)

    # Check chunk Gram matrix largest eigenvalue <= 1.6 + 1e-12
    G = (K.T * eta_gated[None, :]) @ K
    lam_max = float(np.max(np.linalg.eigvalsh(G)))
    assert lam_max <= 1.6 + 1e-12


def test_parity_suite_all_below_1e13():
    res = run_parity_suite()
    assert res["max_parity_err"] < 1e-13


def test_mqar_nonlinear_capacity_advantage_past_d():
    with np.errstate(over="ignore", invalid="ignore"):
        mqar = run_mqar_capacity_suite(n_trials=4)
    assert mqar["dualchunk_ttt_mlp_b64"]["M32"] > mqar["mamba2_ssd"]["M32"] + 0.30
    assert mqar["dualchunk_ttt_mlp_b64"]["M32"] > mqar["gated_deltanet"]["M32"] + 0.35


def test_overwrite_staleness_falsification():
    ov = run_overwrite_staleness_suite(n_trials=4)
    assert ov["ttt_linear_b16"] == 1.0
    assert ov["ttt_mlp_b16"] == 1.0
    assert ov["ttt_linear_b256"] < 0.20
    assert ov["ttt_mlp_b256"] < 0.20


def test_outlier_blowup_and_spectralgate_recovery():
    with np.errstate(over="ignore", invalid="ignore"):
        stab = run_outlier_and_stability_suite()
    assert stab["outlier_unclipped_ttt_linear_acc"] == 0.0
    assert stab["outlier_unclipped_ttt_mlp_acc"] == 0.0
    assert stab["outlier_spectralgate_ttt_linear_acc"] == 1.0
    assert stab["outlier_spectralgate_ttt_mlp_acc"] == 1.0


def test_roofline_crossovers_and_ai_monotonicity():
    cfg = LayerConfig()
    co = state_memory_crossover_L(cfg)
    assert co["ttt_linear_vs_mla_L_star"] == 911
    assert co["ttt_mlp_vs_mla_L_star"] == 7282

    for gpu in (H100_SXM5, B200_SXM):
        ais = [
            ttt_prefill_roofline("ttt_mlp", 65536, b, gpu, cfg=cfg)["ai_flops_per_byte"]
            for b in (1, 16, 64, 256)
        ]
        assert ais == sorted(ais) and len(set(ais)) == 4
        assert ttt_prefill_roofline("ttt_mlp", 65536, 1, gpu, cfg=cfg)["mfu"] < 0.01

        dec_mla = decode_step_roofline("mla", 262144, gpu, cfg=cfg)
        dec_mlp = decode_step_roofline("ttt_mlp", 262144, gpu, cfg=cfg)
        assert abs(dec_mla["model_step_ms"] / dec_mlp["model_step_ms"] - 18.0) < 1e-9
