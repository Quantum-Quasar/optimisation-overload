"""Unit, numerical-parity, and falsification tests for `soap-ddt24-codesign`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from optimizers import (
    bf16_coupled_newton_masked_falsification,
    offdiag_drift_direct,
    offdiag_drift_fast,
    run_optimization,
    transport_soap_variance,
)
from roofline_70b import B200_SXM, H100_SXM5, LLAMA_70B, analyze_horizon
from t24_masks import (
    TRANSPOSABLE_24_PATTERNS_U8,
    exact_transposable_24_mask,
    hysteresis_transposable_24_mask,
    test_rotated_basis_destroys_t24 as check_rotated_basis_destroys_t24,
    verify_t24_hardware_validity,
)
from workloads import (
    IllConditionedMLP,
    IllConditionedQuadratic,
    IllConditionedTransformerBlock,
)


def test_t24_pattern_enumeration_and_uniformity():
    assert TRANSPOSABLE_24_PATTERNS_U8.shape == (90, 16)
    # Every cell in 4x4 appears in exactly 45 of 90 patterns
    col_counts = TRANSPOSABLE_24_PATTERNS_U8.sum(axis=0)
    assert np.all(col_counts == 45)


def test_exact_and_hysteresis_t24_hardware_validity():
    rng = np.random.default_rng(12)
    W = rng.standard_normal((32, 32))
    mask, pat = exact_transposable_24_mask(W)
    v = verify_t24_hardware_validity(mask * W)
    assert v["valid"] and v["exact_t24"]
    assert v["valid_block_frac"] == 1.0

    # Small perturbation should not flip under hysteresis tau=0.25
    W2 = W + 1e-3 * rng.standard_normal((32, 32))
    mask2, pat2 = hysteresis_transposable_24_mask(W2 * W2, pat, tau=0.25)
    assert verify_t24_hardware_validity(mask2)["valid"]
    assert np.mean(mask != mask2) < 0.05


def test_offdiag_drift_exact_parity():
    rng = np.random.default_rng(7)
    for d in (16, 32, 64):
        A = rng.standard_normal((d, d))
        C = A @ A.T
        err = abs(offdiag_drift_fast(C) - offdiag_drift_direct(C))
        assert err < 1e-14


def test_doubly_stochastic_variance_transport_conservation():
    rng = np.random.default_rng(19)
    QL1, _ = np.linalg.qr(rng.standard_normal((24, 24)))
    QR1, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    QL2, _ = np.linalg.qr(rng.standard_normal((24, 24)))
    QR2, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    v = np.abs(rng.standard_normal((24, 16))) + 1e-5
    v_new = transport_soap_variance(v, QL1, QR1, QL2, QR2)
    assert np.all(v_new >= 0.0)
    assert np.isclose(np.sum(v_new), np.sum(v), rtol=1e-12, atol=1e-12)


def test_rotated_basis_destroys_physical_t24():
    res = check_rotated_basis_destroys_t24(seed=42, dim=32)
    assert res["rotated_basis_valid_frac"] == 1.0
    assert res["physical_after_unrotate_valid_frac"] == 0.0
    assert res["standard_coord_valid_frac"] == 1.0


def test_bf16_coupled_newton_masked_diverges_high_kappa():
    rows = {int(round(r["kappa"])): r for r in bf16_coupled_newton_masked_falsification()}
    assert rows[10000]["bf16_diverged"]
    assert rows[100000]["bf16_diverged"]
    assert rows[10000]["fp32_rel_err"] < 1e-4
    assert rows[100000]["fp32_rel_err"] < 1e-3


def test_sparsity_aware_adasoap_beats_baselines_on_quad_and_mlp():
    quad = IllConditionedQuadratic(dim=32, kappa=1e5, seed=101, shift_step=40)
    r_ours = run_optimization(quad, "sparsity_aware_adasoap_t24", steps=200, lr=1.8e-2)
    r_adamw = run_optimization(quad, "adamw_t24", steps=200, lr=2.0e-2)
    r_naive = run_optimization(quad, "naive_soap_t24", steps=200, lr=1.8e-2)
    r_stale = run_optimization(quad, "stale_soap_t24", steps=200, lr=1.8e-2)

    assert r_ours["valid_t24_step_frac"] == 1.0
    assert r_ours["late_flip_rate"] == 0.0
    assert r_ours["final_loss"] < r_adamw["final_loss"]
    assert r_ours["final_loss"] < r_stale["final_loss"]
    assert r_ours["final_loss"] < r_naive["final_loss"] * 0.1
    assert r_ours["mean_flip_rate"] < r_naive["mean_flip_rate"] * 0.1


def test_transformer_workload_and_determinism():
    tf = IllConditionedTransformerBlock(kappa=1e3, batch=8, seq=12, d=24, seed=303)
    r1 = run_optimization(tf, "sparsity_aware_adasoap_t24", steps=60, lr=1.2e-2)
    r2 = run_optimization(tf, "sparsity_aware_adasoap_t24", steps=60, lr=1.2e-2)
    assert r1["final_loss"] == r2["final_loss"]
    assert r1["total_eigh_refreshes"] == r2["total_eigh_refreshes"]
    assert r1["valid_t24_step_frac"] == 1.0


def test_70b_roofline_h100_and_b200():
    h100 = analyze_horizon(LLAMA_70B, H100_SXM5, tokens_per_step=4_194_304, n_gpus=64)
    b200 = analyze_horizon(LLAMA_70B, B200_SXM, tokens_per_step=4_194_304, n_gpus=64)
    assert h100["memory_gb"]["kronecker_mem_reduction_x"] > 18.0
    assert h100["eigh_compute"]["eigh_flop_reduction_x"] > 440.0
    assert h100["step_wallclock_s"]["hw_speedup_codesign_vs_dense"] > 1.25
    assert b200["step_wallclock_s"]["hw_speedup_codesign_vs_dense"] > 1.25
    assert h100["composition"]["net_ttq_speedup_vs_adamw_dense"] > 2.50
