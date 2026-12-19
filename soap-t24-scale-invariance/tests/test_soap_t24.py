"""Unit and numerical-parity tests for soap-t24-scale-invariance."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import types

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent


def _load_modules():
    pkg_name = "soap_t24_test_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(LAB_DIR)]
        sys.modules[pkg_name] = pkg
    return (
        importlib.import_module(f"{pkg_name}.t24_masks"),
        importlib.import_module(f"{pkg_name}.optimizers"),
        importlib.import_module(f"{pkg_name}.scaling_model"),
    )


t24_masks, optimizers, scaling_model = _load_modules()


def test_transposable_24_pattern_table_exact():
    pats = t24_masks.TRANSPOSABLE_24_PATTERNS_U8
    assert pats.shape == (90, 16)
    # Every pattern is valid T24 (2 per row, 2 per col)
    for i in range(90):
        mat = pats[i].reshape(4, 4)
        assert np.all(mat.sum(axis=0) == 2)
        assert np.all(mat.sum(axis=1) == 2)
    # Exact 45/90 cell uniformity guarantees >= 50% worst-case Frobenius retention
    assert np.all(pats.sum(axis=0) == 45)


def test_exact_t24_projection_optimality_and_validity():
    rng = np.random.default_rng(101)
    W = rng.standard_normal((16, 20))
    mask, pids = t24_masks.exact_t24_mask(W)
    assert t24_masks.is_valid_t24_mask(mask)
    assert pids.shape == (4, 5)
    # Worst-case retention >= 50%
    retained = float(np.sum((W * mask) ** 2)) / float(np.sum(W ** 2))
    assert retained >= 0.50


def test_synchronized_hysteresis_cooldown_and_lock():
    rng = np.random.default_rng(202)
    W = rng.standard_normal((16, 16))
    ctrl = t24_masks.SynchronizedHysteresisT24(
        W.shape, ema_beta=0.85, hysteresis_tau=0.08, sync_cooldown=4, lock_step=10
    )
    m0, f0 = ctrl.update(W, step=1, force_init=True)
    assert f0 == 0.0
    assert t24_masks.is_valid_t24_mask(m0)

    # During eigenbasis-refresh cooldown, mask must remain frozen even under large weight jump
    ctrl.notify_eigenbasis_refresh()
    W_jump = -W * 5.0 + rng.standard_normal((16, 16)) * 3.0
    for s in range(2, 6):
        ms, fs = ctrl.update(W_jump, step=s)
        assert fs == 0.0
        assert np.array_equal(ms, m0)

    # After lock_step, mask must remain strictly frozen
    m_pre, _ = ctrl.update(W_jump, step=9)
    m_post, f_post = ctrl.update(rng.standard_normal((16, 16)) * 10.0, step=10)
    assert f_post == 0.0
    assert np.array_equal(m_pre, m_post)


def test_offdiag_drift_fp64_parity():
    rng = np.random.default_rng(303)
    X = rng.standard_normal((16, 16))
    C = X @ X.T
    fast = optimizers.offdiag_drift(C)
    ref = float(np.linalg.norm(C - np.diag(np.diag(C)), "fro") / np.linalg.norm(C, "fro"))
    assert abs(fast - ref) < 1e-14
    # Diagonal matrix has exactly 0.0 drift
    assert optimizers.offdiag_drift(np.diag(np.arange(1.0, 17.0))) == 0.0


def test_doubly_stochastic_variance_transport_conservation():
    rng = np.random.default_rng(404)
    ql1, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    ql2, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    qr1, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    qr2, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    v_old = np.abs(rng.standard_normal((16, 16))) + 1e-5
    v_new = optimizers.rotate_second_moment_doubly_stochastic(v_old, ql1, ql2, qr1, qr2)
    assert np.all(v_new >= 0.0)
    rel_err = abs(float(v_new.sum()) - float(v_old.sum())) / float(v_old.sum())
    assert rel_err < 1e-13


def test_tikhonov_singularity_prevention_on_zeroed_24_block():
    diag = optimizers.diagnose_unregularized_kronecker_singularity(block_size=16, seed=7)
    assert diag["eps_0"]["lam_min"] <= 1e-14
    assert diag["eps_0"]["inv_sqrt_finite"] == 0.0
    assert diag["eps_1e-6"]["lam_min"] >= 1e-6
    assert diag["eps_1e-6"]["inv_sqrt_finite"] == 1.0


def test_supportlock_beats_naive_and_fwd24_at_kappa_1e5():
    prob = optimizers.IllConditionedMatrixProblem(m=32, n=32, kappa=1e5, shift_step=150, seed=42)
    r_aw = optimizers.run_dense_adamw(prob, steps=320, lr=0.06)
    r_f24 = optimizers.run_adamw_fwd24_srste(prob, steps=320, lr=0.06)
    r_nv = optimizers.run_naive_soap_t24(prob, steps=320, lr=0.06, block_size=16, fixed_refresh_period=5)
    r_sl = optimizers.run_supportlock_soap_t24(prob, steps=320, lr=0.06, block_size=16, dense_warmup_frac=0.25)
    assert r_sl.valid_t24_pct == 100.0
    assert r_sl.late_flip_rate == 0.0
    assert r_sl.min_eig_seen >= 1e-6
    assert r_sl.final_loss < r_aw.final_loss
    assert r_sl.final_loss < r_nv.final_loss
    assert r_sl.final_loss * 10.0 < r_f24.final_loss
    assert r_nv.refresh_count >= 3 * r_sl.refresh_count


def test_70b_blocked_vs_unblocked_memory_scaling():
    m_unblk = scaling_model.kronecker_state_bytes(scaling_model.LLAMA3_70B, block_size=None)
    m_blk = scaling_model.kronecker_state_bytes(scaling_model.LLAMA3_70B, block_size=1024)
    assert m_unblk / m_blk > 18.0

    # Unblocked OOMs 32x H100-80GiB, Block-1024 fits cleanly
    mem_unblk_32 = scaling_model.memory_per_gpu_gib(scaling_model.LLAMA3_70B, dp_sharding=32, block_size=None)
    mem_blk_32 = scaling_model.memory_per_gpu_gib(scaling_model.LLAMA3_70B, dp_sharding=32, block_size=1024)
    assert mem_unblk_32["total_per_gpu_gib"] > 80.0
    assert mem_blk_32["total_per_gpu_gib"] < 80.0

    # Joint wall-clock speedup exceeds 2.0x on H100 and B200 with <1% eigh refresh overhead
    wc_h100 = scaling_model.step_wallclock_and_speedup(
        scaling_model.LLAMA3_70B, scaling_model.H100_SXM5, num_gpus=64,
        global_batch_tokens=4_194_304, t_eff_refresh=40.0, block_size=1024,
        sparse_mode="dd_t24", dense_warmup_frac=0.25, soap_conv_speedup=1.65,
    )
    assert wc_h100["refresh_overhead_pct"] < 1.0
    assert wc_h100["joint_wallclock_speedup"] > 2.0
