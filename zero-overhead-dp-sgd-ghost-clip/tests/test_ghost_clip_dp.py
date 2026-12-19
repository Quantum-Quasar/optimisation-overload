"""Unit and numerical-parity tests for `zero-overhead-dp-sgd-ghost-clip/`."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("dp_sgd_ghost_clip_simulator", LAB_DIR / "simulator.py")
assert _SPEC is not None and _SPEC.loader is not None
_SIM = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _SIM
_SPEC.loader.exec_module(_SIM)

compute_exact_subsampled_rdp_epsilon = _SIM.compute_exact_subsampled_rdp_epsilon
compute_naive_strong_composition_epsilon = _SIM.compute_naive_strong_composition_epsilon
fused_ghost_clip_step = _SIM.fused_ghost_clip_step
lora_persample_reference = _SIM.lora_persample_reference
microbatch_lora_ghost_dp = _SIM.microbatch_lora_ghost_dp
naive_persample_dpsgd_step = _SIM.naive_persample_dpsgd_step
rdp_subsampled_gaussian_int_order = _SIM.rdp_subsampled_gaussian_int_order
solve_sigma_for_target_epsilon = _SIM.solve_sigma_for_target_epsilon
transformer_layer_dp_memory_gb = _SIM.transformer_layer_dp_memory_gb


@pytest.mark.parametrize("T,d_in,d_out", [(1, 32, 16), (4, 32, 24), (16, 16, 16), (24, 16, 12)])
def test_fused_ghost_clip_exact_fp64_parity(T: int, d_in: int, d_out: int) -> None:
    rng = np.random.default_rng(100 + T)
    B = 12
    xs = [rng.normal(size=(B, T, d_in)), rng.normal(size=(B, T, d_out))]
    us = [rng.normal(size=(B, T, d_out)), rng.normal(size=(B, T, 8))]

    g_ref, n_ref, _ = naive_persample_dpsgd_step(xs, us, 1.5, 0.8, np.random.default_rng(999))
    g_opt, n_opt, _, _ = fused_ghost_clip_step(xs, us, 1.5, 0.8, np.random.default_rng(999), adaptive=True)

    assert np.max(np.abs(n_ref - n_opt)) < 1e-12
    for a, b in zip(g_ref, g_opt):
        assert np.max(np.abs(a - b)) < 1e-12


def test_fused_ghost_clip_adaptive_crossover_selection() -> None:
    rng = np.random.default_rng(42)
    xs = [rng.normal(size=(4, 4, 32)), rng.normal(size=(4, 20, 16))]
    us = [rng.normal(size=(4, 4, 32)), rng.normal(size=(4, 20, 16))]
    _, _, _, modes = fused_ghost_clip_step(xs, us, 1.0, 0.0, np.random.default_rng(7), adaptive=True)
    assert modes == ["ghost_gram", "direct_crossover"]


@pytest.mark.parametrize("microbatch_size", [1, 2, 4, 8, 16])
def test_microbatch_lora_zero_drift_invariance(microbatch_size: int) -> None:
    rng = np.random.default_rng(2026)
    B, T, d, r = 16, 10, 32, 4
    X = rng.normal(size=(B, T, d))
    U = rng.normal(size=(B, T, d))
    A = rng.normal(scale=0.1, size=(r, d))
    Bmat = rng.normal(scale=0.1, size=(d, r))

    gA_ref, gB_ref, n_ref, _ = lora_persample_reference(X, U, A, Bmat, 2.0, 1.0, 1.2, np.random.default_rng(55))
    gA_m, gB_m, n_m, _, _ = microbatch_lora_ghost_dp(
        X, U, A, Bmat, 2.0, 1.0, 1.2, microbatch_size, np.random.default_rng(55), adaptive=True
    )
    assert np.max(np.abs(n_ref - n_m)) < 1e-12
    assert np.max(np.abs(gA_ref - gA_m)) < 1e-12
    assert np.max(np.abs(gB_ref - gB_m)) < 1e-12


def test_f2_unbounded_ghost_regime_inversion() -> None:
    mem = transformer_layer_dp_memory_gb(
        B=64, T=2048, d_model=4096, num_layers=32, projections_per_layer=4,
        lora_rank=16, microbatch_size=4, bytes_per_elem=4
    )
    assert mem["f2_unbounded_ghost_gb"] == pytest.approx(2.0, rel=1e-12)
    assert mem["algo2_vs_f2_reduction_x"] == pytest.approx(1024.0, rel=1e-12)


def test_f3_per_microbatch_noise_variance_blowup() -> None:
    B, m = 32, 2  # K = 16
    X = np.zeros((B, 4, 8))
    U = np.zeros((B, 4, 8))
    A = np.zeros((2, 8))
    Bmat = np.zeros((8, 2))
    rng = np.random.default_rng(77)
    v_opt, v_bad = [], []
    for _ in range(300):
        gA_o, _, _, _, _ = microbatch_lora_ghost_dp(X, U, A, Bmat, 1.0, 1.0, 1.0, m, rng, inject_noise_per_microbatch=False)
        gA_b, _, _, _, _ = microbatch_lora_ghost_dp(X, U, A, Bmat, 1.0, 1.0, 1.0, m, rng, inject_noise_per_microbatch=True)
        v_opt.append(float(np.mean(gA_o * gA_o)))
        v_bad.append(float(np.mean(gA_b * gA_b)))
    ratio = float(np.mean(v_bad) / np.mean(v_opt))
    assert 13.5 <= ratio <= 18.5


def test_exact_rdp_properties_and_f4_tightening() -> None:
    assert rdp_subsampled_gaussian_int_order(1.0, 2.0, 4) == pytest.approx(0.5, rel=1e-12)
    assert rdp_subsampled_gaussian_int_order(0.01, 1.0, 4) < rdp_subsampled_gaussian_int_order(1.0, 1.0, 4)

    eps_rdp, _ = compute_exact_subsampled_rdp_epsilon(0.01, 1.5, 5000, 1e-5)
    eps_f4 = compute_naive_strong_composition_epsilon(0.01, 1.5, 5000, 1e-5)
    assert eps_rdp < eps_f4 / 10.0

    sig_rdp = solve_sigma_for_target_epsilon(3.0, 0.01, 10000, 1e-5, use_rdp=True)
    sig_f4 = solve_sigma_for_target_epsilon(3.0, 0.01, 10000, 1e-5, use_rdp=False)
    assert (sig_f4 / sig_rdp) ** 2 > 50.0
