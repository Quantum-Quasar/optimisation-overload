"""Pytest suite for modded-nanogpt U-Net Skip + Value-Embedding + Zero-Init lab."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim import ArchConfig, DeepResidualTransformerSim, generate_sequence_task, run_benchmark
from verify import verify_lean_proofs


def test_zero_init_residual_exact_identity_and_unit_jacobian() -> None:
    """Zero-initialized residual output projections preserve exact variance (1.0x) and kappa=1.0."""
    X, _ = generate_sequence_task(n_samples=64, d=24, seed=9)
    cfg = ArchConfig("z_only", num_layers=12, d_model=24, use_unet_skip=False, use_value_embed=False, zero_init_out=True)
    net = DeepResidualTransformerSim(cfg, seed=42)
    _, cache = net.forward_with_cache(X)

    assert np.allclose(cache["h_final"], X, atol=1e-12)
    assert abs(net.jacobian_condition_number(X[:1]) - 1.0) < 1e-6


def test_unet_skip_halves_effective_encoder_gradient_depth() -> None:
    """Symmetric U-Net skips halve max encoder depth from L-1 (11) to L/2 (6)."""
    c_van = ArchConfig("van", num_layers=12, use_unet_skip=False)
    c_unet = ArchConfig("unet", num_layers=12, use_unet_skip=True)
    max_v, mean_v = DeepResidualTransformerSim(c_van).effective_path_stats()
    max_u, mean_u = DeepResidualTransformerSim(c_unet).effective_path_stats()

    assert max_v == 11 and max_u == 6
    assert mean_u == 3.5 and mean_v == 8.5
    assert max_u <= c_unet.num_layers // 2


def test_analytical_backward_matches_finite_differences() -> None:
    """Analytical backward pass for modded_unet_ve_zero matches central finite differences."""
    X, _ = generate_sequence_task(n_samples=8, d=8, seed=3)
    cfg = ArchConfig("mod", num_layers=4, d_model=8, use_unet_skip=True, skip_init=0.5, use_value_embed=True, ve_init=0.5, zero_init_out=False)
    net = DeepResidualTransformerSim(cfg, seed=11)
    y_init, _ = net.forward_with_cache(X)
    Y = y_init * 0.95  # Small residual so ||grad|| << clip threshold (5.0)

    # Check gradient w.r.t. W_head[0, 0] via step comparison vs finite difference
    eps = 1e-5
    net.W_head[0, 0] += eps
    yp, _ = net.forward_with_cache(X)
    lp = float(0.5 * np.mean(np.sum((yp - Y) ** 2, axis=1)))
    net.W_head[0, 0] -= 2 * eps
    ym, _ = net.forward_with_cache(X)
    lm = float(0.5 * np.mean(np.sum((ym - Y) ** 2, axis=1)))
    net.W_head[0, 0] += eps
    fd_grad = (lp - lm) / (2 * eps)

    y0, cache = net.forward_with_cache(X)
    w_before = net.W_head[0, 0]
    net.backward_and_step(y0, Y, cache, lr=0.01)
    an_grad = (w_before - net.W_head[0, 0]) / 0.01
    assert abs(an_grad - fd_grad) < 1e-4


def test_modded_triple_beats_vanilla_and_zero_init_only() -> None:
    """Full modded-nanogpt triple achieves lowest final loss, fastest FLOP convergence, and best FinalKappa."""
    bench = run_benchmark(steps=140, seed=42)
    r = bench["results"]
    mod, z_only, van = r["modded_unet_ve_zero"], r["zero_init_only"], r["vanilla_deep"]

    assert mod["final_loss"] < z_only["final_loss"] < van["final_loss"]
    assert mod["steps_to_target"] < z_only["steps_to_target"] < van["steps_to_target"]
    assert mod["flop_speedup_vs_vanilla"] >= 1.50
    assert mod["final_kappa"] < z_only["final_kappa"] * 0.20
    assert mod["final_kappa"] < van["final_kappa"] * 1e-4


def test_graveyard_unet_without_zero_init_explodes_variance() -> None:
    """Un-zero-initialized U-Net skips explode init variance (>50x) and slow convergence (<1.0x)."""
    bench = run_benchmark(steps=140, seed=42)
    r = bench["results"]
    assert r["unet_no_zero_init"]["init_var_ratio"] > 50.0
    assert r["unet_no_zero_init"]["flop_speedup_vs_vanilla"] < 1.0
    assert r["unet_overscaled_alpha"]["init_var_ratio"] > 300.0
    assert r["unet_overscaled_alpha"]["flop_speedup_vs_vanilla"] < 0.80


def test_unet_skip_flop_overhead_is_negligible() -> None:
    """U-Net skip + VE adds minimal FLOP overhead per step while yielding >1.5x net FLOP speedup."""
    c_van = ArchConfig("van", num_layers=12, d_model=24, use_unet_skip=False, use_value_embed=False)
    c_mod = ArchConfig("mod", num_layers=12, d_model=24, use_unet_skip=True, use_value_embed=True, zero_init_out=True)
    f_van = DeepResidualTransformerSim(c_van).flops_per_step(192)
    f_mod = DeepResidualTransformerSim(c_mod).flops_per_step(192)
    overhead_pct = 100.0 * (f_mod - f_van) / f_van
    assert overhead_pct < 5.0


def test_lean4_proofs_compile_cleanly() -> None:
    """All >= 8 pure Lean 4 Init theorems compile with 0 errors, 0 warnings, 0 sorry, 0 axioms."""
    n_theorems = verify_lean_proofs(Path(__file__).resolve().parent)
    assert n_theorems >= 8
