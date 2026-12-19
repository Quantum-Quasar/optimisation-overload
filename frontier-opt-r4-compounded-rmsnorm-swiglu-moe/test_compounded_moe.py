"""Pytest test suite for Compounded RMSNorm + Shared-Base/Delta + Gate-First Sparse SwiGLU MoE Super-Kernel."""

from __future__ import annotations

import numpy as np

import sim


def test_exact_fp64_parity_with_zero_gate_skipping() -> None:
    """Compounded Super-Kernel at tau=0.0 must match baseline RMSNorm+MoE SwiGLU to <1e-12 in FP64."""
    p = sim.run_exact_fp64_parity(seed=42)
    assert p.zero_gate_frac == 0.25
    assert p.max_abs_err < 1e-12
    assert p.rel_l2_err < 1e-12


def test_exact_fp64_parity_multiple_seeds_and_shapes() -> None:
    """Exact parity must hold across arbitrary shapes, top-k values, and seeds at tau=0.0."""
    for seed, k in ((7, 2), (19, 4), (99, 6)):
        rng = np.random.default_rng(seed)
        weights = sim.build_factored_moe_weights(
            d_model=48, d_ff=96, num_experts=8, k_active=k, rank=6, exact_zero_channels=24, seed=seed
        )
        X = rng.standard_normal((16, 48))
        topk_idx = np.array([rng.choice(8, size=k, replace=False) for _ in range(16)])
        raw_w = rng.uniform(0.1, 1.0, size=(16, k))
        topk_alpha = raw_w / np.sum(raw_w, axis=1, keepdims=True)

        Y_ref = sim.baseline_rmsnorm_moe_swiglu_fp64(X, weights, topk_idx, topk_alpha)
        Y_sup, skip_frac = sim.compounded_superkernel_fp64(X, weights, topk_idx, topk_alpha, tau=0.0)
        assert skip_frac == 0.25
        assert float(np.max(np.abs(Y_sup - Y_ref))) < 1e-12


def test_determinism_identical_runs() -> None:
    """Ablation and Pareto suites must be bit-identical across repeated runs."""
    assert sim.run_ablation_and_pareto_suite(seed=42) == sim.run_ablation_and_pareto_suite(seed=42)


def test_compounded_superkernel_strictly_beats_all_standalone_ablations() -> None:
    """Compounded Super-Kernel must strictly beat baseline and each standalone optimization in FLOPs & HBM."""
    ablations, _ = sim.run_ablation_and_pareto_suite(seed=42)
    by_cfg = {a.config: a for a in ablations}
    sup = by_cfg["compounded_superkernel_tau010"]

    for name in (
        "baseline_dense_moe",
        "opt1_rmsnorm_absorb_only",
        "opt2_base_delta_only",
        "opt3_gate_sparsity_only",
        "compounded_lossless_tau0",
    ):
        assert sup.flops_per_tok_m < by_cfg[name].flops_per_tok_m
        assert sup.hbm_bytes_per_tok_mb < by_cfg[name].hbm_bytes_per_tok_mb

    assert sup.flop_speedup > 6.0
    assert sup.hbm_speedup > 6.0


def test_pareto_curve_monotonicity_and_near_lossless_sweet_spot() -> None:
    """Sparsity and speedup must increase monotonically with tau; tau=0.10 must preserve >34 dB SQNR."""
    _, pareto = sim.run_ablation_and_pareto_suite(seed=42)
    for i in range(len(pareto) - 1):
        assert pareto[i].measured_sparsity <= pareto[i + 1].measured_sparsity
        assert pareto[i].compounded_flop_speedup <= pareto[i + 1].compounded_flop_speedup
    pt_010 = next(pt for pt in pareto if abs(pt.tau - 0.10) < 1e-9)
    assert pt_010.sqnr_db > 34.0
    assert pt_010.rel_l2_err < 0.02


def test_graveyard_overlarge_rank_and_aggressive_tau_failures() -> None:
    """Verify quantitative graveyard cliffs: rank r=1400 regresses >1.14x; tau=0.70 collapses SQNR <12 dB."""
    f_base, h_base = sim.compute_analytical_flops_and_hbm(r=64, use_base_delta=False)
    f_bad, h_bad = sim.compute_analytical_flops_and_hbm(r=1400, use_base_delta=True)
    assert f_bad > f_base * 1.14
    assert h_bad > h_base * 1.14

    _, pareto = sim.run_ablation_and_pareto_suite(seed=42)
    pt_070 = next(pt for pt in pareto if abs(pt.tau - 0.70) < 1e-9)
    assert pt_070.sqnr_db < 12.0
    assert pt_070.rel_l2_err > 0.25
