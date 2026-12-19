"""Pytest test suite for Optimal Shared-vs-Routed MoE Capacity Allocation (ShareRoute-CapOpt)."""

from __future__ import annotations

import sim


def test_determinism_identical_runs() -> None:
    """Repeated benchmark calls with the same seed must be bit-identical."""
    assert sim.run_benchmark_comparison(seed=42) == sim.run_benchmark_comparison(seed=42)


def test_exact_active_param_and_flop_conservation() -> None:
    """All splits E_s in 0..A must have identical active parameters and active FLOPs."""
    sweep = sim.run_allocation_sweep(seed=42)
    ref_p = sweep[0].active_params_m
    ref_f = sweep[0].active_tflops
    for m in sweep:
        assert abs(m.active_params_m - ref_p) < 1e-9
        assert abs(m.active_tflops - ref_f) < 1e-9
        assert m.e_shared + m.k_routed == 8


def test_a2a_volume_exact_k_over_budget_ratio() -> None:
    """All-to-All communication volume must scale strictly as k / (E_s + k)."""
    sweep = sim.run_allocation_sweep(seed=42)
    for m in sweep:
        expected_ratio = m.k_routed / float(m.e_shared + m.k_routed)
        assert abs(m.a2a_ratio_vs_pure - expected_ratio) < 1e-12


def test_shareroute_capopt_pareto_dominates_pure_routed() -> None:
    """ShareRoute-CapOpt (E_s=2, k=6) must beat Pure Routed MoE on MSE, SQNR, A2A, latency, and redundancy."""
    cmp = sim.run_benchmark_comparison(seed=42)
    pure = cmp["pure_routed_moe"]
    opt = cmp["shareroute_capopt"]

    assert opt.e_shared == 2 and opt.k_routed == 6
    assert opt.recon_mse < pure.recon_mse
    assert opt.sqnr_db > pure.sqnr_db
    assert abs(opt.a2a_ratio_vs_pure - 0.75) < 1e-12
    assert opt.wall_time_ms < pure.wall_time_ms * 0.76
    assert opt.expert_redundancy_cos < pure.expert_redundancy_cos * 0.20


def test_redundancy_drop_at_common_rank_threshold() -> None:
    """Inter-expert cosine redundancy must drop by >80% once E_s covers common_rank=12 (E_s=2)."""
    sweep = sim.run_allocation_sweep(seed=42)
    red_es0 = sweep[0].expert_redundancy_cos
    red_es1 = sweep[1].expert_redundancy_cos
    red_es2 = sweep[2].expert_redundancy_cos

    assert red_es0 > 0.50
    assert red_es2 < red_es1 < red_es0
    assert red_es2 < 0.12


def test_over_shared_moe_starves_domain_specialization() -> None:
    """Over-Shared MoE (E_s=6, 75% > 50%) must suffer >3x MSE degradation vs ShareRoute-CapOpt."""
    cmp = sim.run_benchmark_comparison(seed=42)
    opt = cmp["shareroute_capopt"]
    over = cmp["over_shared_moe"]

    assert over.shared_frac == 0.75
    assert over.recon_mse > opt.recon_mse * 3.0
    assert (opt.sqnr_db - over.sqnr_db) > 4.5


def test_dense_ffn_suffers_domain_interference_collapse() -> None:
    """Equal-FLOP Dense FFN (E_s=8, k=0) must suffer >11x MSE degradation vs ShareRoute-CapOpt."""
    cmp = sim.run_benchmark_comparison(seed=42)
    opt = cmp["shareroute_capopt"]
    dense = cmp["dense_ffn"]

    assert dense.k_routed == 0 and dense.a2a_mb == 0.0
    assert dense.total_params_m < opt.total_params_m / 8.0
    assert dense.recon_mse > opt.recon_mse * 11.0


def test_overlap_latency_hiding_positive_for_interior_splits() -> None:
    """Interior MoE splits (0 < E_s < A) must strictly save latency via shared-compute/A2A overlap."""
    sweep = sim.run_allocation_sweep(seed=42)
    assert sweep[0].overlap_saved_ms == 0.0
    assert sweep[-1].overlap_saved_ms == 0.0
    for m in sweep[1:-1]:
        assert m.overlap_saved_ms > 0.0
