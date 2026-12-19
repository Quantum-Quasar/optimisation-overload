"""Pytest suite for Hessian-Trace Mixed-Precision Bitwidth Allocation (`HessianIP-BitAlloc`)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
import numpy as np
import pytest

from sim import (
    BITWIDTHS,
    generate_llm_profile,
    run_benchmark_suite,
    solve_brute_force,
    solve_greedy_marginal,
    solve_heuristic_edge_fp16,
    solve_hessian_ip_dp,
    solve_l2_norm_only,
    solve_uniform,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def test_dp_matches_brute_force_global_optimum() -> None:
    """Exact Multiple-Choice Knapsack DP achieves 0.0 gap vs brute force on heterogeneous layers."""
    for seed, bpw in [(8, 2.75), (12, 3.25), (49, 3.0)]:
        model = generate_llm_profile(num_layers=7, seed=seed, heterogeneous_params=True)
        r_dp = solve_hessian_ip_dp(model, target_avg_bpw=bpw)
        r_bf = solve_brute_force(model, target_avg_bpw=bpw)
        assert abs(r_dp.total_perturbation - r_bf.total_perturbation) < 1e-12
        assert r_dp.total_bit_units <= r_dp.budget_bit_units


def test_memory_budget_conservation_and_monotonicity() -> None:
    """Higher bit budgets strictly obey budget bounds and monotonically reduce perturbation."""
    model = generate_llm_profile(num_layers=32, seed=42)
    budgets = [2.25, 2.50, 3.00, 3.50, 4.00, 5.00]
    prev_omega = float("inf")
    for bpw in budgets:
        res = solve_hessian_ip_dp(model, target_avg_bpw=bpw)
        assert res.total_bit_units <= res.budget_bit_units
        assert res.avg_bpw <= bpw + 1e-9
        assert res.total_perturbation <= prev_omega + 1e-12
        prev_omega = res.total_perturbation


def test_pairwise_optimality_exchange_inequality() -> None:
    """No budget-preserving pairwise bitwidth swap can strictly improve DP allocation."""
    model = generate_llm_profile(num_layers=32, seed=42)
    res = solve_hessian_ip_dp(model, target_avg_bpw=3.0)
    bits = res.bitwidths
    for i in range(model.num_layers):
        for j in range(i + 1, model.num_layers):
            bi, bj = int(bits[i]), int(bits[j])
            cur_om = model.layer_perturbation(i, bi) + model.layer_perturbation(j, bj)
            cur_u = int(model.param_units[i]) * bi + int(model.param_units[j]) * bj
            for bi_n in BITWIDTHS:
                for bj_n in BITWIDTHS:
                    new_u = int(model.param_units[i]) * bi_n + int(model.param_units[j]) * bj_n
                    if res.total_bit_units - cur_u + new_u <= res.budget_bit_units:
                        new_om = model.layer_perturbation(i, bi_n) + model.layer_perturbation(j, bj_n)
                        assert new_om >= cur_om - 1e-11


def test_pareto_dominance_32_layer_8b() -> None:
    """On 32L (8B), HessianIP-BitAlloc dominates Uniform 3-bit, Uniform 4-bit, and Edge-FP16."""
    suite = run_benchmark_suite(seed=42)["32L"]
    hip3 = suite["hessian_ip_3bpw"]
    hip4 = suite["hessian_ip_4bpw"]
    u3 = suite["uniform_3"]
    u4 = suite["uniform_4"]
    edge4 = suite["edge_fp16_4bpw"]

    assert hip3.total_perturbation < 0.40 * u3.total_perturbation
    assert hip3.estimated_ppl < u3.estimated_ppl - 0.45
    assert hip4.total_perturbation < 0.70 * u4.total_perturbation
    assert hip3.total_perturbation < 0.15 * edge4.total_perturbation
    assert hip3.memory_gb < edge4.memory_gb


def test_pareto_dominance_80_layer_70b() -> None:
    """On 80L (70B), HessianIP-BitAlloc @ 3.0bpw beats Uniform 3-bit and even 4.0bpw Edge-FP16."""
    suite = run_benchmark_suite(seed=42)["80L"]
    hip3 = suite["hessian_ip_3bpw"]
    hip35 = suite["hessian_ip_35bpw"]
    hip4 = suite["hessian_ip_4bpw"]
    u3 = suite["uniform_3"]
    u4 = suite["uniform_4"]
    edge3 = suite["edge_fp16_3bpw"]
    edge4 = suite["edge_fp16_4bpw"]

    assert hip3.total_perturbation < 0.40 * u3.total_perturbation
    assert hip3.total_perturbation < edge4.total_perturbation
    assert hip3.memory_gb < edge4.memory_gb * 0.76
    assert hip35.estimated_ppl <= u4.estimated_ppl + 0.01
    assert hip4.total_perturbation < 0.60 * u4.total_perturbation
    assert edge3.total_perturbation > 3.0 * u3.total_perturbation


def test_graveyard_failure_modes() -> None:
    """Verify all 4 graveyard failure modes: Uniform 2-bit cliff, Edge-FP16 overshoot, L2-only trap, Greedy gap."""
    m32 = generate_llm_profile(num_layers=32, seed=42)
    u2 = solve_uniform(m32, 2)
    u3 = solve_uniform(m32, 3)
    edge3 = solve_heuristic_edge_fp16(m32, target_avg_bpw=3.0)
    l2_3 = solve_l2_norm_only(m32, target_avg_bpw=3.0)

    # 1. Uniform 2-bit catastrophic perplexity collapse
    assert u2.ppl_delta_vs_fp16 > 5.0
    # 2. Edge-FP16 violates 3.00 bpw budget on 32L (minimum 3.75 bpw)
    assert edge3.avg_bpw > 3.5
    # 3. L2-norm-only ignores Tr(H_l) and performs worse than Uniform 3-bit on 32L
    assert l2_3.total_perturbation > u3.total_perturbation

    # 4. Greedy marginal-ratio fails by >25% on heterogeneous 7L knapsack instance
    m_het = generate_llm_profile(num_layers=7, seed=8, heterogeneous_params=True)
    r_dp = solve_hessian_ip_dp(m_het, target_avg_bpw=2.75)
    r_gr = solve_greedy_marginal(m_het, target_avg_bpw=2.75)
    assert (r_gr.total_perturbation / r_dp.total_perturbation - 1.0) > 0.25


def test_determinism_across_repeated_runs() -> None:
    """Solver and simulator produce bit-exact identical outputs across runs."""
    m1 = generate_llm_profile(num_layers=32, seed=42)
    m2 = generate_llm_profile(num_layers=32, seed=42)
    r1 = solve_hessian_ip_dp(m1, target_avg_bpw=3.0)
    r2 = solve_hessian_ip_dp(m2, target_avg_bpw=3.0)
    assert np.array_equal(r1.bitwidths, r2.bitwidths)
    assert r1.total_perturbation == r2.total_perturbation


def test_lean4_proofs_pure_and_passing() -> None:
    """Lean 4 proofs compile cleanly with pure Init, >=8 theorems, 0 sorry, 0 axioms."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())
    assert not re.search(r"\bimport\s+Mathlib\b", code_only)
    assert not re.search(r"\bsorry\b", code_only)
    assert not re.search(r"\baxiom\b", code_only)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
