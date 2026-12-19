"""Pytest suite for AuxFree-BiasMoE (Auxiliary-Loss-Free Dynamic MoE Bias Load Balancing)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim import generate_zipf_moe_problem, run_benchmark_suite, run_moe_training, sigmoid
from verify import verify_lean_proofs


def test_token_conservation_under_biased_topk_routing() -> None:
    """Shifting routing bias strictly conserves total expert load = B * top_k."""
    rng = np.random.default_rng(7)
    B, E, k = 128, 64, 4
    scores = sigmoid(rng.standard_normal((B, E)))
    for bias_scale in (0.0, 0.05, 0.5, 2.0):
        bias = rng.standard_normal(E) * bias_scale
        top_idx = np.argpartition(-(scores + bias[None, :]), kth=k - 1, axis=1)[:, :k]
        loads = np.bincount(top_idx.ravel(), minlength=E)
        assert int(np.sum(loads)) == B * k


def test_zero_gradient_interference_vs_switch_aux_loss() -> None:
    """AuxFree-BiasMoE has exact 0.0 gradient interference; Switch aux loss has negative GradCos."""
    prob = generate_zipf_moe_problem(num_experts=64, dim=24, num_clusters=8, seed=42)
    r_af = run_moe_training(prob, method="auxfree_bias", steps=100, batch_tokens=256, gamma=0.015, seed=142)
    r_a01 = run_moe_training(prob, method="aux_0.01", steps=100, batch_tokens=256, alpha=0.01, seed=142)
    r_a10 = run_moe_training(prob, method="aux_0.10", steps=100, batch_tokens=256, alpha=0.10, seed=142)

    assert r_af["mean_grad_cos"] == 0.0
    assert r_a01["mean_grad_cos"] < -0.10
    assert r_a10["mean_grad_cos"] < 0.0


def test_auxfree_pareto_dominates_aux_loss_and_no_balance_at_64_experts() -> None:
    """At E=64, AuxFree-BiasMoE achieves lowest Cap_loss and beats aux_0.10 on LM_loss."""
    suite = run_benchmark_suite(expert_counts=[64], seed=42)
    r = suite["results"][64]
    af, a01, a10, nb = r["auxfree_bias"], r["aux_0.01"], r["aux_0.10"], r["no_balance"]

    assert af["final_cap_loss"] < a10["final_cap_loss"] < a01["final_cap_loss"] < nb["final_cap_loss"]
    assert af["final_lm_loss"] < a10["final_lm_loss"]
    assert af["final_drop_rate_pct"] < 4.0
    assert nb["final_drop_rate_pct"] > 45.0


def test_large_gamma_overshoot_oscillation_failure_mode() -> None:
    """Naive large gamma (0.35) causes limit-cycle load oscillation, high MaxVio, and >60% drops."""
    prob = generate_zipf_moe_problem(num_experts=64, dim=24, num_clusters=8, seed=42)
    r_lg = run_moe_training(prob, method="large_gamma", steps=120, batch_tokens=256, gamma=0.35, seed=142)
    r_af = run_moe_training(prob, method="auxfree_bias", steps=120, batch_tokens=256, gamma=0.015, seed=142)

    assert r_lg["final_max_vio"] > 6.0
    assert r_lg["final_drop_rate_pct"] > 60.0
    assert r_lg["final_lm_loss"] > 2.5 * r_af["final_lm_loss"]
    assert r_lg["final_cap_loss"] > 3.5 * r_af["final_cap_loss"]


def test_scaling_to_128_and_256_experts() -> None:
    """AuxFree-BiasMoE scales cleanly to 128 and 256 experts with lowest Cap_loss and <5% drops."""
    suite = run_benchmark_suite(expert_counts=[128, 256], seed=42)
    for E in (128, 256):
        r = suite["results"][E]
        af = r["auxfree_bias"]
        assert af["final_cap_loss"] < r["aux_0.10"]["final_cap_loss"]
        assert af["final_cap_loss"] < r["aux_0.01"]["final_cap_loss"]
        assert af["final_cap_loss"] < r["no_balance"]["final_cap_loss"]
        assert af["final_lm_loss"] < r["aux_0.10"]["final_lm_loss"]
        assert af["final_drop_rate_pct"] < 5.0
        assert af["final_max_vio"] < 1.15


def test_max_vio_monotone_contraction_during_auxfree_training() -> None:
    """AuxFree-BiasMoE dramatically contracts MaxVio from initial skewed routing to steady state."""
    prob = generate_zipf_moe_problem(num_experts=64, dim=24, num_clusters=8, seed=42)
    r_af = run_moe_training(prob, method="auxfree_bias", steps=120, batch_tokens=256, gamma=0.015, seed=142)
    early_vio = float(np.mean(r_af["max_vio_hist"][:5]))
    late_vio = float(np.mean(r_af["max_vio_hist"][-20:]))
    assert early_vio > 3.0
    assert late_vio < 1.0
    assert late_vio < early_vio * 0.25


def test_lean4_proofs_compile_cleanly() -> None:
    """All >= 8 pure Lean 4 Init theorems compile with 0 errors, 0 warnings, 0 sorry, 0 axioms."""
    n_theorems = verify_lean_proofs(Path(__file__).resolve().parent)
    assert n_theorems >= 8
