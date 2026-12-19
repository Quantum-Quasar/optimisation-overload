"""Unit & parity tests for `dpo-simpo-reference-free-mem`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    default_workloads,
    eval_mem_and_step,
    hybrid_orpo_simpo_loss_and_grad,
    simpo_loss_and_grad,
    simulate_margin_stability,
    verify_exact_simpo_grad_parity,
)


def test_exact_analytical_grad_parity():
    g = verify_exact_simpo_grad_parity(seed=77)
    assert g["simpo_grad_err"] < 1e-8
    assert g["hybrid_grad_err"] < 1e-8


def test_exact_50pct_model_weight_hbm_reduction():
    for w in default_workloads():
        res = eval_mem_and_step(w)
        assert abs(res["alg1"].weight_mem_reduction_pct - 50.0) < 1e-9
        assert abs(res["alg2"].weight_mem_reduction_pct - 50.0) < 1e-9
        assert res["d1"].model_weights_hbm_gb == 2.0 * res["alg1"].model_weights_hbm_gb


def test_step_speedup_over_dual_model_dpo():
    for w in default_workloads():
        res = eval_mem_and_step(w)
        assert res["d1"].step_time_ms / res["alg1"].step_time_ms >= 1.30
        assert res["d1"].step_time_ms / res["alg2"].step_time_ms >= 1.30


def test_simpo_gradient_bounded_by_beta():
    for lw in (-5.0, -2.0, -0.5):
        for ll in (-5.0, -2.0, -0.5):
            _, gw, gl = simpo_loss_and_grad(lw, ll, beta=2.0, gamma=0.5)
            assert abs(gw) <= 2.0 + 1e-12
            assert abs(gl) <= 2.0 + 1e-12


def test_d2_unnormalized_gradient_blowup():
    stab = simulate_margin_stability(seed=42, steps=80)
    assert stab["d2"]["max_grad_norm"] > stab["alg1"]["max_grad_norm"] * 50.0


def test_alg2_prevents_d3_chosen_logp_collapse():
    stab = simulate_margin_stability(seed=42, steps=80)
    assert stab["alg2"]["final_avg_logp_w"] > stab["d3"]["final_avg_logp_w"] + 1.0
    _, gw, gl = hybrid_orpo_simpo_loss_and_grad(-3.0, -1.0, beta=2.0, gamma=0.5, grad_clip=2.0)
    assert abs(gw) <= 2.0 and abs(gl) <= 2.0
