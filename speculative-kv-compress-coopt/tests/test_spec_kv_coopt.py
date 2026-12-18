"""Unit and numerical-parity tests for `speculative-kv-compress-coopt/`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from algorithms import (
    B200_SXM_TP2,
    RUBIN_2027_TP2,
    ExactSyncSpecKVController,
    ModelPairProfile,
    calibrated_kl_and_alpha,
    compute_hbm_footprint_gb,
    evaluate_strategy,
    expected_accepted_tokens,
)
from core_exactness import (
    acceptance_rate,
    evaluate_compression_point,
    exact_rejection_output_dist,
    kl_divergence,
    mc_rejection_chi2_test,
    multi_step_joint_tvd,
    simulate_long_context_distributions,
    softmax_fp64,
    tvd,
)


def test_asymmetric_rejection_sampling_exact_parity_adversarial() -> None:
    """Even under extreme adversarial draft compression (10% budget, 2-bit),
    asymmetric target-exact rejection sampling maintains TVD < 1e-15."""
    rng = np.random.default_rng(777)
    for _ in range(25):
        p = softmax_fp64(rng.normal(0.0, 2.5, size=128))
        q = softmax_fp64(rng.normal(0.0, 4.0, size=128))
        p_out = exact_rejection_output_dist(p, q)
        assert tvd(p_out, p) < 1e-15


def test_multi_step_joint_tvd_exact() -> None:
    rng = np.random.default_rng(2026)
    p_init = softmax_fp64(rng.normal(0.0, 1.2, size=4))
    q_init = softmax_fp64(rng.normal(0.0, 1.5, size=4))
    p_trans = np.array([softmax_fp64(rng.normal(0.0, 1.2, size=4)) for _ in range(4)])
    q_trans = np.array([softmax_fp64(rng.normal(0.0, 1.5, size=4)) for _ in range(4)])
    assert multi_step_joint_tvd(p_trans, q_trans, p_init, q_init, horizon=3) < 1e-15


def test_mc_rejection_sampling_chi2_passes() -> None:
    p_tgt, _, _, q_r, _ = simulate_long_context_distributions(
        context_len=131072, workload="niah", draft_budget_r=0.25, draft_bits=4, vocab_size=16, seed=42
    )
    _, p_val, emp_tvd = mc_rejection_chi2_test(p_tgt, q_r, n_samples=50_000, seed=42)
    assert p_val > 0.05
    assert emp_tvd < 0.01


@pytest.mark.parametrize("context_len", [8192, 32768, 65536, 131072])
@pytest.mark.parametrize("draft_budget_r,draft_bits", [(1.0, 8), (0.50, 4), (0.25, 4), (0.10, 2)])
def test_tvd_and_pinsker_acceptance_bounds(context_len: int, draft_budget_r: float, draft_bits: int) -> None:
    """Verify alpha(r) >= alpha_0 - TVD(q_0, q_r) >= alpha_0 - sqrt(0.5 * KL(q_0 || q_r))."""
    pt = evaluate_compression_point(
        context_len=context_len,
        workload="standard",
        draft_budget_r=draft_budget_r,
        draft_bits=draft_bits,
        n_trials=4,
        base_seed=100,
    )
    assert pt.asymmetric_out_tvd < 1e-15
    assert pt.alpha_compressed + 1e-12 >= pt.tvd_lower_bound
    assert pt.tvd_lower_bound + 1e-12 >= pt.pinsker_lower_bound


def test_dead_end_1_lossy_target_verify_breaks_exactness() -> None:
    pt = evaluate_compression_point(
        context_len=131072, workload="niah", draft_budget_r=0.50, draft_bits=4, n_trials=4, base_seed=100
    )
    assert pt.asymmetric_out_tvd < 1e-15
    assert pt.exact_needle_recall == 1.0
    assert pt.lossy_target_tvd > 0.90
    assert pt.lossy_target_needle_recall <= 0.15


def test_dead_end_2_overaggressive_10pct_draft_regresses_below_ar() -> None:
    hw = RUBIN_2027_TP2
    model = ModelPairProfile()
    de2 = evaluate_strategy(
        "DeadEnd2-10pct-2bit", 32, 131072, 5, 0.10, 2, hw, model, workload="niah"
    )
    assert de2.alpha < 0.12
    assert de2.speedup_vs_ar < 1.0


def test_dead_end_3_duplicated_kv_ooms_while_bitplane_dualview_fits() -> None:
    hw = RUBIN_2027_TP2
    model = ModelPairProfile()
    mem_dual = compute_hbm_footprint_gb(
        64, 131072, model, shared_prefix_frac=0.70, zero_copy_dualview=True, prefix_sharing=True
    )
    mem_dup_shared = compute_hbm_footprint_gb(
        64, 131072, model, shared_prefix_frac=0.70, zero_copy_dualview=False, prefix_sharing=True
    )
    mem_dup_unshared = compute_hbm_footprint_gb(
        64, 131072, model, shared_prefix_frac=0.70, zero_copy_dualview=False, prefix_sharing=False
    )
    assert mem_dual["total_gb"] < hw.hbm_capacity_gb
    assert mem_dup_shared["total_gb"] > hw.hbm_capacity_gb
    assert mem_dup_unshared["total_gb"] > 3.0 * hw.hbm_capacity_gb


def test_dead_end_4_fixed_gamma8_regresses_vs_exactsync() -> None:
    hw = RUBIN_2027_TP2
    model = ModelPairProfile()
    ctrl = ExactSyncSpecKVController(hw=hw, model=model)
    coopt = ctrl.select_optimal(64, 131072, workload="standard")
    de4 = evaluate_strategy(
        "DeadEnd4-Fixed-Gamma8", 64, 131072, 8, 1.00, 8, hw, model,
        workload="standard", zero_copy_dualview=False, prefix_sharing=True
    )
    assert coopt.gamma < 8
    assert coopt.tps > 1.70 * de4.tps


def test_exactsync_controller_adapts_budget_for_niah_and_cross_silicon() -> None:
    model = ModelPairProfile()
    ctrl_rubin = ExactSyncSpecKVController(hw=RUBIN_2027_TP2, model=model)
    std = ctrl_rubin.select_optimal(64, 131072, workload="standard")
    niah = ctrl_rubin.select_optimal(64, 131072, workload="niah")
    assert niah.draft_budget_r > std.draft_budget_r
    assert niah.speedup_vs_ar > 1.85

    ctrl_b200 = ExactSyncSpecKVController(hw=B200_SXM_TP2, model=model)
    b200_res = ctrl_b200.select_optimal(32, 65536, workload="standard")
    assert b200_res.fits_hbm
    assert b200_res.speedup_vs_ar > 1.95


def test_expected_accepted_tokens_closed_form() -> None:
    assert math.isclose(expected_accepted_tokens(0, 0.8), 1.0, rel_tol=1e-12)
    assert math.isclose(expected_accepted_tokens(5, 1.0), 6.0, rel_tol=1e-12)
    assert math.isclose(expected_accepted_tokens(5, 0.0), 1.0, rel_tol=1e-12)
    # Direct sum check for alpha=0.75, gamma=4
    direct = sum(0.75 ** k for k in range(5))
    assert math.isclose(expected_accepted_tokens(4, 0.75), direct, rel_tol=1e-12)
