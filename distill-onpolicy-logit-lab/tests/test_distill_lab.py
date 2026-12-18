"""Deterministic pytest suite for distill-onpolicy-logit-lab."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from autoregressive_gkd import run_autoregressive_distillation_benchmark
from divergences import (
    forward_kl_loss_and_grad,
    generalized_jsd_loss_and_grad,
    reverse_kl_loss_and_grad,
    run_multimodal_capacity_benchmark,
    skew_forward_kl_loss_and_grad,
    skew_reverse_kl_loss_and_grad,
    softmax,
    topk_naive_forward_kl_loss_and_grad,
    topk_tail_bucket_forward_kl_loss_and_grad,
)
from roofline_model import (
    compute_breakeven_epochs,
    compute_storage_bytes_per_token,
    run_systems_roofline_sweep,
)
from sparse_logits import run_sparse_logit_benchmark, run_topk_training_bias_experiment
from verify import check_bptt_grad, check_divergence_grad


def test_all_divergence_analytical_gradients() -> None:
    rng = np.random.default_rng(2026)
    z = rng.normal(0.0, 1.0, size=(2, 10))
    p = softmax(rng.normal(0.0, 1.0, size=(2, 10)), axis=-1)

    for fn in [
        forward_kl_loss_and_grad,
        lambda zz, pp: reverse_kl_loss_and_grad(zz, pp, ent_reg=0.0),
        lambda zz, pp: reverse_kl_loss_and_grad(zz, pp, ent_reg=0.2),
        lambda zz, pp: generalized_jsd_loss_and_grad(zz, pp, beta=0.5),
        lambda zz, pp: generalized_jsd_loss_and_grad(zz, pp, beta=0.9),
        lambda zz, pp: skew_forward_kl_loss_and_grad(zz, pp, alpha=0.1),
        lambda zz, pp: skew_reverse_kl_loss_and_grad(zz, pp, alpha=0.1),
        lambda zz, pp: topk_naive_forward_kl_loss_and_grad(zz, pp, k=4),
        lambda zz, pp: topk_tail_bucket_forward_kl_loss_and_grad(zz, pp, k=4),
    ]:
        assert check_divergence_grad(fn, z, p) < 1e-8


def test_bptt_gradient_exactness() -> None:
    assert check_bptt_grad() < 1e-8


def test_multimodal_bridge_hallucination_vs_mode_collapse() -> None:
    res = run_multimodal_capacity_benchmark()
    # Dead end 1: Forward KL on capacity-constrained student hallucinates >50% bridge mass
    assert res["forward_kl"].bridge_hallucination_mass > 0.55
    assert res["forward_kl"].mode_recall == 1.0
    # Dead end 2: Pure Reverse KL eliminates bridge mass (<1%) but collapses recall to 25% (1/4)
    assert res["reverse_kl"].bridge_hallucination_mass < 0.01
    assert res["reverse_kl"].mode_precision > 0.99
    assert res["reverse_kl"].mode_recall == 0.25
    assert res["reverse_kl"].entropy_ratio < 0.60


def test_autoregressive_gkd_reduces_exposure_bias_drift() -> None:
    res = run_autoregressive_distillation_benchmark()
    off_fkl = res["offpolicy_forward_kl"]
    off_rkl = res["offpolicy_reverse_kl"]
    off_jsd = res["offpolicy_jsd_05"]
    gkd_l05 = res["onpolicy_gkd_jsd05_l05"]
    gkd_rkl = res["onpolicy_gkd_rkl_ent015"]

    # GKD beats off-policy JSD & FKL on rollout JSD, drift, and off-manifold rate
    assert gkd_l05.rollout_jsd_mean < off_jsd.rollout_jsd_mean < off_fkl.rollout_jsd_mean
    assert gkd_l05.exposure_bias_drift < off_jsd.exposure_bias_drift
    assert gkd_l05.off_manifold_token_rate < off_jsd.off_manifold_token_rate < off_fkl.off_manifold_token_rate
    # Off-policy RKL collapses entropy & recall; entropy-regularized GKD recovers both
    assert off_rkl.mode_recall < off_jsd.mode_recall
    assert gkd_rkl.student_entropy > off_rkl.student_entropy
    assert gkd_rkl.valid_seq_rate > off_fkl.valid_seq_rate


def test_topk_tail_bucket_zero_bias_identity_v128k() -> None:
    rows = run_sparse_logit_benchmark(vocab_size=128_256, k_values=(8, 32, 64, 128))
    assert len(rows) == 12
    for row in rows:
        # Exact zero bias on top-K tokens & exact tail conservation
        assert row.bucket_topk_grad_max_err < 1e-14
        assert abs(row.bucket_tail_grad_sum_bias) < 1e-14
        # Naive truncation has strictly positive bias & larger L2 gradient error
        assert row.naive_topk_grad_max_err > 1e-5
        assert row.l2_error_reduction_factor > 5.0

    tb = run_topk_training_bias_experiment()
    assert tb["topk_naive_k32"]["student_tail_mass"] < 0.01
    assert tb["topk_tail_bucket_k32"]["tail_mass_abs_err"] < 1e-4
    assert tb["topk_tail_bucket_k32"]["true_forward_kl"] < 0.1


def test_systems_roofline_storage_and_breakeven() -> None:
    # Full V=128K FP16 = 256 KB/tok -> 256 PB for 1T tokens
    assert compute_storage_bytes_per_token(128_000, 128_000) == 256_000
    # Top-64 sparse = 64*(4+2) + 2 = 386 B/tok -> 386 TB for 1T tokens
    assert compute_storage_bytes_per_token(128_000, 64) == 386

    be_70_full = compute_breakeven_epochs(70.0, 8.0, 128_000)
    assert be_70_full["storage_pb"] == pytest.approx(256.0)
    assert math.isinf(be_70_full["breakeven_epochs_E_star"])

    be_405_full = compute_breakeven_epochs(405.0, 8.0, 128_000)
    assert be_405_full["breakeven_epochs_E_star"] > 15.0

    be_70_k64 = compute_breakeven_epochs(70.0, 8.0, 64)
    be_405_k64 = compute_breakeven_epochs(405.0, 8.0, 64)
    assert 1.0 < be_70_k64["breakeven_epochs_E_star"] < 1.15
    assert 1.0 < be_405_k64["breakeven_epochs_E_star"] < 1.05

    rows = run_systems_roofline_sweep()
    rmap = {(r.pair, r.epochs, r.mode): r for r in rows}
    # At E=1, online beats offline caching (0 teacher FLOPs saved, pays storage)
    assert rmap[("70B->8B", 1, "offline_topk_64")].cost_savings_vs_online_pct < 0.0
    assert rmap[("405B->8B", 1, "offline_topk_64")].cost_savings_vs_online_pct < 0.0
    # At E=2..8, offline top-64 saves 33%..82%
    assert rmap[("70B->8B", 8, "offline_topk_64")].cost_savings_vs_online_pct > 60.0
    assert rmap[("405B->8B", 8, "offline_topk_64")].cost_savings_vs_online_pct > 80.0
