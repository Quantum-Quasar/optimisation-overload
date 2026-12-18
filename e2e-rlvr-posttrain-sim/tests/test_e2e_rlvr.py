"""Unit, exactness-parity, and collision tests for `e2e-rlvr-posttrain-sim`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from benchmarks import build_benchmark_configs
from hardware_models import (
    B200_64,
    H100_64,
    MODEL_32B,
    MODEL_70B,
    OPT_ADAFREQ_SOAP,
    OPT_ADAMW,
    OPT_MUON_PE3,
    analytical_equilibrium_rollout_fraction,
    eagle3_batch_adaptive_speedup,
    exact_renewal_ettr,
    grammar_verification_overhead_frac,
    lambert_w0,
)
from simulator import (
    RLVRStackConfig,
    compute_varopt_g_allocation,
    grpo_group_zero_adv_prob,
    importance_sampling_variance,
    run_rlvr_simulation,
    sample_pareto_lengths,
    solve_optimal_partition_gpus,
)


def test_lambert_w0_identity():
    for z in [-0.35, -0.2, -0.05, 0.0, 0.5, 2.0, 10.0]:
        w = lambert_w0(z)
        assert abs(w * math.exp(w) - z) < 1e-12


def test_lossless_specdec_exact_tvd_zero():
    rng = np.random.default_rng(7)
    for _ in range(25):
        p = rng.dirichlet(np.ones(32))
        q = rng.dirichlet(np.ones(32))
        acc = np.minimum(p, q)
        rem = 1.0 - float(np.sum(acc))
        res = np.maximum(0.0, p - q)
        out = acc + (rem * res / float(np.sum(res)) if np.sum(res) > 0 else 0.0)
        assert 0.5 * float(np.sum(np.abs(out - p))) < 1e-15


def test_eagle3_exact_vs_lossy_and_batch_monotonicity():
    s1, tvd1 = eagle3_batch_adaptive_speedup(1.0, H100_64, exact=True, enabled=True)
    s64, tvd64 = eagle3_batch_adaptive_speedup(64.0, H100_64, exact=True, enabled=True)
    assert tvd1 == 0.0 and tvd64 == 0.0
    assert s1 > s64 > 1.5

    _, tvd_lossy = eagle3_batch_adaptive_speedup(16.0, H100_64, alpha=0.72, exact=False, enabled=True)
    assert tvd_lossy > 0.10


def test_grammar_overhead_async_zero():
    assert grammar_verification_overhead_frac("async_xgrammar", 32.0) == 0.0
    assert grammar_verification_overhead_frac("sync_barrier", 32.0) > 0.08


def test_renewal_ettr_async_p2p_beats_sync_pfs():
    pfs = exact_renewal_ettr(H100_64, MODEL_70B, OPT_ADAMW, ckpt_mode="sync_pfs", fault_rate_multiplier=10.0)
    p2p = exact_renewal_ettr(H100_64, MODEL_70B, OPT_MUON_PE3, ckpt_mode="async_p2p", fault_rate_multiplier=10.0)
    assert p2p["ettr"] > pfs["ettr"]
    assert p2p["ckpt_gb"] < pfs["ckpt_gb"] / 3.0


def test_grpo_zero_adv_and_varopt_allocation():
    assert abs(grpo_group_zero_adv_prob(0.0, 16) - 1.0) < 1e-15
    assert abs(grpo_group_zero_adv_prob(1.0, 16) - 1.0) < 1e-15
    assert grpo_group_zero_adv_prob(0.5, 16) < 1e-4

    g_e, g_m, g_h = compute_varopt_g_allocation(
        tier_probs=(0.95, 0.45, 0.15),
        tier_lengths=(1000.0, 2500.0, 5000.0),
        tier_weights=(0.50, 0.30, 0.20),
        total_token_budget_per_prompt=25000.0,
    )
    assert g_e == 4
    assert g_m > g_e


def test_pareto_sampler_bounds():
    rng = np.random.default_rng(99)
    lens = sample_pareto_lengths(rng, 2000, target_mean=4096.0, alpha=1.65, l_min=256, l_max=32768)
    assert float(np.min(lens)) >= 256.0
    assert float(np.max(lens)) <= 32768.0
    assert float(np.max(lens)) > float(np.mean(lens)) * 3.0


def test_is_variance_exponential_blowup():
    assert importance_sampling_variance(0.0, 0.25) == 0.0
    assert importance_sampling_variance(1.0, 0.25) < 1.0
    assert importance_sampling_variance(6.0, 0.25) > 18.0


def test_elastic_partition_solver_tp_aligned():
    nr_h100 = solve_optimal_partition_gpus(
        H100_64, MODEL_70B, 4096.0, 1024, OPT_MUON_PE3, True, True, 0.78, "async_xgrammar"
    )
    assert nr_h100 % MODEL_70B.tp_size(H100_64) == 0
    assert 0 < nr_h100 < H100_64.num_gpus


@pytest.mark.parametrize("cluster,model", [(H100_64, MODEL_70B), (B200_64, MODEL_70B), (H100_64, MODEL_32B), (B200_64, MODEL_32B)])
def test_staleguard_dominates_and_collisions_collapse(cluster, model):
    cfgs = {c.name: c for c in build_benchmark_configs(cluster, model, seed=42)}
    s0 = run_rlvr_simulation(cfgs["S0_Colocated_Sync_GRPO_Baseline"])
    s2 = run_rlvr_simulation(cfgs["S2_Composed_Static_50_50_Stack"])
    s3 = run_rlvr_simulation(cfgs["S3_StaleGuard_StreamRL_MuonPE3"])
    f2 = run_rlvr_simulation(cfgs["F2_Unbounded_Async_Staleness_Tau6"])
    f3 = run_rlvr_simulation(cfgs["F3_Lossy_Unverified_SpecDec"])

    assert s3.reached_target and not s3.collapsed
    assert s3.mean_cluster_util >= 0.92
    assert s3.max_effective_tau <= 2.0
    assert s3.time_to_target_h < s2.time_to_target_h < s0.time_to_target_h
    assert f2.collapsed and not f2.reached_target
    assert f3.collapsed and not f3.reached_target
