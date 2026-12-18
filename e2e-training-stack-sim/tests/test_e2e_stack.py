"""Unit, parity, collision, and Pareto-optimality tests for `e2e-training-stack-sim`."""

from __future__ import annotations

import math
import pathlib
import sys

import pytest

LAB_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from benchmarks import run_all_benchmarks
from co_allocator import (
    find_hot_spare_crossover_n,
    select_fault_aware_ckpt_tier,
    trainstack_opt,
)
from simulator import (
    B200_SXM,
    CLUSTER_1K_H100,
    CLUSTER_16K_B200,
    CLUSTER_GEO_4X256_H100,
    H100_SXM5,
    MODEL_70B_DENSE,
    MODEL_405B_DENSE,
    MODEL_671B_MOE,
    ClusterSpec,
    StackConfig,
    exact_ettr_renewal_reward,
    lambert_w0,
    optimal_tau_lambert_w,
    simulate_stack,
)


def test_lambert_w0_exact_identity():
    for z in (-1.0 / math.e + 1e-6, -0.3, -0.1, 0.0, 0.5, 2.5, 10.0):
        w = lambert_w0(z)
        assert abs(w * math.exp(w) - z) < 1e-13


def test_optimal_tau_maximizes_exact_ettr():
    lam = 16384.0 / (50_000.0 * 3600.0)
    delta = 180.0
    rec = 500.0
    tau_star = optimal_tau_lambert_w(lam, delta)
    e_star = exact_ettr_renewal_reward(lam, tau_star, delta, rec)
    for mult in (0.5, 0.9, 0.99, 1.01, 1.1, 2.0):
        e_alt = exact_ettr_renewal_reward(lam, tau_star * mult, delta, rec)
        assert e_star >= e_alt - 1e-15


def test_multiplicative_speedup_identity_exact_fp64():
    base = simulate_stack(
        StackConfig(
            name="base",
            optimizer="adamw",
            precision="bf16",
            pipeline="1f1b",
            sharding="flat_zero3",
            act_ckpt="full",
            ckpt_tier="sync_pfs",
            pp_degree=8,
            tp_degree=4,
            b_micro=1,
            opt_bucket=False,
        ),
        CLUSTER_16K_B200,
        MODEL_405B_DENSE,
    )
    comp = simulate_stack(
        StackConfig(
            name="comp",
            optimizer="muon_pe3_int8",
            precision="nvfp4_2d_had",
            pipeline="zbv",
            sharding="topo_hsdp_q",
            act_ckpt="hybrid_dp",
            ckpt_tier="elastic_p2p_hotspare",
            pp_degree=8,
            tp_degree=4,
            b_micro=1,
            opt_bucket=True,
            hr_ef_allreduce=True,
        ),
        CLUSTER_16K_B200,
        MODEL_405B_DENSE,
        base.effective_throughput_tflops_per_gpu,
    )
    rhs = (
        (comp.opt_convergence_mult / base.opt_convergence_mult)
        * (comp.mfu_bf16_equiv / base.mfu_bf16_equiv)
        * (comp.ettr / base.ettr)
    )
    assert abs(comp.effective_speedup_vs_baseline - rhs) / rhs < 1e-13
    assert abs(base.wall_clock_days_15t / comp.wall_clock_days_15t - rhs) / rhs < 1e-13


def test_hbm_monotonicity_and_microbatch_unlock():
    # Reducing optimizer + activation bytes strictly reduces peak HBM
    cfg_heavy = StackConfig(
        name="heavy",
        optimizer="adamw",
        precision="bf16",
        pipeline="1f1b",
        sharding="hsdp_zero1",
        act_ckpt="selective_dp",
        ckpt_tier="inmem_p2p",
        pp_degree=1,
        tp_degree=1,
        b_micro=2,
    )
    cfg_light = StackConfig(
        name="light",
        optimizer="muon_pe3_int8",
        precision="mxfp8",
        pipeline="zbv",
        sharding="topo_hsdp_q",
        act_ckpt="hybrid_dp",
        ckpt_tier="inmem_p2p",
        pp_degree=1,
        tp_degree=1,
        b_micro=2,
    )
    r_heavy = simulate_stack(cfg_heavy, CLUSTER_1K_H100, MODEL_70B_DENSE)
    r_light = simulate_stack(cfg_light, CLUSTER_1K_H100, MODEL_70B_DENSE)
    assert r_light.peak_hbm_gib < r_heavy.peak_hbm_gib
    assert r_light.feasible
    assert not r_heavy.feasible  # HSDP-ZeRO1 + AdamW + PP=1 OOMs on 80 GiB H100!


def test_destructive_collisions_are_detected():
    res = run_all_benchmarks()["destructive_collisions"]
    assert not res["unblocked_soap_hpz_oom"].feasible
    assert any("HBM_OOM" in c for c in res["unblocked_soap_hpz_oom"].collisions)
    assert not res["bf16_coupled_newton_diverge"].feasible
    assert not res["muon_mxfp4_rtne_nosr_diverge"].feasible
    assert not res["flat_zero3_10g_wan"].feasible
    # ETTR dominance theorem: MXFP8 + Elastic P2P beats faster NVFP4 + Sync PFS at 98K B200
    assert (
        res["safe_mxfp8_elastic_100k"].effective_throughput_tflops_per_gpu
        > res["fast_nvfp4_sync_pfs_100k"].effective_throughput_tflops_per_gpu
    )


def test_trainstack_opt_pareto_frontier_is_strictly_monotone():
    base = simulate_stack(
        StackConfig(
            name="base",
            optimizer="adamw",
            precision="bf16",
            pipeline="1f1b",
            sharding="flat_zero3",
            act_ckpt="full",
            ckpt_tier="sync_pfs",
            pp_degree=4,
            tp_degree=1,
            b_micro=1,
            opt_bucket=False,
        ),
        CLUSTER_1K_H100,
        MODEL_70B_DENSE,
    )
    out = trainstack_opt(
        CLUSTER_1K_H100,
        MODEL_70B_DENSE,
        base.effective_throughput_tflops_per_gpu,
        fixed_b_micro_for_decoupled=1,
        allow_fp4=False,
    )
    assert len(out.pareto_frontier) >= 2
    for (_, r1), (_, r2) in zip(out.pareto_frontier, out.pareto_frontier[1:]):
        assert r1.peak_hbm_gib <= r2.peak_hbm_gib + 1e-9
        assert r1.effective_throughput_tflops_per_gpu < r2.effective_throughput_tflops_per_gpu
        assert r2.peak_hbm_gib <= CLUSTER_1K_H100.hw.hbm_gib


def test_fault_aware_adaptive_hot_spare_gating():
    n_star = find_hot_spare_crossover_n()
    assert 4096 < n_star < 8192
    t_small, e_small, _ = select_fault_aware_ckpt_tier(1024, 50_000.0, 12e12, 0.005)
    t_large, e_large, _ = select_fault_aware_ckpt_tier(16384, 50_000.0, 12e12, 0.005)
    assert t_small == "inmem_p2p"
    assert t_large == "elastic_p2p_hotspare"
    assert e_small > 0.99
    assert e_large > 0.97


def test_geo_wan_100pct_hiding_across_bandwidths():
    sc = run_all_benchmarks()["scale_c_geo_4x256_h100"]
    assert sc["composed_geo_stack_het"].wan_hiding_pct == 100.0
    for bw in ("1G", "10G", "100G"):
        assert sc["wan_sweep"][bw]["dc_stream_hadamard"].wan_hiding_pct == 100.0
        assert sc["wan_sweep"][bw]["flat_zero3"].wan_hiding_pct < 5.0
