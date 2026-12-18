"""
Deterministic End-to-End Benchmark Suite for `e2e-training-stack-sim`.

Evaluates:
  1. 1,024x H100-SXM5 (70B Dense, 400G IB)
  2. 16,384x B200-SXM (405B Dense & 671B MoE, 800G IB)
  3. Geo-Distributed 4x256 H100 (70B Dense, 1G/10G/100G & Het 1G/10G/10G/100G WAN)
  4. Destructive Collisions Stress Suite (5 adversarial failure modes)
  5. Scale-Out Fault-Tolerance & Hot-Spare Gating Sweep (1K -> 100K GPUs)
  6. TrainStack-Opt Joint 4D Pareto Co-Allocator vs Decoupled Fixed-B_micro
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List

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
    SimulationResult,
    StackConfig,
    _ettr_for_tier,
    simulate_stack,
)


def run_all_benchmarks() -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # =========================================================================
    # 1. Scale A: 1,024x H100-SXM5 (70B Dense, 400G IB, 15T tokens)
    # =========================================================================
    base_1k_cfg = StackConfig(
        name="Baseline (AdamW+BF16+1F1B+FlatZeRO3+FullCkpt+SyncPFS)",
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
    )
    base_1k = simulate_stack(base_1k_cfg, CLUSTER_1K_H100, MODEL_70B_DENSE)

    dense_1k_fixed_cfg = StackConfig(
        name="Composed Dense Stack (Fixed Bm=1, Muon+MXFP8+ZBV+TopoHSDP+HybridDP+P2P)",
        optimizer="muon_pe3_int8",
        precision="mxfp8",
        pipeline="zbv",
        sharding="topo_hsdp_q",
        act_ckpt="hybrid_dp",
        ckpt_tier="inmem_p2p",
        pp_degree=4,
        tp_degree=1,
        b_micro=1,
        opt_bucket=True,
        hr_ef_allreduce=True,
    )
    dense_1k_fixed = simulate_stack(
        dense_1k_fixed_cfg,
        CLUSTER_1K_H100,
        MODEL_70B_DENSE,
        base_1k.effective_throughput_tflops_per_gpu,
    )

    opt_1k = trainstack_opt(
        CLUSTER_1K_H100,
        MODEL_70B_DENSE,
        base_1k.effective_throughput_tflops_per_gpu,
        fixed_b_micro_for_decoupled=1,
        allow_fp4=False,  # H100 has no native FP4 TC
    )

    out["scale_a_1k_h100_70b"] = {
        "baseline": base_1k,
        "composed_fixed_bm1": dense_1k_fixed,
        "trainstack_opt": opt_1k,
    }

    # =========================================================================
    # 2. Scale B1: 16,384x B200-SXM (405B Dense, 800G IB, 15T tokens)
    # =========================================================================
    base_16k_dense_cfg = StackConfig(
        name="Baseline 405B (AdamW+BF16+1F1B+FlatZeRO3+FullCkpt+SyncPFS)",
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
    )
    base_16k_dense = simulate_stack(base_16k_dense_cfg, CLUSTER_16K_B200, MODEL_405B_DENSE)

    dense_16k_cfg = StackConfig(
        name="Composed 405B Dense (Muon+NVFP4+ZBV+TopoHSDP-Q+HybridDP+ElasticP2P)",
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
    )
    dense_16k = simulate_stack(
        dense_16k_cfg,
        CLUSTER_16K_B200,
        MODEL_405B_DENSE,
        base_16k_dense.effective_throughput_tflops_per_gpu,
    )

    adafreq_16k_cfg = StackConfig(
        name="Composed 405B AdaFreq-SOAP (AdaFreqSOAP+NVFP4+ZBV+TopoHSDP-Q+HybridDP+ElasticP2P)",
        optimizer="adafreq_soap_b1024",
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
    )
    adafreq_16k = simulate_stack(
        adafreq_16k_cfg,
        CLUSTER_16K_B200,
        MODEL_405B_DENSE,
        base_16k_dense.effective_throughput_tflops_per_gpu,
    )

    opt_16k_dense = trainstack_opt(
        CLUSTER_16K_B200,
        MODEL_405B_DENSE,
        base_16k_dense.effective_throughput_tflops_per_gpu,
        fixed_b_micro_for_decoupled=1,
        allow_fp4=True,
    )

    out["scale_b1_16k_b200_405b"] = {
        "baseline": base_16k_dense,
        "composed_muon_bm1": dense_16k,
        "composed_adafreq_soap": adafreq_16k,
        "trainstack_opt": opt_16k_dense,
    }

    # =========================================================================
    # 3. Scale B2: 16,384x B200-SXM (671B MoE, 800G IB, 15T tokens)
    # =========================================================================
    base_16k_moe_cfg = StackConfig(
        name="Baseline 671B MoE (AdamW+BF16+1F1B+FlatZeRO3+BlockingA2A+SyncPFS)",
        optimizer="adamw",
        precision="bf16",
        pipeline="1f1b",
        sharding="flat_zero3",
        act_ckpt="full",
        ckpt_tier="sync_pfs",
        moe_comm="blocking_bf16",
        pp_degree=8,
        tp_degree=1,
        ep_degree=64,
        b_micro=1,
        opt_bucket=False,
    )
    base_16k_moe = simulate_stack(base_16k_moe_cfg, CLUSTER_16K_B200, MODEL_671B_MOE)

    moe_16k_cfg = StackConfig(
        name="Composed 671B MoE (Muon+NVFP4+DualPipeV+TopoHSDP-Q+AsymQA2A+DMSinkhorn+ElasticP2P)",
        optimizer="muon_pe3_int8",
        precision="nvfp4_2d_had",
        pipeline="dualpipev",
        sharding="topo_hsdp_q",
        act_ckpt="hybrid_dp",
        ckpt_tier="elastic_p2p_hotspare",
        moe_comm="asym_q_a2a_dmsinkhorn",
        pp_degree=8,
        tp_degree=1,
        ep_degree=64,
        b_micro=1,
        opt_bucket=True,
        hr_ef_allreduce=True,
    )
    moe_16k = simulate_stack(
        moe_16k_cfg,
        CLUSTER_16K_B200,
        MODEL_671B_MOE,
        base_16k_moe.effective_throughput_tflops_per_gpu,
    )

    opt_16k_moe = trainstack_opt(
        CLUSTER_16K_B200,
        MODEL_671B_MOE,
        base_16k_moe.effective_throughput_tflops_per_gpu,
        fixed_b_micro_for_decoupled=1,
        allow_fp4=True,
    )

    out["scale_b2_16k_b200_671b_moe"] = {
        "baseline": base_16k_moe,
        "composed_moe_bm1": moe_16k,
        "trainstack_opt": opt_16k_moe,
    }

    # =========================================================================
    # 4. Scale C: Geo-Distributed 4x256 H100 (70B Dense, 1G/10G/100G & Het WAN)
    # =========================================================================
    base_geo_cfg = StackConfig(
        name="Geo Baseline (FlatZeRO3 over Het 1G/10G/10G/100G WAN)",
        optimizer="adamw",
        precision="bf16",
        pipeline="1f1b",
        sharding="flat_zero3",
        act_ckpt="full",
        ckpt_tier="sync_pfs",
        wan_comm="sync_ddp_zero3",
        pp_degree=4,
        tp_degree=1,
        b_micro=1,
        opt_bucket=False,
    )
    base_geo = simulate_stack(base_geo_cfg, CLUSTER_GEO_4X256_H100, MODEL_70B_DENSE)

    geo_diloco_bf16_cfg = StackConfig(
        name="Geo Loop-1 DiLoCo-BF16 (H=200, 0.65x Straggler)",
        optimizer="muon_pe3_int8",
        precision="mxfp8",
        pipeline="zbv",
        sharding="topo_hsdp_q",
        act_ckpt="hybrid_dp",
        ckpt_tier="inmem_p2p",
        wan_comm="diloco_bf16",
        pp_degree=4,
        tp_degree=1,
        b_micro=2,
        opt_bucket=True,
        hr_ef_allreduce=True,
    )
    geo_diloco_bf16 = simulate_stack(
        geo_diloco_bf16_cfg,
        CLUSTER_GEO_4X256_H100,
        MODEL_70B_DENSE,
        base_geo.effective_throughput_tflops_per_gpu,
    )

    geo_full_cfg = StackConfig(
        name="Geo Loop-2 Stack (DC-StreamDiLoCo+HadamardAda+Muon+MXFP8+TopoHSDP+P2P)",
        optimizer="muon_pe3_int8",
        precision="mxfp8",
        pipeline="zbv",
        sharding="topo_hsdp_q",
        act_ckpt="hybrid_dp",
        ckpt_tier="inmem_p2p",
        wan_comm="dc_stream_hadamard_diloco",
        pp_degree=4,
        tp_degree=1,
        b_micro=2,
        opt_bucket=True,
        hr_ef_allreduce=True,
    )
    geo_full = simulate_stack(
        geo_full_cfg,
        CLUSTER_GEO_4X256_H100,
        MODEL_70B_DENSE,
        base_geo.effective_throughput_tflops_per_gpu,
    )

    # WAN bandwidth sweep: uniform 1G, 10G, 100G
    wan_sweep: Dict[str, Dict[str, SimulationResult]] = {}
    for gbps in (1.0, 10.0, 100.0):
        cl = ClusterSpec(
            name=f"Geo-4x256-H100-{int(gbps)}G",
            hw=H100_SXM5,
            num_gpus=1024,
            num_islands=4,
            wan_bw_gbps=(gbps, gbps, gbps, gbps),
            straggler_island_speed=1.0,
            token_horizon_t=15.0,
        )
        r_flat = simulate_stack(base_geo_cfg, cl, MODEL_70B_DENSE)
        r_dc = simulate_stack(geo_full_cfg, cl, MODEL_70B_DENSE, r_flat.effective_throughput_tflops_per_gpu)
        wan_sweep[f"{int(gbps)}G"] = {"flat_zero3": r_flat, "dc_stream_hadamard": r_dc}

    out["scale_c_geo_4x256_h100"] = {
        "baseline_flat_zero3_het": base_geo,
        "loop1_diloco_bf16_het": geo_diloco_bf16,
        "composed_geo_stack_het": geo_full,
        "wan_sweep": wan_sweep,
    }

    # =========================================================================
    # 5. Destructive Collisions Stress Suite
    # =========================================================================
    # C-A: Unblocked SOAP + ZeRO++ hpZ on 405B H100 (N=128) -> massive HBM OOM
    cl_128_h100 = ClusterSpec("128x-H100", H100_SXM5, num_gpus=128)
    coll_soap_hpz = simulate_stack(
        StackConfig(
            name="Collision: Unblocked SOAP + ZeRO++ hpZ (405B H100 N=128)",
            optimizer="unblocked_soap",
            precision="bf16",
            pipeline="orig_dualpipe",
            sharding="zero_pp_hpz",
            act_ckpt="full",
            ckpt_tier="sync_pfs",
            pp_degree=4,
            tp_degree=4,
            b_micro=1,
        ),
        cl_128_h100,
        MODEL_405B_DENSE,
    )

    # C-B: BF16 Coupled Newton p=4 + NVFP4 -> numerical divergence
    coll_bf16_cn = simulate_stack(
        StackConfig(
            name="Collision: BF16 Coupled Newton + NVFP4 (kappa>=1e4 divergence)",
            optimizer="bf16_coupled_newton",
            precision="nvfp4_2d_had",
            pipeline="zbv",
            sharding="topo_hsdp_q",
            act_ckpt="hybrid_dp",
            ckpt_tier="elastic_p2p_hotspare",
            pp_degree=8,
            tp_degree=4,
            b_micro=1,
        ),
        CLUSTER_16K_B200,
        MODEL_405B_DENSE,
    )

    # C-C: Muon + Un-damped MXFP4 RTNE (No Backward SR / No Hadamard)
    coll_muon_rtne = simulate_stack(
        StackConfig(
            name="Collision: Muon-PE3 + MXFP4 RTNE (No Bwd SR / No Hadamard)",
            optimizer="muon_pe3_int8",
            precision="mxfp4_rtne_nosr",
            pipeline="zbv",
            sharding="topo_hsdp_q",
            act_ckpt="hybrid_dp",
            ckpt_tier="elastic_p2p_hotspare",
            pp_degree=8,
            tp_degree=4,
            b_micro=1,
        ),
        CLUSTER_16K_B200,
        MODEL_405B_DENSE,
    )

    # C-D: Fast NVFP4 Kernels + Sync PFS at 100K B200 GPUs vs BF16/FP8 + Elastic P2P
    cl_100k_b200 = ClusterSpec("100K-B200", B200_SXM, num_gpus=98304)
    coll_fast_sync_100k = simulate_stack(
        StackConfig(
            name="Collision: NVFP4 Fast Kernels + Sync PFS @ 98K B200",
            optimizer="muon_pe3_int8",
            precision="nvfp4_2d_had",
            pipeline="zbv",
            sharding="topo_hsdp_q",
            act_ckpt="hybrid_dp",
            ckpt_tier="sync_pfs",
            pp_degree=8,
            tp_degree=4,
            b_micro=2,
            opt_bucket=True,
            hr_ef_allreduce=True,
        ),
        cl_100k_b200,
        MODEL_405B_DENSE,
    )
    safe_mxfp8_elastic_100k = simulate_stack(
        StackConfig(
            name="Safe: MXFP8 Kernels + Elastic P2P @ 98K B200",
            optimizer="muon_pe3_int8",
            precision="mxfp8",
            pipeline="zbv",
            sharding="topo_hsdp_q",
            act_ckpt="hybrid_dp",
            ckpt_tier="elastic_p2p_hotspare",
            pp_degree=8,
            tp_degree=4,
            b_micro=2,
            opt_bucket=True,
            hr_ef_allreduce=True,
        ),
        cl_100k_b200,
        MODEL_405B_DENSE,
        coll_fast_sync_100k.effective_throughput_tflops_per_gpu,
    )
    safe_nvfp4_elastic_100k = simulate_stack(
        StackConfig(
            name="Safe: NVFP4 Kernels + Elastic P2P @ 98K B200",
            optimizer="muon_pe3_int8",
            precision="nvfp4_2d_had",
            pipeline="zbv",
            sharding="topo_hsdp_q",
            act_ckpt="hybrid_dp",
            ckpt_tier="elastic_p2p_hotspare",
            pp_degree=8,
            tp_degree=4,
            b_micro=2,
            opt_bucket=True,
            hr_ef_allreduce=True,
        ),
        cl_100k_b200,
        MODEL_405B_DENSE,
        coll_fast_sync_100k.effective_throughput_tflops_per_gpu,
    )

    out["destructive_collisions"] = {
        "unblocked_soap_hpz_oom": coll_soap_hpz,
        "bf16_coupled_newton_diverge": coll_bf16_cn,
        "muon_mxfp4_rtne_nosr_diverge": coll_muon_rtne,
        "fast_nvfp4_sync_pfs_100k": coll_fast_sync_100k,
        "safe_mxfp8_elastic_100k": safe_mxfp8_elastic_100k,
        "safe_nvfp4_elastic_100k": safe_nvfp4_elastic_100k,
        "flat_zero3_10g_wan": wan_sweep["10G"]["flat_zero3"],
    }

    # =========================================================================
    # 6. Scale-Out Fault-Tolerance & Hot-Spare Gating Sweep (1K -> 100K GPUs)
    # =========================================================================
    n_spare_star = find_hot_spare_crossover_n()
    scale_sweep: List[Dict[str, Any]] = []
    for n in (1024, 4096, 8192, 16384, 32768, 100000):
        e_sync, tau_sync = _ettr_for_tier("sync_pfs", n, 50_000.0, 12e12)
        e_async, tau_async = _ettr_for_tier("async_2stage", n, 50_000.0, 12e12)
        e_p2p, tau_p2p = _ettr_for_tier("inmem_p2p", n, 50_000.0, 12e12)
        e_elas, tau_elas = _ettr_for_tier("elastic_p2p_hotspare", n, 50_000.0, 12e12, 0.005)
        chosen_tier, chosen_ettr, _ = select_fault_aware_ckpt_tier(n, 50_000.0, 12e12, 0.005)
        scale_sweep.append(
            {
                "num_gpus": n,
                "sync_pfs_ettr": e_sync,
                "async_2stage_ettr": e_async,
                "inmem_p2p_ettr": e_p2p,
                "elastic_hotspare_ettr": e_elas,
                "adaptive_chosen": chosen_tier,
                "adaptive_ettr": chosen_ettr,
                "elastic_vs_sync_x": e_elas / max(e_sync, 1e-12),
                "tau_sync_s": tau_sync,
                "tau_elas_s": tau_elas,
            }
        )

    out["fault_tolerance_sweep"] = {
        "hot_spare_crossover_n": n_spare_star,
        "rows": scale_sweep,
    }
    return out


def print_summary(res: Dict[str, Any]) -> None:
    def _row(r: SimulationResult) -> str:
        st = "OK" if r.feasible else f"FAIL({len(r.collisions)})"
        return (
            f"  {r.stack_name:<74s} | {st:<8s} | HBM={r.peak_hbm_gib:6.1f}/{r.hbm_cap_gib:5.1f}G | "
            f"MFU_bf16={100*r.mfu_bf16_equiv:5.1f}% | ETTR={100*r.ettr:5.2f}% | "
            f"S_opt={r.opt_convergence_mult:4.2f}x | EffSpd={r.effective_speedup_vs_baseline:6.2f}x | "
            f"15T={r.wall_clock_days_15t:6.1f}d (${r.total_cost_usd_15t/1e6:5.2f}M)"
        )

    print("=== SCALE A: 1,024x H100-SXM5 (70B Dense, 400G IB, 15T tokens) ===")
    sa = res["scale_a_1k_h100_70b"]
    print(_row(sa["baseline"]))
    print(_row(sa["composed_fixed_bm1"]))
    print(_row(sa["trainstack_opt"].best_result))
    print(
        f"  -> TrainStack-Opt microbatch unlock: Bm={sa['trainstack_opt'].best_config.b_micro} "
        f"(gain vs fixed Bm=1: {sa['trainstack_opt'].unlocked_microbatch_gain_x:.3f}x, "
        f"superlinear={sa['trainstack_opt'].is_superlinear_unlock}, "
        f"pareto_pts={len(sa['trainstack_opt'].pareto_frontier)})"
    )

    print("\n=== SCALE B1: 16,384x B200-SXM (405B Dense, 800G IB, 15T tokens) ===")
    sb1 = res["scale_b1_16k_b200_405b"]
    print(_row(sb1["baseline"]))
    print(_row(sb1["composed_muon_bm1"]))
    print(_row(sb1["composed_adafreq_soap"]))
    print(_row(sb1["trainstack_opt"].best_result))
    print(
        f"  -> TrainStack-Opt microbatch unlock: Bm={sb1['trainstack_opt'].best_config.b_micro} "
        f"(gain vs fixed Bm=1: {sb1['trainstack_opt'].unlocked_microbatch_gain_x:.3f}x, "
        f"superlinear={sb1['trainstack_opt'].is_superlinear_unlock})"
    )

    print("\n=== SCALE B2: 16,384x B200-SXM (671B MoE, 800G IB, 15T tokens) ===")
    sb2 = res["scale_b2_16k_b200_671b_moe"]
    print(_row(sb2["baseline"]))
    print(_row(sb2["composed_moe_bm1"]))
    print(_row(sb2["trainstack_opt"].best_result))

    print("\n=== SCALE C: Geo-Distributed 4x256 H100 (70B Dense, Het 1G/10G/10G/100G WAN) ===")
    sc = res["scale_c_geo_4x256_h100"]
    print(_row(sc["baseline_flat_zero3_het"]))
    print(_row(sc["loop1_diloco_bf16_het"]))
    print(_row(sc["composed_geo_stack_het"]))
    for bw, d in sc["wan_sweep"].items():
        print(
            f"  WAN {bw:>4s}: FlatZeRO3={d['flat_zero3'].wall_clock_days_15t:7.1f}d "
            f"(hide={d['flat_zero3'].wan_hiding_pct:4.1f}%) vs "
            f"DC-Stream+Had={d['dc_stream_hadamard'].wall_clock_days_15t:6.1f}d "
            f"(hide={d['dc_stream_hadamard'].wan_hiding_pct:5.1f}%, "
            f"speedup={d['dc_stream_hadamard'].effective_speedup_vs_baseline:6.2f}x)"
        )

    print("\n=== DESTRUCTIVE COLLISIONS ===")
    dc = res["destructive_collisions"]
    for k, r in dc.items():
        print(_row(r))

    print("\n=== SCALE-OUT FAULT TOLERANCE & HOT-SPARE GATING SWEEP ===")
    ft = res["fault_tolerance_sweep"]
    print(f"  Exact Hot-Spare Crossover N*_spare = {ft['hot_spare_crossover_n']} GPUs")
    for row in ft["rows"]:
        print(
            f"  N={row['num_gpus']:6d} | SyncPFS={100*row['sync_pfs_ettr']:5.2f}% | "
            f"Async2S={100*row['async_2stage_ettr']:5.2f}% | InMemP2P={100*row['inmem_p2p_ettr']:5.2f}% | "
            f"ElasticHot={100*row['elastic_hotspare_ettr']:5.2f}% ({row['elastic_vs_sync_x']:.2f}x Sync) | "
            f"Adaptive={row['adaptive_chosen']} ({100*row['adaptive_ettr']:5.2f}%)"
        )


if __name__ == "__main__":
    print_summary(run_all_benchmarks())
