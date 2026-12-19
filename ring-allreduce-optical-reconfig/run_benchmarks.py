"""Deterministic benchmark harness for `ring-allreduce-optical-reconfig` (Wave 17).

Evaluates:
  1. Exact numerical Ring-AllReduce FP64 parity and `2*(P-1)/P` volume conservation.
  2. 4-way scheduler comparison on a mixed 100K-GPU LLM training stream across
     MEMS reconfiguration latencies (`50 us`, `500 us`, `2 ms`, `10 ms`).
  3. Sparse MoE Expert-Parallel AllToAll comparison across Zipfian skews (`0.0..1.6`).
  4. All 4 `[NOT PROMISING]` graveyard boundary probes (`G1`–`G4`).
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from fabric import ClusterFabric, default_100k_cluster
from schedulers import (
    Hierarchical2DClosScheduler,
    NaivePerStepOCSScheduler,
    OCSEpochScheduler,
    StaticClosRingScheduler,
    verify_ring_allreduce_exactness,
)
from workloads import generate_mixed_training_stream, generate_sparse_moe_workload


def run_all_benchmarks(save_json: bool = False) -> dict:
    fabric = default_100k_cluster()

    # 1. Exact numerical Ring-AllReduce parity & volume conservation
    parity = verify_ring_allreduce_exactness(num_ranks=16, elements_per_rank=1024, seed=42)

    # 2. Mixed 100K-GPU LLM training collective stream across MEMS latencies
    ops = generate_mixed_training_stream(num_epochs=10, steps_per_epoch=20, seed=42)
    mems_sweep_us = [50.0, 500.0, 2000.0, 10000.0]
    mixed_stream_results: dict[str, list[dict]] = {}
    thresholds_mb: dict[str, dict[str, float]] = {}

    for t_rec in mems_sweep_us:
        f = fabric.with_overrides(ocs_reconfig_us=t_rec)
        key = f"{int(t_rec)}us"
        thresholds_mb[key] = {
            "M_star_E1_mb": round(f.breakeven_message_mb(epoch_collectives=1), 4),
            "M_star_E20_mb": round(f.breakeven_message_mb(epoch_collectives=20), 4),
            "M_star_E40_mb": round(f.breakeven_message_mb(epoch_collectives=40), 4),
        }
        scheds = [
            StaticClosRingScheduler(flat_100k=False),
            NaivePerStepOCSScheduler(ocs_hops=1),
            Hierarchical2DClosScheduler(),
            OCSEpochScheduler(epoch_collectives=20),
        ]
        mixed_stream_results[key] = [asdict(s.run_stream(f, ops)) for s in scheds]

    # 3. Sparse MoE AllToAll across Zipfian skews (nominal 2 ms MEMS)
    moe_skews = [0.0, 0.8, 1.3, 1.6]
    moe_results: dict[str, list[dict]] = {}
    for alpha in moe_skews:
        ep_work = generate_sparse_moe_workload(
            num_ep_pods=64,
            num_epochs=6,
            steps_per_epoch=20,
            message_mb_per_gpu=64.0,
            skew_alpha=alpha,
            seed=101,
        )
        scheds_moe = [
            StaticClosRingScheduler(flat_100k=False),
            NaivePerStepOCSScheduler(ocs_hops=1),
            Hierarchical2DClosScheduler(),
            OCSEpochScheduler(epoch_collectives=20),
        ]
        moe_results[f"skew_{alpha:.1f}"] = [s.run_moe_alltoall(fabric, ep_work) for s in scheds_moe]

    # 4. Graveyard Boundary Probes (G1 - G4)
    # G1: Naive per-collective OCS switching below M* (at T_reconfig = 2000 us, E=1)
    m_star_e1_2ms = fabric.breakeven_message_mb(epoch_collectives=1)
    m_star_e1_10ms = fabric.breakeven_message_mb(epoch_collectives=1, reconfig_us=10000.0)
    small_msg_mb = 4.0  # Well below M*(E=1, 2ms) ~ 23.6 MB
    g1_clos_us = Hierarchical2DClosScheduler().allreduce_us(fabric, small_msg_mb)
    g1_naive_ocs_us = NaivePerStepOCSScheduler(ocs_hops=1).allreduce_us(fabric, small_msg_mb)
    g1_epoch_us, g1_epoch_choice = OCSEpochScheduler(epoch_collectives=20).allreduce_amortized_us(
        fabric, small_msg_mb
    )

    # G2: Unbalanced Sparse MoE AllToAll on Static Ring (skew = 1.3)
    moe_13 = moe_results["skew_1.3"]
    g2_static_ring = next(r for r in moe_13 if r["scheduler_name"] == "Static-Clos-Ring")
    g2_hier_clos = next(r for r in moe_13 if r["scheduler_name"] == "Hierarchical-2D-Clos")
    g2_ocs_epoch = next(r for r in moe_13 if r["scheduler_name"] == "OCS-EpochSched")

    # G3: Optical hop inflation past switch-radix limits (R=128 vs P=1600 -> multi-hop O-E-O)
    # Show h=1 (48 GB/s), h=2 (24 GB/s), h=3 (16 GB/s < 20 GB/s Clos -> INVERSION!)
    hop_inv_h = fabric.hop_inversion_threshold()  # ceil(48 / 20) = 3
    g3_msg_mb = 256.0
    g3_clos_us = Hierarchical2DClosScheduler().allreduce_us(fabric, g3_msg_mb)
    g3_ocs_h1_us = NaivePerStepOCSScheduler(ocs_hops=1).allreduce_us(fabric, g3_msg_mb)
    g3_ocs_h3_us = NaivePerStepOCSScheduler(ocs_hops=hop_inv_h, name="RadixOverflow-OCS-3hop").allreduce_us(
        fabric, g3_msg_mb
    )
    g3_epoch_us, g3_epoch_choice = OCSEpochScheduler(epoch_collectives=20).allreduce_amortized_us(
        fabric, g3_msg_mb
    )

    # G4: Flat 100K-GPU Static Clos 1D Ring startup-latency wall
    g4_msg_mb = 128.0
    g4_flat_us = StaticClosRingScheduler(flat_100k=True).allreduce_us(fabric, g4_msg_mb)
    g4_hier_clos_us = Hierarchical2DClosScheduler().allreduce_us(fabric, g4_msg_mb)
    g4_ocs_epoch_us, _ = OCSEpochScheduler(epoch_collectives=20).allreduce_amortized_us(
        fabric, g4_msg_mb
    )

    summary = {
        "cluster": {
            "total_gpus": fabric.total_gpus,
            "gpus_per_pod": fabric.gpus_per_pod,
            "num_pods": fabric.num_pods,
            "nvlink_bw_gbps": fabric.nvlink_bw_gbps,
            "clos_eff_bw_gbps": fabric.clos_eff_bw_gbps,
            "ocs_eff_bw_gbps": fabric.ocs_eff_bw_gbps,
            "ocs_radix": fabric.ocs_radix,
            "hop_inversion_threshold": hop_inv_h,
        },
        "exact_ring_parity": parity,
        "breakeven_thresholds_mb": thresholds_mb,
        "mixed_stream_100k": mixed_stream_results,
        "sparse_moe_alltoall": moe_results,
        "graveyard_probes": {
            "G1_naive_ocs_below_M_star": {
                "message_mb": small_msg_mb,
                "M_star_E1_2ms_mb": m_star_e1_2ms,
                "M_star_E1_10ms_mb": m_star_e1_10ms,
                "hier_clos_us": g1_clos_us,
                "naive_ocs_us": g1_naive_ocs_us,
                "ocs_epoch_us": g1_epoch_us,
                "ocs_epoch_choice": g1_epoch_choice,
                "naive_slowdown_vs_clos": g1_naive_ocs_us / g1_clos_us,
            },
            "G2_sparse_moe_static_ring": {
                "skew_alpha": 1.3,
                "static_ring_mean_us": g2_static_ring["mean_step_us"],
                "static_ring_transit_amp": g2_static_ring["mean_transit_amplification"],
                "hier_clos_mean_us": g2_hier_clos["mean_step_us"],
                "ocs_epoch_mean_us": g2_ocs_epoch["mean_step_us"],
                "ocs_offload_fraction": g2_ocs_epoch["mean_ocs_offload_fraction"],
                "static_ring_slowdown_vs_ocs_epoch": g2_static_ring["mean_step_us"]
                / g2_ocs_epoch["mean_step_us"],
            },
            "G3_optical_hop_inflation": {
                "message_mb": g3_msg_mb,
                "hop_inversion_threshold": hop_inv_h,
                "ocs_bw_h1_gbps": fabric.ocs_multihop_bw_gbps(1),
                "ocs_bw_h3_gbps": fabric.ocs_multihop_bw_gbps(hop_inv_h),
                "clos_bw_gbps": fabric.clos_eff_bw_gbps,
                "hier_clos_us": g3_clos_us,
                "ocs_h1_us": g3_ocs_h1_us,
                "ocs_h3_us": g3_ocs_h3_us,
                "ocs_epoch_us": g3_epoch_us,
                "ocs_epoch_choice": g3_epoch_choice,
                "h3_slowdown_vs_clos": g3_ocs_h3_us / g3_clos_us,
            },
            "G4_flat_100k_ring_wall": {
                "message_mb": g4_msg_mb,
                "flat_100k_steps": 2 * (fabric.total_gpus - 1),
                "hier_2d_steps": 2 * (fabric.gpus_per_pod - 1) + fabric.inter_pod_ring_steps_2d(),
                "flat_100k_us": g4_flat_us,
                "hier_clos_us": g4_hier_clos_us,
                "ocs_epoch_us": g4_ocs_epoch_us,
                "flat_slowdown_vs_ocs_epoch": g4_flat_us / g4_ocs_epoch_us,
            },
        },
    }

    if save_json:
        out_dir = Path(__file__).resolve().parent / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    return summary


if __name__ == "__main__":
    res = run_all_benchmarks(save_json=True)
    print(json.dumps(res, indent=2))
