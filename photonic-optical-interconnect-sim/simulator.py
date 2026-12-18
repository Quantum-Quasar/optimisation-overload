"""End-to-end 1K-64K GPU photonic/optical interconnect simulator.

Runs deterministic sweeps over:
  1. Scale sweep (1K -> 64K GPUs): Energy (pJ/bit), CapEx ($/GPU & $M),
     switch radix savings, hop count, congestion, and MFU under skewed MoE.
  2. Zipfian skew sweep (alpha in {0.0, 0.8, 1.2, 1.5}) at 16K GPUs.
  3. MEMS-OCS reconfiguration latency sweep (1, 5, 10 ms) comparing
     Stop-the-World K=1 vs ShadowOCS-TopoOpt.
  4. Fast Silicon-Photonic CPO TDMA slot sweep (SyncSlot-CPO vs Unbuffered Fast-OCS).
  5. Optical transceiver / OCS fault-isolation ETTR sweep (1K -> 64K GPUs).
"""

from __future__ import annotations

from typing import Any, Dict, List

from algorithms import (
    evaluate_faultguard_ocs,
    evaluate_optical_routing,
    evaluate_shadow_ocs_vs_baselines,
    evaluate_syncslot_cpo,
)
from fabric_model import (
    ClusterSpec,
    TECH_ELECTRICAL_FATTREE,
    TECH_MEMS_OCS_CPO,
    electrical_fattree_cost_and_energy,
    generate_zipfian_moe_traffic,
    optical_ocs_cost_and_energy,
)


def run_scale_sweep(
    gpu_counts: List[int] | None = None,
    zipf_alpha: float = 1.2,
    pod_volume_gb: float = 24.0,
    step_compute_ms: float = 10.0,
    reconf_latency_ms: float = 5.0,
    reconf_interval_steps: int = 10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run 1K-64K GPU scale sweep for Skewed MoE All-to-All workload."""
    if gpu_counts is None:
        gpu_counts = [1024, 4096, 16384, 32768, 65536]

    rows: List[Dict[str, Any]] = []
    for n in gpu_counts:
        cluster = ClusterSpec(
            num_gpus=n, gpus_per_pod=64, optical_ports_per_pod=64, num_planes=4
        )
        traffic = generate_zipfian_moe_traffic(
            num_pods=cluster.num_pods,
            alpha=zipf_alpha,
            pod_volume_gb=pod_volume_gb,
            partners_per_pod=8,
            seed=seed,
        )
        results = evaluate_shadow_ocs_vs_baselines(
            cluster=cluster,
            traffic=traffic,
            step_compute_ms=step_compute_ms,
            ideal_mfu_pct=55.0,
            reconf_latency_ms=reconf_latency_ms,
            reconf_interval_steps=reconf_interval_steps,
            tech_ocs=TECH_MEMS_OCS_CPO,
        )
        elec_meta = electrical_fattree_cost_and_energy(cluster, TECH_ELECTRICAL_FATTREE)
        shadow = results["shadow_ocs_topoopt"]
        torus = results["static_3d_torus"]
        stw = results["stop_the_world_mems_k1"]
        elec = results["electrical_fattree"]
        ocs_meta = optical_ocs_cost_and_energy(
            cluster, TECH_MEMS_OCS_CPO, avg_hops=shadow.avg_hops
        )
        routing_shadow = evaluate_optical_routing(
            cluster,
            traffic,
            use_demand_b_matching=True,
            step_compute_time_s=step_compute_ms * 1e-3,
            active_plane_fraction=(cluster.num_planes - 1.0) / cluster.num_planes,
        )

        rows.append(
            {
                "num_gpus": n,
                "num_pods": cluster.num_pods,
                "elec_tiers": int(elec_meta["tiers"]),
                "elec_switches": int(elec_meta["total_switches"]),
                "ocs_switches": int(ocs_meta["total_switches"]),
                "switch_count_reduction_x": elec_meta["total_switches"]
                / ocs_meta["total_switches"],
                "elec_pj_per_bit": elec.pj_per_bit,
                "shadow_pj_per_bit": shadow.pj_per_bit,
                "torus_pj_per_bit": torus.pj_per_bit,
                "energy_reduction_x": elec.pj_per_bit / shadow.pj_per_bit,
                "elec_capex_per_gpu": elec.capex_per_gpu_usd,
                "shadow_capex_per_gpu": shadow.capex_per_gpu_usd,
                "capex_savings_pct": 100.0
                * (1.0 - shadow.capex_per_gpu_usd / elec.capex_per_gpu_usd),
                "elec_power_mw": elec.peak_fabric_power_mw,
                "shadow_power_mw": shadow.peak_fabric_power_mw,
                "torus_avg_hops": torus.avg_hops,
                "shadow_avg_hops": shadow.avg_hops,
                "byte_hop_reduction_pct": routing_shadow.byte_hop_reduction_pct,
                "torus_congestion": torus.congestion_factor,
                "shadow_congestion": shadow.congestion_factor,
                "elec_mfu_pct": elec.mfu_pct,
                "torus_mfu_pct": torus.mfu_pct,
                "stw_mfu_pct": stw.mfu_pct,
                "shadow_mfu_pct": shadow.mfu_pct,
                "shadow_vs_torus_mfu_gain_pp": shadow.mfu_pct - torus.mfu_pct,
                "shadow_vs_stw_mfu_gain_pp": shadow.mfu_pct - stw.mfu_pct,
                "shadow_reconf_stall_ms": shadow.reconf_stall_ms,
                "stw_reconf_stall_ms": stw.reconf_stall_ms,
            }
        )
    return rows


def run_skew_sweep(
    num_gpus: int = 16384,
    alphas: List[float] | None = None,
    pod_volume_gb: float = 24.0,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Sweep MoE Zipfian skew alpha from uniform (0.0) to heavy skew (1.5)."""
    if alphas is None:
        alphas = [0.0, 0.8, 1.2, 1.5]
    cluster = ClusterSpec(
        num_gpus=num_gpus, gpus_per_pod=64, optical_ports_per_pod=64, num_planes=4
    )
    rows: List[Dict[str, Any]] = []
    for alpha in alphas:
        traffic = generate_zipfian_moe_traffic(
            num_pods=cluster.num_pods,
            alpha=alpha,
            pod_volume_gb=pod_volume_gb,
            partners_per_pod=8,
            seed=seed,
        )
        res = evaluate_shadow_ocs_vs_baselines(cluster=cluster, traffic=traffic)
        rows.append(
            {
                "alpha": alpha,
                "torus_avg_hops": res["static_3d_torus"].avg_hops,
                "shadow_avg_hops": res["shadow_ocs_topoopt"].avg_hops,
                "torus_congestion": res["static_3d_torus"].congestion_factor,
                "shadow_congestion": res["shadow_ocs_topoopt"].congestion_factor,
                "torus_mfu_pct": res["static_3d_torus"].mfu_pct,
                "shadow_mfu_pct": res["shadow_ocs_topoopt"].mfu_pct,
                "mfu_gain_pp": res["shadow_ocs_topoopt"].mfu_pct
                - res["static_3d_torus"].mfu_pct,
            }
        )
    return rows


def run_reconf_latency_sweep(
    num_gpus: int = 16384,
    latencies_ms: List[float] | None = None,
    pod_volume_gb: float = 24.0,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Sweep MEMS-OCS reconfiguration latency (1, 5, 10 ms) at 16K GPUs."""
    if latencies_ms is None:
        latencies_ms = [1.0, 5.0, 10.0]
    cluster = ClusterSpec(
        num_gpus=num_gpus, gpus_per_pod=64, optical_ports_per_pod=64, num_planes=4
    )
    traffic = generate_zipfian_moe_traffic(
        num_pods=cluster.num_pods,
        alpha=1.2,
        pod_volume_gb=pod_volume_gb,
        partners_per_pod=8,
        seed=seed,
    )
    rows: List[Dict[str, Any]] = []
    for t_reconf in latencies_ms:
        res = evaluate_shadow_ocs_vs_baselines(
            cluster=cluster,
            traffic=traffic,
            step_compute_ms=10.0,
            reconf_latency_ms=t_reconf,
            reconf_interval_steps=10,
        )
        rows.append(
            {
                "reconf_latency_ms": t_reconf,
                "stw_k1_mfu_pct": res["stop_the_world_mems_k1"].mfu_pct,
                "stw_k1_stall_ms": res["stop_the_world_mems_k1"].reconf_stall_ms,
                "shadow_mfu_pct": res["shadow_ocs_topoopt"].mfu_pct,
                "shadow_stall_ms": res["shadow_ocs_topoopt"].reconf_stall_ms,
                "mfu_gain_pp": res["shadow_ocs_topoopt"].mfu_pct
                - res["stop_the_world_mems_k1"].mfu_pct,
            }
        )
    return rows


def run_fast_cpo_slot_sweep(slots_us: List[float] | None = None) -> List[Dict[str, Any]]:
    """Sweep Fast Silicon-Photonic CPO TDMA slot duration."""
    if slots_us is None:
        slots_us = [5.0, 10.0, 25.0, 50.0]
    rows: List[Dict[str, Any]] = []
    for slot in slots_us:
        res = evaluate_syncslot_cpo(slot_duration_us=slot)
        s = res["syncslot_cpo"]
        u = res["unbuffered_unsync_fast_ocs"]
        rows.append(
            {
                "slot_us": slot,
                "guard_band_us": s.guard_band_us,
                "sync_drop_pct": 100.0 * s.packet_drop_rate,
                "unsync_drop_pct": 100.0 * u.packet_drop_rate,
                "sync_goodput_pct": s.effective_goodput_pct,
                "unsync_goodput_pct": u.effective_goodput_pct,
                "goodput_ratio": s.effective_goodput_pct / u.effective_goodput_pct,
                "sync_tail_us": s.tail_latency_us,
                "unsync_tail_us": u.tail_latency_us,
            }
        )
    return rows


def run_fault_isolation_sweep(gpu_counts: List[int] | None = None) -> List[Dict[str, Any]]:
    """Sweep optical fault blast radius and ETTR across 1K-64K GPUs."""
    if gpu_counts is None:
        gpu_counts = [1024, 4096, 16384, 32768, 65536]
    rows: List[Dict[str, Any]] = []
    for n in gpu_counts:
        cluster = ClusterSpec(
            num_gpus=n, gpus_per_pod=64, optical_ports_per_pod=64, num_planes=4
        )
        res = evaluate_faultguard_ocs(cluster=cluster, tech=TECH_MEMS_OCS_CPO)
        fg = res["faultguard_ocs"]
        naive = res["unisolated_single_plane"]
        rows.append(
            {
                "num_gpus": n,
                "optical_faults_per_day": naive.optical_faults_per_day,
                "naive_blast_radius": naive.blast_radius_disconnected_pod_frac,
                "fg_blast_radius": fg.blast_radius_disconnected_pod_frac,
                "fg_bw_dip_pct": fg.single_fault_bw_dip_pct,
                "naive_ettr_pct": naive.ettr_pct,
                "fg_ettr_pct": fg.ettr_pct,
                "ettr_gain_pp": fg.ettr_pct - naive.ettr_pct,
            }
        )
    return rows


if __name__ == "__main__":
    print("=== 1. Scale Sweep (1K-64K GPUs, Skewed MoE alpha=1.2, MEMS T_reconf=5ms) ===")
    for r in run_scale_sweep():
        print(
            f"N={r['num_gpus']:5d} | Elec {r['elec_pj_per_bit']:5.1f} pJ/b (${r['elec_capex_per_gpu']:.0f}/GPU, {r['elec_switches']:4d} sw) "
            f"vs ShadowOCS {r['shadow_pj_per_bit']:4.2f} pJ/b (${r['shadow_capex_per_gpu']:.0f}/GPU, {r['ocs_switches']:3d} OCS, -{r['capex_savings_pct']:.1f}% CapEx, {r['energy_reduction_x']:.1f}x energy) "
            f"| Hops: Torus {r['torus_avg_hops']:.2f} -> Shadow {r['shadow_avg_hops']:.2f} "
            f"| MFU: Torus {r['torus_mfu_pct']:.1f}%, STW-K1 {r['stw_mfu_pct']:.1f}%, ShadowOCS {r['shadow_mfu_pct']:.1f}%, Elec {r['elec_mfu_pct']:.1f}%"
        )

    print("\n=== 2. Zipfian Skew Sweep (16K GPUs) ===")
    for r in run_skew_sweep():
        print(
            f"alpha={r['alpha']:.1f} | Hops: Torus {r['torus_avg_hops']:.2f} -> Shadow {r['shadow_avg_hops']:.2f} "
            f"| Cong: Torus {r['torus_congestion']:.2f}x -> Shadow {r['shadow_congestion']:.2f}x "
            f"| MFU: Torus {r['torus_mfu_pct']:.1f}% -> Shadow {r['shadow_mfu_pct']:.1f}% (+{r['mfu_gain_pp']:.1f} pp)"
        )

    print("\n=== 3. MEMS Reconfiguration Latency Sweep (16K GPUs) ===")
    for r in run_reconf_latency_sweep():
        print(
            f"T_reconf={r['reconf_latency_ms']:4.1f} ms | STW-K1 MFU={r['stw_k1_mfu_pct']:.1f}% (stall {r['stw_k1_stall_ms']:.1f} ms) "
            f"vs ShadowOCS MFU={r['shadow_mfu_pct']:.1f}% (stall {r['shadow_stall_ms']:.1f} ms, +{r['mfu_gain_pp']:.1f} pp)"
        )

    print("\n=== 4. Fast Silicon-Photonic CPO TDMA Slot Sweep ===")
    for r in run_fast_cpo_slot_sweep():
        print(
            f"Slot={r['slot_us']:4.1f} us (guard {r['guard_band_us']:.2f} us) | "
            f"SyncSlot: drop={r['sync_drop_pct']:.1f}%, goodput={r['sync_goodput_pct']:.1f}%, tail={r['sync_tail_us']:.1f} us | "
            f"Unsync: drop={r['unsync_drop_pct']:.1f}%, goodput={r['unsync_goodput_pct']:.1f}%, tail={r['unsync_tail_us']:.1f} us ({r['goodput_ratio']:.2f}x)"
        )

    print("\n=== 5. Optical Fault Isolation Sweep (1K-64K GPUs) ===")
    for r in run_fault_isolation_sweep():
        print(
            f"N={r['num_gpus']:5d} | faults/day={r['optical_faults_per_day']:.2f} | "
            f"Unisolated ETTR={r['naive_ettr_pct']:.2f}% (blast={r['naive_blast_radius']*100:.0f}%) "
            f"vs FaultGuard-OCS ETTR={r['fg_ettr_pct']:.2f}% (blast={r['fg_blast_radius']*100:.0f}%, dip<={r['fg_bw_dip_pct']:.1f}%, +{r['ettr_gain_pp']:.2f} pp)"
        )
