"""Unit, analytical-parity, and falsification tests for photonic-optical-interconnect-sim."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from algorithms import (
    demand_aware_b_matching,
    evaluate_faultguard_ocs,
    evaluate_optical_routing,
    evaluate_shadow_ocs_vs_baselines,
    evaluate_syncslot_cpo,
)
from fabric_model import (
    ClusterSpec,
    TECH_ELECTRICAL_FATTREE,
    TECH_MEMS_OCS_CPO,
    build_torus_3d_edges,
    electrical_fattree_cost_and_energy,
    fattree_tiers,
    generate_zipfian_moe_traffic,
    optical_ocs_cost_and_energy,
    torus_3d_dims,
    torus_3d_distance,
)
from simulator import (
    run_fast_cpo_slot_sweep,
    run_fault_isolation_sweep,
    run_reconf_latency_sweep,
    run_scale_sweep,
    run_skew_sweep,
)


def test_clos_tiers_and_exact_energy_capex():
    assert fattree_tiers(1024, 64) == 2
    assert fattree_tiers(2048, 64) == 2
    assert fattree_tiers(4096, 64) == 3
    assert fattree_tiers(65536, 64) == 3

    c1k = ClusterSpec(num_gpus=1024)
    e1k = electrical_fattree_cost_and_energy(c1k, TECH_ELECTRICAL_FATTREE)
    assert e1k["tiers"] == 2.0
    assert e1k["pj_per_bit"] == pytest.approx(62.0, abs=1e-12)
    assert e1k["capex_per_gpu_usd"] == pytest.approx(2470.0, abs=1e-12)
    assert e1k["total_switches"] == pytest.approx(48.0, abs=1e-12)

    c64k = ClusterSpec(num_gpus=65536)
    e64k = electrical_fattree_cost_and_energy(c64k, TECH_ELECTRICAL_FATTREE)
    assert e64k["tiers"] == 3.0
    assert e64k["pj_per_bit"] == pytest.approx(108.0, abs=1e-12)
    assert e64k["capex_per_gpu_usd"] == pytest.approx(4470.0, abs=1e-12)
    assert e64k["total_switches"] == pytest.approx(5120.0, abs=1e-12)

    ocs64k = optical_ocs_cost_and_energy(c64k, TECH_MEMS_OCS_CPO, avg_hops=1.0)
    assert ocs64k["pj_per_bit"] == pytest.approx(5.2, abs=1e-12)
    assert ocs64k["capex_per_gpu_usd"] == pytest.approx(430.0, abs=1e-12)
    assert ocs64k["total_switches"] == pytest.approx(256.0, abs=1e-12)
    assert e64k["pj_per_bit"] / ocs64k["pj_per_bit"] == pytest.approx(108.0 / 5.2, rel=1e-12)


def test_torus_3d_geometry_and_wraparound_distance():
    assert torus_3d_dims(64) == (4, 4, 4)
    assert torus_3d_dims(256) == (4, 8, 8)
    assert torus_3d_dims(1024) == (8, 8, 16)

    dims, edges = build_torus_3d_edges(64)
    assert len(edges) == 64 * 3  # 6-regular undirected graph has 3M edges
    # Distance is symmetric and 0 on diagonal
    assert torus_3d_distance(0, 0, dims) == 0
    for u, v in edges[:20]:
        assert torus_3d_distance(u, v, dims) == 1
        assert torus_3d_distance(v, u, dims) == 1


def test_zipfian_moe_traffic_conservation_and_determinism():
    t1 = generate_zipfian_moe_traffic(num_pods=64, alpha=1.2, pod_volume_gb=24.0, seed=42)
    t2 = generate_zipfian_moe_traffic(num_pods=64, alpha=1.2, pod_volume_gb=24.0, seed=42)
    assert t1 == t2

    # Every pod's total traffic must equal pod_volume_gb (exact doubly-bounded conservation)
    pod_totals = [0.0] * 64
    for (u, v), vol in t1.items():
        pod_totals[u] += vol
        pod_totals[v] += vol
    for tot in pod_totals:
        assert tot == pytest.approx(24.0, rel=1e-12)


def test_demand_aware_b_matching_respects_degree_cap_and_reduces_hops():
    cluster = ClusterSpec(num_gpus=16384)
    traffic = generate_zipfian_moe_traffic(num_pods=cluster.num_pods, alpha=1.2, pod_volume_gb=24.0, seed=42)
    dims, base_edges = build_torus_3d_edges(cluster.num_pods)

    direct = demand_aware_b_matching(
        num_pods=cluster.num_pods,
        traffic=traffic,
        dims=dims,
        base_edges=set(base_edges),
        dynamic_ports_per_pod=52,
        port_cap_gb=1.0,
    )
    deg = [0] * cluster.num_pods
    for (u, v), k_ports in direct.items():
        assert k_ports >= 1
        deg[u] += k_ports
        deg[v] += k_ports
    assert max(deg) <= 52

    r_torus = evaluate_optical_routing(cluster, traffic, use_demand_b_matching=False, step_compute_time_s=0.01)
    r_opt = evaluate_optical_routing(cluster, traffic, use_demand_b_matching=True, step_compute_time_s=0.01)
    assert r_opt.avg_hops < r_torus.avg_hops
    assert r_opt.byte_hop_reduction_pct > 75.0
    assert r_opt.congestion_factor == pytest.approx(1.0, abs=1e-9)
    assert r_torus.congestion_factor > 5.0


def test_shadow_ocs_zero_stall_and_epoch_boundary():
    cluster = ClusterSpec(num_gpus=16384, num_planes=4)
    traffic = generate_zipfian_moe_traffic(num_pods=cluster.num_pods, alpha=1.2, pod_volume_gb=24.0, seed=42)

    # T_epoch = 10 * 10 ms = 100 ms >= 4 * 5 ms = 20 ms -> exact 0 stall
    res_ok = evaluate_shadow_ocs_vs_baselines(
        cluster, traffic, step_compute_ms=10.0, reconf_latency_ms=5.0, reconf_interval_steps=10
    )
    assert res_ok["shadow_ocs_topoopt"].reconf_stall_ms == pytest.approx(0.0, abs=1e-12)
    assert res_ok["shadow_ocs_topoopt"].mfu_pct == pytest.approx(55.0, abs=1e-9)

    # F1: Stop-the-World K=1 exposes full 5.0 ms stall
    assert res_ok["stop_the_world_mems_k1"].reconf_stall_ms == pytest.approx(5.0, abs=1e-12)
    assert res_ok["stop_the_world_mems_k1"].mfu_pct == pytest.approx(55.0 * 10.0 / 15.0, abs=1e-9)

    # Boundary check: if T_epoch < P * T_reconf (e.g., K=1, T_epoch=10ms < 4*5ms=20ms), residual stall appears
    res_short = evaluate_shadow_ocs_vs_baselines(
        cluster, traffic, step_compute_ms=10.0, reconf_latency_ms=5.0, reconf_interval_steps=1
    )
    assert res_short["shadow_ocs_topoopt"].reconf_stall_ms > 0.0


def test_syncslot_cpo_and_f3_falsification():
    res = evaluate_syncslot_cpo(slot_duration_us=25.0)
    assert res["syncslot_cpo"].packet_drop_rate == 0.0
    assert res["syncslot_cpo"].effective_goodput_pct == pytest.approx(96.0, abs=1e-12)
    assert res["unbuffered_unsync_fast_ocs"].packet_drop_rate > 0.03
    assert res["unbuffered_unsync_fast_ocs"].effective_goodput_pct < res["syncslot_cpo"].effective_goodput_pct

    # Invalid slot <= guard band raises ValueError
    with pytest.raises(ValueError):
        evaluate_syncslot_cpo(slot_duration_us=0.9)

    # Monotone efficiency with slot duration
    sweep = run_fast_cpo_slot_sweep([5.0, 10.0, 25.0, 50.0])
    goodputs = [r["sync_goodput_pct"] for r in sweep]
    assert goodputs == sorted(goodputs)
    assert goodputs[0] < goodputs[-1]


def test_faultguard_ocs_and_f4_falsification():
    c64k = ClusterSpec(num_gpus=65536, num_planes=4)
    res = evaluate_faultguard_ocs(c64k)
    fg = res["faultguard_ocs"]
    naive = res["unisolated_single_plane"]
    assert fg.blast_radius_disconnected_pod_frac == 0.0
    assert naive.blast_radius_disconnected_pod_frac == 1.0
    assert fg.single_fault_bw_dip_pct == pytest.approx(25.0, abs=1e-12)
    assert fg.job_restarts_per_day == 0.0
    assert fg.ettr_pct > naive.ettr_pct + 16.0


def test_full_sweeps_end_to_end():
    assert len(run_scale_sweep()) == 5
    assert len(run_skew_sweep()) == 4
    assert len(run_reconf_latency_sweep()) == 3
    assert len(run_fast_cpo_slot_sweep()) == 4
    assert len(run_fault_isolation_sweep()) == 5
