"""Pytest suite for `optical-wafer-interconnect-topology-opt/` (`CPO-TopoPareto`)."""

from __future__ import annotations

import pathlib
import subprocess

import pytest

from sim import (
    PodHardwareSpec,
    copper_vs_cpo_crossover_m,
    evaluate_topology,
    link_energy_pj_per_bit,
    run_pod_scale_sweep,
)

ROOT = pathlib.Path(__file__).resolve().parent


def test_copper_vs_cpo_crossover_distance_exact() -> None:
    spec = PodHardwareSpec()
    d_star = copper_vs_cpo_crossover_m(spec)
    assert d_star == pytest.approx(1.0)
    # Below d*: copper strictly beats CPO
    assert link_energy_pj_per_bit(0.5, "copper", spec) < link_energy_pj_per_bit(0.5, "cpo", spec)
    # Above d*: CPO strictly beats copper
    assert link_energy_pj_per_bit(1.5, "cpo", spec) < link_energy_pj_per_bit(1.5, "copper", spec)
    # Beyond passive copper limit (2m): pluggable DSP jumps to 18 pJ/bit
    assert link_energy_pj_per_bit(10.0, "copper", spec) == pytest.approx(18.0)


def test_hybrid_link_policy_pareto_dominance() -> None:
    spec = PodHardwareSpec()
    for d in (0.2, 0.6, 1.0, 1.5, 5.0, 50.0, 200.0):
        e_cu = link_energy_pj_per_bit(d, "copper", spec)
        e_cpo = link_energy_pj_per_bit(d, "cpo", spec)
        e_hyb = link_energy_pj_per_bit(d, "hybrid", spec)
        assert e_hyb == pytest.approx(min(e_cu, e_cpo))


def test_cpo_topopareto_feasible_across_all_scales() -> None:
    sweep = run_pod_scale_sweep()
    for n, results in sweep.items():
        r = results["cpo_topopareto"]
        assert r.pareto_feasible, f"Expected cpo_topopareto feasible at N={n}"
        assert r.diameter_hops == 4
        assert r.bisection_fraction == pytest.approx(0.50)
        assert r.interconnect_power_fraction < 0.05
        assert r.radix_feasible


def test_copper_fat_tree_hits_power_wall_at_large_scale() -> None:
    sweep = run_pod_scale_sweep()
    # Feasible at 16K/64K (3-tier), breaks <15% power ceiling at 256K/1M (4-tier)
    assert sweep[16384]["copper_fat_tree"].meets_power_ceiling
    assert sweep[65536]["copper_fat_tree"].meets_power_ceiling
    assert not sweep[262144]["copper_fat_tree"].meets_power_ceiling
    assert not sweep[1048576]["copper_fat_tree"].meets_power_ceiling
    assert sweep[1048576]["copper_fat_tree"].interconnect_power_fraction > 0.17


def test_copper_3d_torus_bisection_and_diameter_collapse() -> None:
    sweep = run_pod_scale_sweep()
    r16k = sweep[16384]["copper_3d_torus"]
    r1m = sweep[1048576]["copper_3d_torus"]
    # Diameter grows monotonically as O(N^{1/3}) and bisection collapses as O(N^{-1/3})
    assert r1m.diameter_hops > r16k.diameter_hops
    assert r1m.bisection_fraction < r16k.bisection_fraction
    assert not r1m.meets_bisection_floor
    assert not r1m.meets_diameter_ceiling
    assert r1m.diameter_hops >= 150
    assert r1m.bisection_fraction < 0.025


def test_naive_full_optical_mesh_radix_and_power_explosion() -> None:
    sweep = run_pod_scale_sweep()
    for n, results in sweep.items():
        mesh = results["naive_full_optical_mesh"]
        assert not mesh.radix_feasible, f"Mesh should violate 128-port radix at N={n}"
    mesh_1m = sweep[1048576]["naive_full_optical_mesh"]
    assert mesh_1m.max_required_radix == (1048576 // 64) - 1
    assert not mesh_1m.meets_power_ceiling
    assert mesh_1m.interconnect_power_fraction > 0.40


def test_1m_gpu_cpo_dominance_ratios() -> None:
    spec = PodHardwareSpec()
    cpo = evaluate_topology("cpo_topopareto", 1048576, spec)
    ft = evaluate_topology("copper_fat_tree", 1048576, spec)
    torus = evaluate_topology("copper_3d_torus", 1048576, spec)
    mesh = evaluate_topology("naive_full_optical_mesh", 1048576, spec)

    assert ft.interconnect_power_mw / cpo.interconnect_power_mw > 5.0
    assert cpo.bisection_bw_tbps / torus.bisection_bw_tbps > 25.0
    assert torus.diameter_hops / cpo.diameter_hops > 35.0
    assert mesh.interconnect_power_mw / cpo.interconnect_power_mw > 18.0
    assert ft.avg_path_latency_us / cpo.avg_path_latency_us > 2.5


def test_unknown_topology_and_tech_raise() -> None:
    spec = PodHardwareSpec()
    with pytest.raises(ValueError):
        evaluate_topology("hypercube_invalid", 16384, spec)
    with pytest.raises(ValueError):
        link_energy_pj_per_bit(1.0, "wireless", spec)


def test_lean4_proofs_compile_cleanly() -> None:
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(ROOT / "proofs.lean")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""
    assert proc.stderr.strip() == ""
