"""
Full verification suite for `optical-wafer-interconnect-topology-opt/` (`CPO-TopoPareto`).
Checks:
  1. Exact copper-vs-CPO energy crossover distance d* = 1.00 m and hybrid link dominance.
  2. Pareto feasibility across all 4 pod scales (16K, 64K, 256K, 1M GPUs):
     `cpo_topopareto` is the ONLY topology feasible on all 4 scales (4/4).
  3. 1M-GPU interconnect power savings: `cpo_topopareto` (< 15% pod power ceiling, ~3.8%)
     achieves > 5x lower interconnect power than `copper_fat_tree` (17.5%, violates ceiling).
  4. 1M-GPU bisection & diameter dominance over `copper_3d_torus`:
     >= 25x higher bisection bandwidth and >= 35x smaller hop diameter.
  5. 1M-GPU feasibility vs `naive_full_optical_mesh`:
     mesh violates switch radix ceiling (16,383 > 128) and power ceiling (43.1% > 15%).
  6. Intra-rack over-opticization penalty below d* = 1.0 m (pure CPO wastes > 30% vs passive copper).
  7. Determinism check across repeated runs.
  8. Lean 4 pure-core hygiene (ZERO Mathlib, ZERO sorry, ZERO custom axiom, >= 8 theorems).
  9. Lean 4 machine verification via `/home/spark/.elan/bin/lean proofs.lean`.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import (
    PodHardwareSpec,
    copper_vs_cpo_crossover_m,
    link_energy_pj_per_bit,
    run_pod_scale_sweep,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    """Remove Lean block comments `/- ... -/` and line comments `-- ...`."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def main() -> int:
    checks = []
    spec = PodHardwareSpec()

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")

    # 1. Crossover distance d* and hybrid link dominance
    d_star = copper_vs_cpo_crossover_m(spec)
    e_cu_short = link_energy_pj_per_bit(0.6, "copper", spec)
    e_cpo_short = link_energy_pj_per_bit(0.6, "cpo", spec)
    e_hyb_short = link_energy_pj_per_bit(0.6, "hybrid", spec)
    e_cu_long = link_energy_pj_per_bit(50.0, "copper", spec)
    e_hyb_long = link_energy_pj_per_bit(50.0, "hybrid", spec)
    ok_crossover = (
        abs(d_star - 1.0) < 1e-9
        and abs(e_hyb_short - e_cu_short) < 1e-9
        and e_hyb_short < e_cpo_short
        and abs(e_hyb_long - spec.cpo_pj_per_bit) < 1e-9
        and e_hyb_long < e_cu_long
    )
    record(
        "cpo_crossover_d_star",
        ok_crossover,
        f"d*={d_star:.2f}m, hybrid(0.6m)={e_hyb_short:.2f}<{e_cpo_short:.2f}, hybrid(50m)={e_hyb_long:.2f}<{e_cu_long:.2f} pJ/bit",
    )

    # 2. Full 16K-1M Pareto feasibility sweep
    sweep = run_pod_scale_sweep()
    cpo_ok_count = sum(1 for m in sweep.values() if m["cpo_topopareto"].pareto_feasible)
    ft_ok_count = sum(1 for m in sweep.values() if m["copper_fat_tree"].pareto_feasible)
    torus_ok_count = sum(1 for m in sweep.values() if m["copper_3d_torus"].pareto_feasible)
    mesh_ok_count = sum(1 for m in sweep.values() if m["naive_full_optical_mesh"].pareto_feasible)
    record(
        "pareto_feasibility_sweep",
        cpo_ok_count == 4 and ft_ok_count < 4 and torus_ok_count == 0 and mesh_ok_count == 0,
        f"feasible counts (of 4 scales): cpo_topopareto={cpo_ok_count}, fat_tree={ft_ok_count}, 3d_torus={torus_ok_count}, full_mesh={mesh_ok_count}",
    )

    # 3. 1M-GPU power savings vs Copper/Pluggable Fat-Tree
    m1 = sweep[1048576]
    cpo_1m = m1["cpo_topopareto"]
    ft_1m = m1["copper_fat_tree"]
    power_ratio = ft_1m.interconnect_power_mw / cpo_1m.interconnect_power_mw
    record(
        "power_savings_1m_vs_fattree",
        cpo_1m.meets_power_ceiling
        and (not ft_1m.meets_power_ceiling)
        and power_ratio > 5.0
        and cpo_1m.diameter_hops < ft_1m.diameter_hops,
        f"CPO={cpo_1m.interconnect_power_mw:.1f}MW ({cpo_1m.interconnect_power_fraction*100:.1f}%) vs FT={ft_1m.interconnect_power_mw:.1f}MW ({ft_1m.interconnect_power_fraction*100:.1f}%), ratio={power_ratio:.2f}x",
    )

    # 4. 1M-GPU bisection & diameter dominance over Copper 3D Torus
    torus_1m = m1["copper_3d_torus"]
    bisect_ratio = cpo_1m.bisection_bw_tbps / torus_1m.bisection_bw_tbps
    diam_ratio = torus_1m.diameter_hops / cpo_1m.diameter_hops
    record(
        "bisection_and_diameter_vs_torus",
        cpo_1m.meets_bisection_floor
        and (not torus_1m.meets_bisection_floor)
        and (not torus_1m.meets_diameter_ceiling)
        and bisect_ratio >= 25.0
        and diam_ratio >= 35.0,
        f"bisect={cpo_1m.bisection_fraction*100:.1f}% vs {torus_1m.bisection_fraction*100:.1f}% ({bisect_ratio:.1f}x), diam={cpo_1m.diameter_hops} vs {torus_1m.diameter_hops} ({diam_ratio:.2f}x)",
    )

    # 5. 1M-GPU feasibility vs Naive Full-Optical Mesh
    mesh_1m = m1["naive_full_optical_mesh"]
    mesh_pwr_ratio = mesh_1m.interconnect_power_mw / cpo_1m.interconnect_power_mw
    record(
        "radix_and_power_vs_full_mesh",
        cpo_1m.radix_feasible
        and (not mesh_1m.radix_feasible)
        and (not mesh_1m.meets_power_ceiling)
        and mesh_pwr_ratio > 15.0,
        f"mesh radix={mesh_1m.max_required_radix} (>128), mesh pwr={mesh_1m.interconnect_power_mw:.1f}MW ({mesh_1m.interconnect_power_fraction*100:.1f}%), ratio={mesh_pwr_ratio:.2f}x",
    )

    # 6. Pure-CPO intra-rack over-opticization penalty below d*
    intra_penalty = (e_cpo_short - e_cu_short) / e_cu_short
    record(
        "intra_rack_over_opticization_penalty",
        intra_penalty > 0.30,
        f"at 0.6m (< d*=1.0m): pure CPO={e_cpo_short:.2f} vs passive copper={e_cu_short:.2f} pJ/bit (+{intra_penalty*100:.1f}% waste)",
    )

    # 7. Determinism check
    sweep_b = run_pod_scale_sweep()
    record("determinism", sweep == sweep_b, "identical outputs across repeated full-sweep invocations")

    # 8. Lean 4 pure-core hygiene check (on stripped code)
    lean_code = strip_lean_comments((ROOT / "proofs.lean").read_text(encoding="utf-8"))
    no_mathlib = re.search(r"\bimport\s+Mathlib\b", lean_code) is None
    no_sorry = re.search(r"\bsorry\b", lean_code) is None
    no_axiom = re.search(r"^\s*axiom\b", lean_code, flags=re.MULTILINE) is None
    thm_count = len(re.findall(r"^\s*theorem\s+\w+", lean_code, flags=re.MULTILINE))
    record(
        "lean4_pure_core_hygiene",
        no_mathlib and no_sorry and no_axiom and thm_count >= 8,
        f"theorems={thm_count}, no_mathlib={no_mathlib}, no_sorry={no_sorry}, no_axiom={no_axiom}",
    )

    # 9. Lean 4 machine verification
    proc = subprocess.run(
        [str(LEAN_BIN), str(ROOT / "proofs.lean")],
        capture_output=True,
        text=True,
        check=False,
    )
    lean_ok = proc.returncode == 0 and proc.stdout.strip() == "" and proc.stderr.strip() == ""
    record(
        "lean4_machine_check",
        lean_ok,
        f"exit={proc.returncode}, warnings/errors={'none' if lean_ok else (proc.stdout + proc.stderr).strip()}",
    )

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    print(f"\nSUMMARY: {passed}/{total} checks PASSED")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
