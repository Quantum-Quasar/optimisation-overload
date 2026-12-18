"""Deterministic verification entrypoint for `sub100us-cpo-moe-pd/`.

Checks all headline claims (C1-C2), falsified dead ends (F1-F4), exact FP64
analytical parity, zero-collision Birkhoff-von Neumann schedule validity,
OptiPipe-PD `breaks_at` boundary, and pure Lean 4.36.0 proof compilation
(`proofs.lean`, Init only, 0 sorry, 0 custom axioms).
Contains zero fragile wall-clock timing assertions.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import (
    run_f1_guard_band_sweep,
    run_f3_zipf_skew_sweep,
    run_moe_scale_sweep,
    run_optipipe_pd_breaks_at_probe,
    run_optipipe_pd_sweep,
    simulate_unsync_obs_drops,
)


def verify_f1_guard_band() -> None:
    rows = run_f1_guard_band_sweep()
    assert len(rows) == 8
    by_slot = {r["t_slot_us"]: r for r in rows}

    # F1 falsification: per-token <1 us switching has >50% guard-band overhead
    for s in (0.2, 0.5, 0.8):
        r = by_slot[s]
        assert r["guard_overhead_pct"] > 50.0, f"Expected >50% overhead at {s} us"
        assert r["goodput_pct"] < 50.0
        assert r["f1_collapsed"] == 1.0

    # Exact FP64 analytical parity for guard-band efficiency
    assert abs(by_slot[0.2]["guard_overhead_pct"] - (100.0 / 1.2)) < 1e-12
    assert abs(by_slot[10.0]["goodput_pct"] - (1000.0 / 11.0)) < 1e-12
    assert abs(by_slot[20.0]["goodput_pct"] - (2000.0 / 21.0)) < 1e-12
    assert abs(by_slot[50.0]["goodput_pct"] - (5000.0 / 51.0)) < 1e-12
    assert by_slot[20.0]["goodput_pct"] > 95.0
    assert by_slot[50.0]["goodput_pct"] > 98.0

    print(
        f"[PASS] F1 Guard-Band Sweep: <1us slots collapse to {by_slot[0.2]['goodput_pct']:.1f}%-{by_slot[0.8]['goodput_pct']:.1f}% "
        f"(overhead {by_slot[0.8]['guard_overhead_pct']:.1f}%-{by_slot[0.2]['guard_overhead_pct']:.1f}% > 50%) "
        f"vs SlotSync {by_slot[20.0]['goodput_pct']:.1f}% @ 20us / {by_slot[50.0]['goodput_pct']:.1f}% @ 50us"
    )


def verify_f2_unsync_obs() -> None:
    r = simulate_unsync_obs_drops(num_pods=64, alpha=1.2, offered_load=0.70, num_trials=4000, seed=2028)
    # F2 falsification: >30% optical burst drops without global slot sync
    assert r["mc_drop_pct"] > 30.0
    assert r["analytical_drop_pct"] > 30.0
    # Monte Carlo agrees with analytical model within 1.0 pp
    assert abs(r["mc_drop_pct"] - r["analytical_drop_pct"]) < 1.0
    assert r["obs_goodput_pct"] < 15.0
    assert r["slotsync_goodput_pct"] > 95.0
    assert r["goodput_speedup_x"] > 10.0
    assert r["slotsync_p99_latency_us"] < r["obs_p99_latency_us"] / 10.0

    print(
        f"[PASS] F2 Unsync OBS vs SlotSync: {r['mc_drop_pct']:.2f}% MC drops ({r['analytical_drop_pct']:.2f}% analytical > 30%), "
        f"goodput {r['obs_goodput_pct']:.2f}% vs {r['slotsync_goodput_pct']:.2f}% ({r['goodput_speedup_x']:.2f}x)"
    )


def verify_f3_zipf_bvn() -> None:
    rows = run_f3_zipf_skew_sweep()
    assert len(rows) == 4
    by_alpha = {r["alpha"]: r for r in rows}

    for r in rows:
        # Exact zero-collision Birkhoff-von Neumann decomposition verified
        assert r["bvn_valid"] == 1.0
        assert r["bvn_collisions"] == 0.0
        assert abs(r["slotsync_makespan_us"] - 176.0) < 1e-9
        assert r["slotsync_util_pct"] > 90.0

    # F3 falsification: skew-blind Uniform TDMA wastes >80% of optical slots under Zipf skew
    for a in (0.8, 1.2, 1.5):
        assert by_alpha[a]["uniform_tdma_wasted_pct"] > 80.0
        assert by_alpha[a]["uniform_tdma_util_pct"] < 20.0
        assert by_alpha[a]["speedup_vs_uniform_x"] > 8.0

    assert by_alpha[1.2]["uniform_tdma_wasted_pct"] > 94.0
    assert by_alpha[1.2]["speedup_vs_uniform_x"] > 17.0

    print(
        f"[PASS] F3 Zipf BvN (P=64): 0 collisions across all alphas; "
        f"alpha=1.2 Uniform TDMA wastes {by_alpha[1.2]['uniform_tdma_wasted_pct']:.1f}% slots "
        f"({by_alpha[1.2]['speedup_vs_uniform_x']:.2f}x slower than SlotSync-CPO-MoE)"
    )


def verify_scale_and_f4_energy() -> None:
    rows = run_moe_scale_sweep()
    assert len(rows) == 5
    r_1k, r_4k, r_16k, r_32k, r_64k = rows

    # F4 falsification: 3-tier electrical spine >30 pJ/bit (56.5 pJ/bit) vs CPO 4.0 pJ/bit
    assert abs(r_1k["elec_pj_per_bit"] - 31.5) < 1e-12
    assert abs(r_64k["elec_pj_per_bit"] - 56.5) < 1e-12
    assert abs(r_64k["cpo_pj_per_bit"] - 4.0) < 1e-12
    assert r_64k["elec_pj_per_bit"] > 30.0
    assert abs(r_1k["energy_reduction_x"] - (31.5 / 4.0)) < 1e-12
    assert abs(r_64k["energy_reduction_x"] - (56.5 / 4.0)) < 1e-12
    assert r_64k["energy_reduction_x"] > 14.0
    assert r_64k["elec_switches"] == 5120.0
    assert r_64k["cpo_elec_spine_switches"] == 0.0

    for r in rows:
        assert r["cpo_elec_spine_switches"] == 0.0
        assert r["speedup_vs_clos_x"] > 2.2
        assert r["speedup_vs_mems_x"] > 57.0
        assert r["obs_drop_pct"] > 45.0
        assert r["speedup_vs_uniform_x"] > 5.0

    assert r_64k["speedup_vs_uniform_x"] > 219.0

    print(
        f"[PASS] Scale Sweep 1K-64K + F4 Energy: CPO 4.0 vs 56.5 pJ/b ({r_64k['energy_reduction_x']:.2f}x, "
        f"{r_64k['cpo_mw']:.2f} vs {r_64k['elec_mw']:.2f} MW @ 64K, 0 vs {int(r_64k['elec_switches'])} elec switches), "
        f"SlotSync {r_64k['speedup_vs_clos_x']:.2f}x vs 800G IB Clos & {r_64k['speedup_vs_mems_x']:.1f}x vs 10ms MEMS"
    )


def verify_optipipe_pd() -> None:
    rows = run_optipipe_pd_sweep()
    assert len(rows) == 4
    r_8k, r_32k, r_64k, r_128k = rows

    for r in rows:
        assert r["fully_hidden_1p6t"] == 1.0
        assert r["speedup_vs_bulk_x"] > 60.0
        assert r["speedup_vs_clos_x"] > 150.0
        assert r["speedup_vs_mems_x"] > 94.0
        assert abs(r["kv_energy_reduction_x"] - (56.5 / 4.0)) < 1e-12

    # Exact FP64 analytical parity at 32K context
    assert abs(r_32k["optipipe_1p6t_exposed_us"] - 81.0) < 1e-12
    assert abs(r_32k["optipipe_3p2t_exposed_us"] - 41.0) < 1e-12
    assert abs(r_32k["bulk_cpo_1p6t_exposed_us"] - 5121.0) < 1e-12
    assert abs(r_32k["clos_ib800_exposed_us"] - 12806.0) < 1e-12
    assert abs(r_32k["mems_10ms_exposed_us"] - 15120.0) < 1e-12

    # Exact `breaks_at` boundary check (prefix-cache hit: t_comp < t_kv)
    brk = run_optipipe_pd_breaks_at_probe()
    assert abs(brk["exposed_at_boundary_us"] - 81.0) < 1e-12
    assert abs(brk["exposed_broken_us"] - 3861.0) < 1e-12
    assert brk["degradation_x"] > 47.0

    print(
        f"[PASS] OptiPipe-PD (L=64, 8K-128K): 32K exposed stall {r_32k['optipipe_1p6t_exposed_us']:.1f} us (1.6T) / "
        f"{r_32k['optipipe_3p2t_exposed_us']:.1f} us (3.2T) vs {r_32k['bulk_cpo_1p6t_exposed_us']:.1f} us Bulk ({r_32k['speedup_vs_bulk_x']:.1f}x), "
        f"{r_32k['clos_ib800_exposed_us']:.1f} us Clos ({r_32k['speedup_vs_clos_x']:.1f}x), "
        f"{r_32k['mems_10ms_exposed_us']:.1f} us MEMS ({r_32k['speedup_vs_mems_x']:.1f}x); "
        f"breaks_at t_comp<t_kv verified ({brk['degradation_x']:.2f}x stall rise)"
    )


def verify_lean4_proofs() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), f"Missing {lean_file}"
    src = lean_file.read_text(encoding="utf-8")

    # Strip block comments `/- ... -/` and line comments `-- ...` before scanning code
    no_blocks = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_comments = re.sub(r"--[^\n]*", "", no_blocks)
    assert re.search(r"\bsorry\b", no_comments) is None, "Found `sorry` in proofs.lean"
    assert re.search(r"\baxiom\b", no_comments) is None, "Found custom `axiom` in proofs.lean"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if not Path(lean_bin).exists():
        raise RuntimeError("Lean 4 binary not found on PATH or /usr/bin/lean")

    proc = subprocess.run(
        [lean_bin, str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    theorem_count = len(re.findall(r"^\s*theorem\s+", no_comments, flags=re.MULTILINE))
    assert theorem_count >= 8, f"Expected >= 8 theorems, found {theorem_count}"
    print(f"[PASS] Lean 4.36.0 core proofs: {theorem_count} theorems verified, 0 sorry, 0 custom axioms")


def main() -> None:
    verify_f1_guard_band()
    verify_f2_unsync_obs()
    verify_f3_zipf_bvn()
    verify_scale_and_f4_energy()
    verify_optipipe_pd()
    verify_lean4_proofs()
    print("ALL VERIFICATION CHECKS PASSED (sub100us-cpo-moe-pd).")


if __name__ == "__main__":
    main()
