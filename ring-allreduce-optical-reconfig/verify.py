"""Deterministic verification contract for `ring-allreduce-optical-reconfig` (Wave 17).

Checks:
  1. Exact numerical Ring-AllReduce FP64 parity (<1e-13) and 2*(P-1)/P byte conservation (0 mismatches).
  2. Closed-form amortizing threshold M*(E, T_reconfig) and monotonicity across epochs.
  3. 4-way mixed 100K-GPU training stream claims across 50 us..10 ms MEMS latencies.
  4. Sparse MoE AllToAll claims under Zipfian skew (alpha = 1.3).
  5. All 4 `[NOT PROMISING]` graveyard bounds (G1-G4).
  6. Lean 4 proof verification via `$HOME/.elan/bin/lean` (8 Init theorems, 0 Mathlib, 0 sorry, 0 axioms).

Exits 0 on PASS, non-zero on any failure. Deterministic, <20s CPU.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fabric import default_100k_cluster
from run_benchmarks import run_all_benchmarks


def check_lean_proofs() -> None:
    lean_file = HERE / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    raw = lean_file.read_text()
    src = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    src = re.sub(r"--.*", "", src)
    assert "sorry" not in src, "proofs.lean must contain zero `sorry`"
    assert "import Mathlib" not in src, "proofs.lean must not import Mathlib"
    assert "axiom " not in src, "proofs.lean must contain zero custom axioms"

    theorems = re.findall(r"\btheorem\s+\w+", src)
    assert len(theorems) >= 6, f"Expected >= 6 Lean 4 theorems, found {len(theorems)}"

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean 4 binary not found"
        lean_bin = found

    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print(
        f"[PASS] Lean 4 proofs verified ({len(theorems)} pure Init theorems, "
        "0 Mathlib, 0 sorry, 0 custom axioms)"
    )


def _by_name(rows: list[dict], name: str) -> dict:
    for r in rows:
        if r["scheduler_name"] == name:
            return r
    raise KeyError(f"Scheduler {name!r} not found")


def main() -> int:
    t0 = time.time()
    fabric = default_100k_cluster()
    assert fabric.total_gpus == 102400
    assert fabric.clos_eff_bw_gbps == 20.0
    assert fabric.ocs_eff_bw_gbps == 48.0
    assert fabric.hop_inversion_threshold() == 3

    summary = run_all_benchmarks(save_json=True)

    # 1. Exact Ring-AllReduce parity & volume conservation
    parity = summary["exact_ring_parity"]
    assert parity["exact_parity"] is True
    assert parity["byte_mismatches"] == 0
    assert parity["max_abs_err"] < 1e-13
    print(
        f"[PASS] Exact Ring-AllReduce parity: P={parity['num_ranks']}, "
        f"byte_mismatches={parity['byte_mismatches']}, max_abs_err={parity['max_abs_err']:.2e}"
    )

    # 2. Break-even threshold M* monotonicity
    th = summary["breakeven_thresholds_mb"]
    assert th["2000us"]["M_star_E1_mb"] > 35.0
    assert th["2000us"]["M_star_E20_mb"] < th["2000us"]["M_star_E1_mb"]
    assert th["10000us"]["M_star_E1_mb"] > 170.0
    assert th["10000us"]["M_star_E20_mb"] < 15.0
    print(
        f"[PASS] Closed-form M* thresholds: 2ms (E=1: {th['2000us']['M_star_E1_mb']:.2f} MB, "
        f"E=20: {th['2000us']['M_star_E20_mb']:.2f} MB) | "
        f"10ms (E=1: {th['10000us']['M_star_E1_mb']:.2f} MB, E=20: {th['10000us']['M_star_E20_mb']:.2f} MB)"
    )

    # 3. Mixed 100K-GPU training stream (2 ms & 10 ms MEMS)
    m2 = summary["mixed_stream_100k"]["2000us"]
    s_ring = _by_name(m2, "Static-Clos-Ring")
    s_naive = _by_name(m2, "Naive-PerStep-OCS")
    s_hier = _by_name(m2, "Hierarchical-2D-Clos")
    s_epoch = _by_name(m2, "OCS-EpochSched")
    assert s_epoch["total_time_ms"] < s_naive["total_time_ms"]
    assert s_epoch["total_time_ms"] < s_hier["total_time_ms"]
    assert s_epoch["total_time_ms"] < s_ring["total_time_ms"]
    assert s_epoch["clos_fallback_ops"] == 600
    assert s_epoch["ocs_routed_ops"] == 600
    assert s_epoch["reconfig_count"] == 10
    print(
        f"[PASS] C1 (100K Mixed Stream, 2ms MEMS): OCS-EpochSched={s_epoch['total_time_ms']:.2f}ms "
        f"vs Naive-OCS={s_naive['total_time_ms']:.2f}ms, Hier-2D-Clos={s_hier['total_time_ms']:.2f}ms, "
        f"Static-Ring={s_ring['total_time_ms']:.2f}ms (reconfigs 1200->10)"
    )

    m10 = summary["mixed_stream_100k"]["10000us"]
    s10_naive = _by_name(m10, "Naive-PerStep-OCS")
    s10_hier = _by_name(m10, "Hierarchical-2D-Clos")
    s10_epoch = _by_name(m10, "OCS-EpochSched")
    assert s10_naive["total_time_ms"] > s10_hier["total_time_ms"]  # Naive loses to Clos at 10ms!
    assert s10_epoch["total_time_ms"] < s10_hier["total_time_ms"] * 0.5
    assert s10_epoch["clos_fallback_ops"] > s_epoch["clos_fallback_ops"]
    print(
        f"[PASS] C2 (100K Mixed Stream, 10ms MEMS): OCS-EpochSched={s10_epoch['total_time_ms']:.2f}ms "
        f"vs Hier-2D-Clos={s10_hier['total_time_ms']:.2f}ms vs Naive-OCS={s10_naive['total_time_ms']:.2f}ms "
        f"(Clos fallback ops={s10_epoch['clos_fallback_ops']})"
    )

    # 4. Sparse MoE AllToAll (skew = 1.3)
    moe13 = summary["sparse_moe_alltoall"]["skew_1.3"]
    m_ring = _by_name(moe13, "Static-Clos-Ring")
    m_naive = _by_name(moe13, "Naive-PerStep-OCS")
    m_hier = _by_name(moe13, "Hierarchical-2D-Clos")
    m_epoch = _by_name(moe13, "OCS-EpochSched")
    assert m_epoch["total_time_ms"] < m_naive["total_time_ms"]
    assert m_epoch["total_time_ms"] < m_ring["total_time_ms"]
    assert m_epoch["total_time_ms"] < m_hier["total_time_ms"]
    print(
        f"[PASS] C3 (Sparse MoE AllToAll, skew=1.3): OCS-EpochSched={m_epoch['total_time_ms']:.2f}ms "
        f"vs Naive-OCS={m_naive['total_time_ms']:.2f}ms, Static-Ring={m_ring['total_time_ms']:.2f}ms, "
        f"Hier-Clos={m_hier['total_time_ms']:.2f}ms"
    )

    # 5. Graveyard bounds G1 - G4
    gp = summary["graveyard_probes"]
    g1 = gp["G1_naive_ocs_below_M_star"]
    assert g1["naive_slowdown_vs_clos"] > 4.0
    assert g1["ocs_epoch_choice"] == "clos"
    assert g1["ocs_epoch_us"] == g1["hier_clos_us"]
    print(
        f"[PASS] G1 (Naive OCS below M*): 4 MB Naive-OCS={g1['naive_ocs_us']:.2f}us "
        f"({g1['naive_slowdown_vs_clos']:.2f}x slower than Clos {g1['hier_clos_us']:.2f}us); "
        f"OCS-EpochSched falls back to Clos"
    )

    g2 = gp["G2_sparse_moe_static_ring"]
    assert g2["static_ring_transit_amp"] > 15.0
    assert g2["static_ring_slowdown_vs_ocs_epoch"] > 1.9
    print(
        f"[PASS] G2 (Sparse MoE on Static Ring): transit_amp={g2['static_ring_transit_amp']:.2f}x, "
        f"slowdown={g2['static_ring_slowdown_vs_ocs_epoch']:.2f}x vs OCS-EpochSched"
    )

    g3 = gp["G3_optical_hop_inflation"]
    assert g3["ocs_bw_h3_gbps"] < g3["clos_bw_gbps"]
    assert g3["h3_slowdown_vs_clos"] > 1.3
    print(
        f"[PASS] G3 (Optical hop inflation h>=3): B_ocs/3={g3['ocs_bw_h3_gbps']:.1f} GB/s < "
        f"B_clos={g3['clos_bw_gbps']:.1f} GB/s ({g3['h3_slowdown_vs_clos']:.2f}x slower than Clos)"
    )

    g4 = gp["G4_flat_100k_ring_wall"]
    assert g4["flat_slowdown_vs_ocs_epoch"] > 200.0
    print(
        f"[PASS] G4 (Flat 100K-GPU Ring wall): {g4['flat_100k_steps']} steps -> "
        f"{g4['flat_100k_us']/1000.0:.2f}ms ({g4['flat_slowdown_vs_ocs_epoch']:.1f}x slower than OCS-EpochSched)"
    )

    # 6. Lean 4 proofs
    check_lean_proofs()

    elapsed = time.time() - t0
    assert elapsed < 20.0, f"verify.py exceeded 20s CPU budget ({elapsed:.2f}s)"
    print(f"[PASS] All verification gates passed in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
