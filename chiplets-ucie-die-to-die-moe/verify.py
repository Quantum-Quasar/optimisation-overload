"""Deterministic verification contract for chiplets-ucie-die-to-die-moe."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    ChipletArchConfig,
    compute_profile_stats,
    generate_zipf_coact_routing,
    place_experts_corner_zipf,
    place_experts_modulo,
    place_experts_shoreline_coact,
    simulate_chiplet_moe,
    verify_functional_parity_fp64,
)


def main() -> int:
    cfg = ChipletArchConfig()
    # 1. Exact FP64 functional parity
    max_abs_err = verify_functional_parity_fp64()
    assert max_abs_err < 1e-12, f"FP64 parity failed: {max_abs_err}"

    # 2. Generate deterministic Zipfian co-activated workload (B=128, alpha=1.2)
    routes, _, src_chiplets = generate_zipf_coact_routing(
        batch_size=128, num_experts=cfg.num_experts, top_k=cfg.top_k, alpha=1.2, seed=42
    )
    pop, coact = compute_profile_stats(routes, cfg.num_experts)

    # Placements
    map_coact = place_experts_shoreline_coact(cfg, pop, coact)
    map_corner = place_experts_corner_zipf(cfg)
    map_mod = place_experts_modulo(cfg)

    # Novel combined: UCIe-Shoreline-CoActPlace + UCIe-TokenCoalesce-AllToAll (Adv Pkg)
    res_novel = simulate_chiplet_moe(
        cfg, routes, src_chiplets, map_coact,
        dedup_tokens=True, overlap_comm_compute=True, use_advanced_pkg=True,
    )
    res_coact_nodedup = simulate_chiplet_moe(
        cfg, routes, src_chiplets, map_coact,
        dedup_tokens=False, overlap_comm_compute=False, use_advanced_pkg=True,
    )
    # Baseline 1: Corner-Zipf skew-blind placement (no dedup, no overlap)
    res_corner = simulate_chiplet_moe(
        cfg, routes, src_chiplets, map_corner,
        dedup_tokens=False, overlap_comm_compute=False, use_advanced_pkg=True,
    )
    # Baseline 2: Modulo sharding without dedup or overlap
    res_mod = simulate_chiplet_moe(
        cfg, routes, src_chiplets, map_mod,
        dedup_tokens=False, overlap_comm_compute=False, use_advanced_pkg=True,
    )
    # Baseline 3: Standard Package UCIe without dedup or overlap
    res_std_pkg = simulate_chiplet_moe(
        cfg, routes, src_chiplets, map_mod,
        dedup_tokens=False, overlap_comm_compute=False, use_advanced_pkg=False,
    )

    assert res_novel["coact_colocation_rate"] > 0.30
    assert res_mod["coact_colocation_rate"] < 0.15
    assert res_novel["dedup_saved_transfers"] >= 40
    assert res_novel["max_link_bytes"] < res_corner["max_link_bytes"]
    assert res_novel["max_link_bytes"] < res_mod["max_link_bytes"]
    assert res_novel["total_us"] < res_corner["total_us"]
    assert res_novel["total_us"] < res_mod["total_us"]
    assert res_novel["total_us"] < res_std_pkg["total_us"]
    assert res_novel["ucie_energy_uj"] < res_mod["ucie_energy_uj"]
    assert res_novel["ucie_energy_uj"] < res_std_pkg["ucie_energy_uj"]

    # 3. Lean 4 proof check
    lean_bin = Path("/usr/bin/lean")
    lean_ok = False
    if lean_bin.exists():
        proc = subprocess.run(
            [str(lean_bin), str(LAB_DIR / "proofs.lean")],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"
        lean_ok = True

    metrics = {
        "fp64_max_abs_err": max_abs_err,
        "novel_total_us": round(res_novel["total_us"], 4),
        "novel_comm_us": round(res_novel["comm_us"], 4),
        "novel_compute_us": round(res_novel["compute_us"], 4),
        "novel_max_link_kb": round(res_novel["max_link_bytes"] / 1024.0, 2),
        "novel_coact_colocation_rate": round(res_novel["coact_colocation_rate"], 4),
        "novel_dedup_saved_transfers": int(res_novel["dedup_saved_transfers"]),
        "novel_energy_uj": round(res_novel["ucie_energy_uj"], 4),
        "corner_total_us": round(res_corner["total_us"], 4),
        "corner_max_link_kb": round(res_corner["max_link_bytes"] / 1024.0, 2),
        "mod_total_us": round(res_mod["total_us"], 4),
        "mod_max_link_kb": round(res_mod["max_link_bytes"] / 1024.0, 2),
        "mod_coact_colocation_rate": round(res_mod["coact_colocation_rate"], 4),
        "mod_energy_uj": round(res_mod["ucie_energy_uj"], 4),
        "std_pkg_total_us": round(res_std_pkg["total_us"], 4),
        "std_pkg_comm_us": round(res_std_pkg["comm_us"], 4),
        "std_pkg_energy_uj": round(res_std_pkg["ucie_energy_uj"], 4),
        "speedup_vs_corner": round(res_corner["total_us"] / res_novel["total_us"], 3),
        "speedup_vs_mod": round(res_mod["total_us"] / res_novel["total_us"], 3),
        "speedup_vs_std_pkg": round(res_std_pkg["total_us"] / res_novel["total_us"], 3),
        "link_load_reduction_vs_mod_pct": round(
            100.0 * (1.0 - res_novel["max_link_bytes"] / res_mod["max_link_bytes"]), 2
        ),
        "energy_reduction_vs_std_pkg_x": round(
            res_std_pkg["ucie_energy_uj"] / res_novel["ucie_energy_uj"], 2
        ),
        "coact_nodedup_max_link_kb": round(res_coact_nodedup["max_link_bytes"] / 1024.0, 2),
        "lean4_verified": lean_ok,
    }
    print("PASS: chiplets-ucie-die-to-die-moe")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
