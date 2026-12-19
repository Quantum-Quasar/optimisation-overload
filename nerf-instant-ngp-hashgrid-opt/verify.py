"""Deterministic verification entrypoint for nerf-instant-ngp-hashgrid-opt."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from simulator import evaluate_all_pathways, verify_morton_exact_parity


def main() -> int:
    # 1. Exact Morton bijection & FP64 trilinear parity
    rel_err, mismatches = verify_morton_exact_parity(seed=42)
    assert mismatches == 0, f"Morton roundtrip mismatches: {mismatches}"
    assert rel_err < 1e-13, f"Morton parity failed: rel_err={rel_err}"

    # 2. Pathway benchmark verification (deterministic, no wall-clock assertions)
    res = evaluate_all_pathways(num_rays=512, steps_per_ray=16, table_size=16384, l2_capacity_lines=256, seed=42)
    naive = res["Naive-Unsorted-Uniform-RayMarch"]
    rm = res["RowMajor-PrimeXOR-HashOnly"]
    nn = res["Lossy-NearestNeighbor-Lookup"]
    morton = res["Morton-ZOrder-Occupancy-RayBatcher"]
    tiled = res["CoarseDense-FineTiled-HashGrid"]

    # Novel 1: Morton-ZOrder-Occupancy-RayBatcher
    assert morton.rel_l2_error < 1e-13
    assert morton.empty_skip_ratio > 0.85
    l2_red_morton_vs_rm = rm.l2_misses / morton.l2_misses
    l2_red_morton_vs_naive = naive.l2_misses / morton.l2_misses
    assert l2_red_morton_vs_rm > 1.50, f"Expected >1.5x L2 miss reduction vs RowMajor, got {l2_red_morton_vs_rm:.2f}x"
    assert l2_red_morton_vs_naive > 15.0, f"Expected >15x L2 miss reduction vs Naive, got {l2_red_morton_vs_naive:.2f}x"

    # Novel 2: CoarseDense-FineTiled-HashGrid
    assert tiled.rel_l2_error < 1e-13
    assert tiled.coarse_collisions == 0, f"Expected 0 coarse collisions, got {tiled.coarse_collisions}"
    assert rm.coarse_collisions > 7000
    l2_red_tiled_vs_rm = rm.l2_misses / tiled.l2_misses
    l2_red_tiled_vs_naive = naive.l2_misses / tiled.l2_misses
    frame_speedup_vs_naive = naive.est_frame_ms / tiled.est_frame_ms
    assert l2_red_tiled_vs_rm > 2.10, f"Expected >2.1x L2 miss reduction vs RowMajor, got {l2_red_tiled_vs_rm:.2f}x"
    assert l2_red_tiled_vs_naive > 21.0, f"Expected >21x L2 miss reduction vs Naive, got {l2_red_tiled_vs_naive:.2f}x"
    assert tiled.est_frame_ms < 1.0, f"Expected sub-ms frame time, got {tiled.est_frame_ms:.3f}ms"

    # Falsified baseline 3: Lossy-NearestNeighbor-Lookup
    assert nn.rel_l2_error > 1.0
    assert nn.psnr_db < 15.0

    # 3. Validate canonical v1 claim.json schema
    claim_path = os.path.join(LAB_DIR, "claim.json")
    with open(claim_path, "r", encoding="utf-8") as f:
        claim = json.load(f)
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "nerf-instant-ngp-hashgrid-opt"
    assert len(claim["claims"]) >= 4

    # 4. Verify Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, os.path.join(LAB_DIR, "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print(
        f"PASS: nerf-instant-ngp-hashgrid-opt | FP64_rel_L2={rel_err:.2e} | "
        f"Morton_L2_red={l2_red_morton_vs_rm:.2f}x(vsRM)/{l2_red_morton_vs_naive:.2f}x(vsNaive) | "
        f"Tiled_L2_red={l2_red_tiled_vs_rm:.2f}x(vsRM)/{l2_red_tiled_vs_naive:.2f}x(vsNaive) | "
        f"coarse_coll={tiled.coarse_collisions} (vs {rm.coarse_collisions}) | "
        f"frame={tiled.est_frame_ms:.3f}ms ({frame_speedup_vs_naive:.2f}x vs Naive)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
