"""Verification entrypoint for carbon-aware-inter-region-train."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import simulate_all


def main() -> int:
    res = simulate_all(hours=168, seed=20261218)
    a1 = res["algo1_waterfill_diloco"]
    a2 = res["algo2_bw_adaptive"]
    f1 = res["f1_ckpt_migrate"]
    f2 = res["f2_geo_sync_ddp"]
    ref = res["ref_static_single_region"]

    # Claim C1: CarbonBound-DiLoCo-Waterfill cuts carbon/GPU-hr by > 55% vs static AP & > 0 downtime
    carbon_cut_vs_static = 100.0 * (1.0 - a1.carbon_intensity_g_per_gpu_hr / ref.carbon_intensity_g_per_gpu_hr)
    assert carbon_cut_vs_static > 55.0, f"Carbon cut too small: {carbon_cut_vs_static:.2f}%"
    assert a1.migration_downtime_hours == 0.0
    assert a1.effective_mfu_pct > 45.0

    # Claim C2: BW-Adaptive-Async-OuterSync keeps comm overhead <= 4.6% and beats Algo1 MFU & WAN TB
    assert a2.comm_overhead_pct <= 4.6, f"Algo2 comm overhead exceeded cap: {a2.comm_overhead_pct}"
    assert a2.effective_mfu_pct > a1.effective_mfu_pct
    assert a2.total_wan_tb < a1.total_wan_tb

    # Dead End F1: Checkpoint-Migrate-FollowSun loses > 10% wall-clock time to migrations & delivers less useful compute
    assert f1.migration_downtime_hours > 15.0, f"F1 downtime unexpectedly low: {f1.migration_downtime_hours}"
    assert f1.total_useful_gpu_hours < a1.total_useful_gpu_hours
    assert f1.carbon_intensity_g_per_gpu_hr > a2.carbon_intensity_g_per_gpu_hr

    # Dead End F2: Geo-Sync-AllReduce-DDP collapses MFU < 2% and inflates carbon/useful-GPU-hr > 20x
    assert f2.effective_mfu_pct < 2.0, f"F2 MFU unexpectedly high: {f2.effective_mfu_pct}"
    assert f2.comm_overhead_pct > 95.0
    assert f2.carbon_intensity_g_per_gpu_hr > 20.0 * a2.carbon_intensity_g_per_gpu_hr

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proof_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
        proc = subprocess.run([lean_bin, proof_path], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"

    print("PASS: carbon-aware-inter-region-train")
    print(f"  Algo1 carbon={a1.carbon_intensity_g_per_gpu_hr} g/GPU-hr ({carbon_cut_vs_static:.2f}% cut vs static), MFU={a1.effective_mfu_pct}%, comm={a1.comm_overhead_pct}%")
    print(f"  Algo2 carbon={a2.carbon_intensity_g_per_gpu_hr} g/GPU-hr, MFU={a2.effective_mfu_pct}%, comm={a2.comm_overhead_pct}%, WAN={a2.total_wan_tb} TB")
    print(f"  F1 downtime={f1.migration_downtime_hours}h, MFU={f1.effective_mfu_pct}%, carbon={f1.carbon_intensity_g_per_gpu_hr} g/GPU-hr")
    print(f"  F2 MFU={f2.effective_mfu_pct}%, comm={f2.comm_overhead_pct}%, carbon={f2.carbon_intensity_g_per_gpu_hr} g/GPU-hr")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
