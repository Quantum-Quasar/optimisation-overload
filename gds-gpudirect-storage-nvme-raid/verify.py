"""Deterministic verification entrypoint for `gds-gpudirect-storage-nvme-raid/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import StorageConfig, run_all_benchmarks


def verify_lean() -> None:
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_file = LAB_DIR / "proofs.lean"
    if not Path(lean_bin).exists():
        raise RuntimeError("Lean 4 binary not found")
    res = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{res.stdout}\n{res.stderr}")
    text = proofs_file.read_text()
    assert "sorry" not in text.split("-/")[-1], "Found sorry in proofs.lean"
    assert "axiom " not in text, "Found custom axiom in proofs.lean"


def main() -> int:
    verify_lean()
    res = run_all_benchmarks(StorageConfig())
    gds0 = res["gds_raid0"]
    gds5 = res["gds_raid5"]
    posix = res["posix"]
    unaligned = res["unaligned"]

    # Gate 1: Bit-exact GPU HBM RAID-5 XOR recovery
    assert res["xor_mismatches"] == 0
    assert res["xor_words"] == 64
    assert gds0.cpu_bounce_mb == 0.0
    assert gds5.cpu_bounce_mb == 0.0

    # Gate 2: Novel 1 & 2 strictly beat F1 (POSIX-PageCache-Bounce)
    assert res["gds0_vs_posix_bw_speedup_x"] >= 4.0
    assert res["gds0_vs_posix_step_speedup_x"] >= 4.0
    assert res["gds5_vs_posix_step_speedup_x"] >= 4.0
    assert posix.cpu_bounce_mb == 1536.0

    # Gate 3: Novel 1 strictly beats F2 (Unaligned-Random-4KB-GDS)
    assert res["gds0_vs_unaligned_bw_speedup_x"] >= 8.0
    assert res["gds0_vs_unaligned_step_speedup_x"] >= 8.0
    assert unaligned.read_amplification > 3.0

    print("PASS: gds-gpudirect-storage-nvme-raid")
    print(f"  RAID-5 GPU XOR Recovery: {res['xor_words']}/64 words, {res['xor_mismatches']} mismatches")
    print(f"  GDS-StripeAligned-ZeroCopy: bw={gds0.effective_bw_gbs} GB/s, io={gds0.io_time_ms} ms, step={gds0.step_time_ms} ms, cpu_bounce={gds0.cpu_bounce_mb} MB")
    print(f"  GDS-RAID5-Degraded-GPUXor:  bw={gds5.effective_bw_gbs} GB/s, io={gds5.io_time_ms} ms, step={gds5.step_time_ms} ms, cpu_bounce={gds5.cpu_bounce_mb} MB")
    print(f"  POSIX-PageCache-Bounce:     bw={posix.effective_bw_gbs} GB/s, io={posix.io_time_ms} ms, step={posix.step_time_ms} ms, cpu_bounce={posix.cpu_bounce_mb} MB")
    print(f"  Unaligned-Random-4KB-GDS:   bw={unaligned.effective_bw_gbs} GB/s, io={unaligned.io_time_ms} ms, step={unaligned.step_time_ms} ms, read_amp={unaligned.read_amplification}x")
    print(f"  GDS-0 vs POSIX:     {res['gds0_vs_posix_bw_speedup_x']}x BW, {res['gds0_vs_posix_step_speedup_x']}x step")
    print(f"  GDS-0 vs Unaligned: {res['gds0_vs_unaligned_bw_speedup_x']}x BW, {res['gds0_vs_unaligned_step_speedup_x']}x step")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
