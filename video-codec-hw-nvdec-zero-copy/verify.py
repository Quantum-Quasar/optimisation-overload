"""Deterministic verification entrypoint for video-codec-hw-nvdec-zero-copy."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from simulator import evaluate_all_pathways, simulate_ring_pool_indices, verify_nv12_rgb_parity


def main() -> int:
    # 1. Exact BT.709 NV12->RGB FP64 parity & ring pool bounds
    color_err = verify_nv12_rgb_parity(height=32, width=32, seed=123)
    assert color_err < 1e-13, f"BT.709 NV12->RGB FP64 parity failed: {color_err}"
    assert simulate_ring_pool_indices(num_ops=10000, ring_capacity=64) == 0

    # 2. Pathway benchmark verification (deterministic, no wall-clock assertions)
    res = evaluate_all_pathways(num_videos=16, gops_per_video=4, gop_size=60, num_requests=512, seed=42)
    cpu = res["CPU-FFmpeg-PCIe-SyncLoader"]
    naive_nvdec = res["Naive-RandomSeek-PerFrame-NVDEC"]
    unpooled = res["Unpooled-PerClip-CudaMalloc-NVDEC"]
    zc_ring = res["NVDEC-ZeroCopy-RingPool"]
    gop_sched = res["GOP-Coalesced-Keyframe-Scheduler"]

    # Novel 1: NVDEC-ZeroCopy-RingPool
    assert zc_ring.cuda_malloc_calls == 0
    assert zc_ring.color_rel_l2_error < 1e-13
    speedup_zc_vs_cpu = cpu.decode_pipeline_ms / zc_ring.decode_pipeline_ms
    pcie_red_zc_vs_cpu = cpu.pcie_transfer_mb / zc_ring.pcie_transfer_mb
    assert speedup_zc_vs_cpu > 8.0, f"Expected >8x pipeline speedup vs CPU, got {speedup_zc_vs_cpu:.2f}x"
    assert pcie_red_zc_vs_cpu > 3.5, f"Expected >3.5x PCIe reduction vs CPU, got {pcie_red_zc_vs_cpu:.2f}x"

    # Novel 2: GOP-Coalesced-Keyframe-Scheduler
    assert gop_sched.multiset_mismatches == 0
    assert gop_sched.cuda_malloc_calls == 0
    assert gop_sched.gpu_utilization >= 0.99, f"Expected ~100% GPU util, got {gop_sched.gpu_utilization:.4f}"
    amp_red_vs_naive = naive_nvdec.decode_amplification / gop_sched.decode_amplification
    pcie_red_gop_vs_cpu = cpu.pcie_transfer_mb / gop_sched.pcie_transfer_mb
    speedup_gop_vs_cpu = cpu.decode_pipeline_ms / gop_sched.decode_pipeline_ms
    speedup_gop_vs_naive = naive_nvdec.decode_pipeline_ms / gop_sched.decode_pipeline_ms
    assert amp_red_vs_naive > 4.5, f"Expected >4.5x decode amp reduction, got {amp_red_vs_naive:.2f}x"
    assert pcie_red_gop_vs_cpu > 12.0, f"Expected >12x PCIe reduction vs CPU, got {pcie_red_gop_vs_cpu:.2f}x"
    assert speedup_gop_vs_cpu > 30.0, f"Expected >30x pipeline speedup vs CPU, got {speedup_gop_vs_cpu:.2f}x"
    assert unpooled.decode_pipeline_ms > gop_sched.decode_pipeline_ms and unpooled.gpu_utilization < 0.90

    # 3. Validate canonical v1 claim.json schema
    claim_path = os.path.join(LAB_DIR, "claim.json")
    with open(claim_path, "r", encoding="utf-8") as f:
        claim = json.load(f)
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "video-codec-hw-nvdec-zero-copy"
    assert len(claim["claims"]) >= 4

    # 4. Verify Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, os.path.join(LAB_DIR, "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print(
        f"PASS: video-codec-hw-nvdec-zero-copy | BT709_rel_L2={color_err:.2e} | mismatches=0 | "
        f"GOP_vs_CPU={speedup_gop_vs_cpu:.2f}x | GOP_vs_NaiveNVDEC={speedup_gop_vs_naive:.2f}x | "
        f"decode_amp={gop_sched.decode_amplification:.2f}x(vs {naive_nvdec.decode_amplification:.2f}x) | "
        f"PCIe_red={pcie_red_gop_vs_cpu:.2f}x | GPU_util={gop_sched.gpu_utilization*100:.1f}%"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
