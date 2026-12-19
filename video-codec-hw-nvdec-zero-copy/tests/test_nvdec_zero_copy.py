"""Unit and numerical-parity tests for video-codec-hw-nvdec-zero-copy."""

import os
import sys

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from simulator import (
    evaluate_all_pathways,
    generate_video_requests,
    schedule_gop_coalesced,
    simulate_ring_pool_indices,
    verify_nv12_rgb_parity,
)


def test_nv12_to_rgb_bt709_exact_fp64_parity():
    rel_err = verify_nv12_rgb_parity(height=32, width=32, seed=123)
    assert rel_err < 1e-13, f"Expected exact BT.709 FP64 parity <1e-13, got {rel_err}"


def test_gop_coalesced_scheduler_multiset_conservation():
    reqs = generate_video_requests(num_videos=16, gops_per_video=4, gop_size=60, num_requests=512, seed=42)
    sched, decoded, mismatches = schedule_gop_coalesced(reqs)
    assert len(sched) == len(reqs)
    assert mismatches == 0
    # Upper bound: at most num_videos * gops_per_video * gop_size decoded frames
    assert decoded <= 16 * 4 * 60


def test_ring_pool_zero_oob_accesses():
    assert simulate_ring_pool_indices(num_ops=10000, ring_capacity=64) == 0


def test_gop_coalesced_beats_cpu_and_naive_nvdec():
    res = evaluate_all_pathways(num_requests=512, seed=42)
    cpu = res["CPU-FFmpeg-PCIe-SyncLoader"]
    naive_nvdec = res["Naive-RandomSeek-PerFrame-NVDEC"]
    zc_ring = res["NVDEC-ZeroCopy-RingPool"]
    gop_sched = res["GOP-Coalesced-Keyframe-Scheduler"]

    assert gop_sched.multiset_mismatches == 0
    assert gop_sched.cuda_malloc_calls == 0
    assert zc_ring.cuda_malloc_calls == 0
    # Decode amplification cut drastically vs naive random seek
    assert naive_nvdec.decode_amplification > 25.0
    assert gop_sched.decode_amplification < 8.0
    # PCIe traffic reduced >10x vs raw RGB24 CPU loader
    assert cpu.pcie_transfer_mb > 10.0 * gop_sched.pcie_transfer_mb
    # GPU utilization kept high (>95%) vs starved CPU loader (<10%) and naive NVDEC (<30%)
    assert gop_sched.gpu_utilization >= 0.95
    assert cpu.gpu_utilization < 0.10
    assert naive_nvdec.gpu_utilization < 0.30


def test_unpooled_cudamalloc_incurs_overhead_vs_ring_pool():
    res = evaluate_all_pathways(num_requests=512, seed=42)
    unpooled = res["Unpooled-PerClip-CudaMalloc-NVDEC"]
    gop_sched = res["GOP-Coalesced-Keyframe-Scheduler"]
    assert unpooled.cuda_malloc_calls == 512
    assert gop_sched.cuda_malloc_calls == 0
    assert unpooled.decode_pipeline_ms > gop_sched.decode_pipeline_ms
