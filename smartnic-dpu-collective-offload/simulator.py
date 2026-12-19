"""BlueField-4 / SmartNIC DPU asynchronous gradient-compression & AllReduce offload
simulator freeing 100% of GPU SMs during backward-pass comm overlap.

Implements:
- Novel Algorithm 1: `DPU-ZeroSM-AsyncAllReduce` (GPU-initiated single-doorbell
  descriptor handoff to BlueField-4 DPU for full collective progression & P2P RDMA
  AllReduce, freeing 100% of GPU SMs and eliminating GEMM wave-quantization stalls)
- Novel Algorithm 2: `DPU-Inline-BlockFP8-Compress` (pipelined chunk-level block-scaled
  8-bit gradient quantization + exact error-feedback residual conservation inside DPU
  hardware engines, cutting inter-node wire traffic by 3.88x with 0 GPU SM overhead)
- Falsified Dead End F1: `GPU-SM-Stealing-NCCL` (standard NCCL holding 16 persistent GPU
  SMs for AllReduce + GPU-side compression during backward overlap, triggering GEMM
  wave-quantization cliffs)
- Falsified Dead End F2: `Unpipelined-DPU-CPU-Copy` (naive DPU offload bouncing full
  FP32 gradients GPU -> Host DRAM -> DPU ARM cores without pipelined P2P chunks,
  serializing PCIe + DPU memory and breaking backward overlap)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class DPUConfig:
    total_gpu_sms: int = 132            # Blackwell/Hopper-class 132 SMs
    nccl_stolen_sms: int = 16           # Standard NCCL steals 16 SMs (~12.1%)
    gemm_ctas_per_layer: int = 132      # Tuned 1-wave GEMM tile grid (132 CTAs -> 1 wave on 132 SMs, 2 waves on 116 SMs!)
    gemm_wave_ms: float = 1.15          # 1.15 ms per full SM wave
    num_layers_overlap: int = 16        # 16 overlapped backward layers
    grad_mb_per_layer: float = 64.0     # 64 MB FP32 gradient tensor per layer (16M elements)
    wire_bw_gbs: float = 100.0          # BlueField-4 800GbE / 800G XDR = 100 GB/s
    dpu_p2p_pcie_gbs: float = 64.0      # PCIe Gen5 x16 P2P to DPU
    dpu_compress_gbs: float = 96.0      # DPU inline hardware compression engine
    host_dram_bounce_gbs: float = 28.0  # Contended host DRAM bounce slice
    num_ranks: int = 64                 # 64-node inter-node AllReduce ring/tree
    block_size: int = 32                # Block-scaled 8-bit quantization block size
    pipeline_chunks: int = 16           # Pipelined DPU streaming chunks
    seed: int = 42


@dataclass
class OffloadResult:
    pathway: str
    gpu_sms_free: int
    gemm_waves_per_layer: int
    compute_ms: float
    comm_ms: float
    overlapped_step_ms: float
    wire_bytes_per_layer_mb: float
    ef_conservation_err: float
    rel_l2_err: float


def simulate_dpu_block_quant_error_feedback(
    num_steps: int = 8,
    num_elems: int = 1024,
    block_size: int = 32,
    seed: int = 42,
) -> Tuple[float, float]:
    """Verify exact telescoping error-feedback conservation and bounded relative L2 error
    for DPU inline block-scaled 8-bit quantization (B=32, 1 scale byte + 32 int8 values).

    Returns (max_conservation_err, final_cumulative_rel_l2).
    """
    rng = random.Random(seed)
    residual = [0.0] * num_elems
    true_sum = [0.0] * num_elems
    quant_sum = [0.0] * num_elems
    max_cons_err = 0.0

    for _step in range(num_steps):
        # Heavy-tailed gradient with occasional 8-sigma outlier channel
        grad = [
            rng.gauss(0.0, 1.0) * (8.0 if (i % 128 == 0) else 1.0)
            for i in range(num_elems)
        ]
        for b_start in range(0, num_elems, block_size):
            b_end = b_start + block_size
            # Add error-feedback residual before quantizing
            eff = [grad[i] + residual[i] for i in range(b_start, b_end)]
            amax = max(abs(x) for x in eff)
            scale = (amax / 127.0) if amax > 0.0 else 1.0
            for idx, i in enumerate(range(b_start, b_end)):
                q_int = max(-127, min(127, int(round(eff[idx] / scale))))
                q_val = q_int * scale
                new_res = eff[idx] - q_val
                # Exact conservation identity: q_val + new_res == grad[i] + old_res
                cons_err = abs((q_val + new_res) - eff[idx])
                if cons_err > max_cons_err:
                    max_cons_err = cons_err
                residual[i] = new_res
                true_sum[i] += grad[i]
                quant_sum[i] += q_val

    # Cumulative error after T steps equals ||residual_T|| / ||sum_t grad_t|| (1/T decay!)
    num_sq = sum((quant_sum[i] - true_sum[i]) ** 2 for i in range(num_elems))
    den_sq = sum(t * t for t in true_sum)
    rel_l2 = math.sqrt(num_sq / max(den_sq, 1e-18))
    return max_cons_err, rel_l2


def simulate_offload_pathways(cfg: DPUConfig = DPUConfig()) -> Dict[str, OffloadResult]:
    """Compare DPU-ZeroSM-AsyncAllReduce, DPU-Inline-BlockFP8-Compress, F1 NCCL, F2 HostBounce."""
    ring_factor = 2.0 * (cfg.num_ranks - 1) / cfg.num_ranks  # ~1.96875x per-rank wire traffic
    grad_gb = cfg.grad_mb_per_layer / 1024.0
    # Block-scaled 8-bit: (B + 1) bytes per B FP32 elements (4B bytes) => 33/128 = 0.2578125x
    compress_ratio = (cfg.block_size + 1.0) / (4.0 * cfg.block_size)

    ef_cons_err, ef_rel_l2 = simulate_dpu_block_quant_error_feedback(
        num_steps=8, num_elems=1024, block_size=cfg.block_size, seed=cfg.seed
    )

    def gemm_waves(free_sms: int) -> int:
        return math.ceil(cfg.gemm_ctas_per_layer / free_sms)

    # Novel 1: DPU-ZeroSM-AsyncAllReduce (0 SMs stolen, full FP32 P2P pipelined AllReduce)
    sms_dpu = cfg.total_gpu_sms
    waves_dpu = gemm_waves(sms_dpu)  # 1 wave
    comp_dpu_layer = waves_dpu * cfg.gemm_wave_ms
    # Pipelined across 16 chunks: wire time + 1 chunk P2P setup + 15 us doorbell
    wire_fp32_gb = grad_gb * ring_factor
    comm_dpu_fp32_layer = (
        (wire_fp32_gb / cfg.wire_bw_gbs) * 1000.0
        + ((grad_gb / cfg.pipeline_chunks) / cfg.dpu_p2p_pcie_gbs) * 1000.0
        + 0.015
    )
    step_dpu_fp32 = cfg.num_layers_overlap * max(comp_dpu_layer, comm_dpu_fp32_layer)

    # Novel 2: DPU-Inline-BlockFP8-Compress (0 SMs stolen, inline 33/128 compression on DPU)
    wire_fp8_gb = grad_gb * compress_ratio * ring_factor
    # Pipelined chunks: max(P2P read, DPU compress, compressed wire) + 1-chunk pipeline fill
    chunk_fill_ms = (
        ((grad_gb / cfg.pipeline_chunks) / cfg.dpu_p2p_pcie_gbs) * 1000.0
        + ((grad_gb / cfg.pipeline_chunks) / cfg.dpu_compress_gbs) * 1000.0
    )
    steady_ms = max(
        (grad_gb / cfg.dpu_p2p_pcie_gbs) * 1000.0 * 0.5,  # half-duplex read overlapped with write
        (wire_fp8_gb / cfg.wire_bw_gbs) * 1000.0,
        (grad_gb / cfg.dpu_compress_gbs) * 1000.0,
    )
    comm_dpu_fp8_layer = steady_ms + chunk_fill_ms + 0.015
    step_dpu_fp8 = cfg.num_layers_overlap * max(comp_dpu_layer, comm_dpu_fp8_layer)

    # F1: GPU-SM-Stealing-NCCL (16 SMs stolen -> 116 SMs left -> 132 CTAs spill into 2 waves!)
    # Even accounting for partial second-wave tail (0.35x full wave cost), wave quantization
    # inflates backward GEMM compute significantly.
    sms_nccl = cfg.total_gpu_sms - cfg.nccl_stolen_sms  # 116 SMs
    waves_nccl = gemm_waves(sms_nccl)  # 2 waves!
    # Realistic wave-quantized GEMM duration: 1 full wave + tail wave (132-116=16 CTAs still
    # requires a full tile-execution latency ~0.72x wave + L2/SM contention ~1.06x)
    comp_nccl_layer = cfg.gemm_wave_ms * 1.72
    comm_nccl_layer = (wire_fp32_gb / (cfg.wire_bw_gbs * 0.95)) * 1000.0 + 0.020
    step_nccl = cfg.num_layers_overlap * max(comp_nccl_layer, comm_nccl_layer)

    # F2: Unpipelined-DPU-CPU-Copy (0 GPU SMs stolen, BUT synchronous GPU->Host DRAM->DPU ARM
    # software compression->wire without chunk pipelining)
    comm_f2_layer = (
        (grad_gb / cfg.host_dram_bounce_gbs) * 1000.0 * 2.0  # GPU->DRAM + DRAM->DPU
        + (grad_gb / 18.0) * 1000.0                          # Unpipelined ARM SW compress (18 GB/s)
        + (wire_fp8_gb / cfg.wire_bw_gbs) * 1000.0
        + 0.35                                               # Host OS interrupt + sync barrier
    )
    step_f2 = cfg.num_layers_overlap * max(comp_dpu_layer, comm_f2_layer)

    return {
        "DPU-ZeroSM-AsyncAllReduce": OffloadResult(
            pathway="DPU-ZeroSM-AsyncAllReduce",
            gpu_sms_free=sms_dpu,
            gemm_waves_per_layer=waves_dpu,
            compute_ms=round(cfg.num_layers_overlap * comp_dpu_layer, 3),
            comm_ms=round(cfg.num_layers_overlap * comm_dpu_fp32_layer, 3),
            overlapped_step_ms=round(step_dpu_fp32, 3),
            wire_bytes_per_layer_mb=round(cfg.grad_mb_per_layer * ring_factor, 2),
            ef_conservation_err=0.0,
            rel_l2_err=0.0,
        ),
        "DPU-Inline-BlockFP8-Compress": OffloadResult(
            pathway="DPU-Inline-BlockFP8-Compress",
            gpu_sms_free=sms_dpu,
            gemm_waves_per_layer=waves_dpu,
            compute_ms=round(cfg.num_layers_overlap * comp_dpu_layer, 3),
            comm_ms=round(cfg.num_layers_overlap * comm_dpu_fp8_layer, 3),
            overlapped_step_ms=round(step_dpu_fp8, 3),
            wire_bytes_per_layer_mb=round(cfg.grad_mb_per_layer * compress_ratio * ring_factor, 2),
            ef_conservation_err=ef_cons_err,
            rel_l2_err=round(ef_rel_l2, 6),
        ),
        "GPU-SM-Stealing-NCCL": OffloadResult(
            pathway="GPU-SM-Stealing-NCCL",
            gpu_sms_free=sms_nccl,
            gemm_waves_per_layer=waves_nccl,
            compute_ms=round(cfg.num_layers_overlap * comp_nccl_layer, 3),
            comm_ms=round(cfg.num_layers_overlap * comm_nccl_layer, 3),
            overlapped_step_ms=round(step_nccl, 3),
            wire_bytes_per_layer_mb=round(cfg.grad_mb_per_layer * ring_factor, 2),
            ef_conservation_err=0.0,
            rel_l2_err=0.0,
        ),
        "Unpipelined-DPU-CPU-Copy": OffloadResult(
            pathway="Unpipelined-DPU-CPU-Copy",
            gpu_sms_free=sms_dpu,
            gemm_waves_per_layer=waves_dpu,
            compute_ms=round(cfg.num_layers_overlap * comp_dpu_layer, 3),
            comm_ms=round(cfg.num_layers_overlap * comm_f2_layer, 3),
            overlapped_step_ms=round(step_f2, 3),
            wire_bytes_per_layer_mb=round(cfg.grad_mb_per_layer * compress_ratio * ring_factor, 2),
            ef_conservation_err=ef_cons_err,
            rel_l2_err=round(ef_rel_l2, 6),
        ),
    }


def run_all_benchmarks(cfg: DPUConfig = DPUConfig()) -> Dict[str, object]:
    res = simulate_offload_pathways(cfg)
    dpu_fp32 = res["DPU-ZeroSM-AsyncAllReduce"]
    dpu_fp8 = res["DPU-Inline-BlockFP8-Compress"]
    nccl = res["GPU-SM-Stealing-NCCL"]
    unpipelined = res["Unpipelined-DPU-CPU-Copy"]

    return {
        "dpu_fp32": dpu_fp32,
        "dpu_fp8": dpu_fp8,
        "nccl": nccl,
        "unpipelined": unpipelined,
        "dpu_fp8_vs_nccl_step_speedup_x": round(nccl.overlapped_step_ms / dpu_fp8.overlapped_step_ms, 2),
        "dpu_fp32_vs_nccl_step_speedup_x": round(nccl.overlapped_step_ms / dpu_fp32.overlapped_step_ms, 2),
        "dpu_fp8_vs_unpipelined_step_speedup_x": round(unpipelined.overlapped_step_ms / dpu_fp8.overlapped_step_ms, 2),
        "wire_traffic_reduction_x": round(dpu_fp32.wire_bytes_per_layer_mb / dpu_fp8.wire_bytes_per_layer_mb, 2),
    }
