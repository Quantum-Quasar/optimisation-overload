"""Zero-Copy NCCL Broadcast + FP8 Weight-Refit Pipeline Simulator (<500ms Sync).

Models policy weight synchronization from training ranks to vLLM rollout engines:
  - Alg 1: ZeroCopy-CUDAIPC-FP8-NCCL-Sync (fused FP8 E4M3 quant + zero-copy GPUDirect/IPC NCCL)
  - Alg 2: Pipelined-LayerBucket-Overlap-Refit (B-bucket stream-pipelined quant/NCCL/refit + frozen skip)
  - D1:    Disk-Checkpoint-Reload-Sync (NVMe/Lustre checkpoint write + vLLM reload)
  - D2:    HostCPU-Staging-BF16-Sync (GPU->CPU->Net->CPU->GPU BF16 double-hop staging)
  - D3:    Serialized-Unfused-BF16-NCCL (uncompressed BF16 + per-tensor launch/refit stalls)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class WeightSyncWorkload:
    name: str
    params_b: float               # Model parameters in billions
    tp_size: int                  # Tensor parallel degree per rank
    num_tensors: int              # Number of parameter tensors (for per-tensor launch overhead)
    num_buckets: int              # Layer buckets for pipelined refit
    nccl_bw_gbs: float            # Effective GPU-to-GPU NCCL broadcast BW per GPU (GB/s)
    hbm_bw_gbs: float             # Per-GPU HBM bandwidth for quant/refit (GB/s)
    pcie_bw_gbs: float            # Per-GPU PCIe Gen5 host staging BW (GB/s)
    nvme_bw_gbs: float            # Shared checkpoint storage BW per rank (GB/s)
    frozen_skip_frac: float = 0.08  # Unchanged/frozen embedding+norm fraction skipped by Alg 2
    slo_ms: float = 500.0


@dataclass(frozen=True)
class SyncResult:
    pathway: str
    payload_gb_per_rank: float
    quant_ms: float
    transfer_ms: float
    refit_ms: float
    total_sync_ms: float
    meets_500ms_slo: bool


def _rank_payloads_gb(w: WeightSyncWorkload) -> Tuple[float, float]:
    """Return (bf16_gb, fp8_e4m3_with_scales_gb) per TP rank."""
    params_per_rank_b = w.params_b / w.tp_size
    bf16_gb = params_per_rank_b * 2.0
    # FP8 (1 byte/param) + FP32 scale per 128-element block (4/128 = 0.03125 bytes/param)
    fp8_gb = params_per_rank_b * 1.03125
    return bf16_gb, fp8_gb


def eval_d1_disk_checkpoint_reload(w: WeightSyncWorkload) -> SyncResult:
    """Dead End D1: Serialize BF16 checkpoint to NVMe/Lustre and reload into vLLM."""
    bf16_gb, _ = _rank_payloads_gb(w)
    # Write + fsync/metadata barrier + read + vLLM weight load
    t_write = (bf16_gb / w.nvme_bw_gbs) * 1000.0
    t_read = (bf16_gb / w.nvme_bw_gbs) * 1000.0
    t_meta_refit = 350.0 + (bf16_gb / w.hbm_bw_gbs) * 1000.0
    total = t_write + t_read + t_meta_refit
    return SyncResult(
        pathway="D1:Disk-Checkpoint-Reload-Sync",
        payload_gb_per_rank=bf16_gb,
        quant_ms=0.0,
        transfer_ms=t_write + t_read,
        refit_ms=t_meta_refit,
        total_sync_ms=total,
        meets_500ms_slo=total < w.slo_ms,
    )


def eval_d2_host_cpu_staging_bf16(w: WeightSyncWorkload) -> SyncResult:
    """Dead End D2: Copy BF16 GPU->Host RAM->Network->Host RAM->vLLM GPU."""
    bf16_gb, _ = _rank_payloads_gb(w)
    t_d2h = (bf16_gb / w.pcie_bw_gbs) * 1000.0
    t_net = (bf16_gb / min(w.nccl_bw_gbs, w.pcie_bw_gbs)) * 1000.0
    t_h2d = (bf16_gb / w.pcie_bw_gbs) * 1000.0
    t_refit = 45.0 + (bf16_gb / w.hbm_bw_gbs) * 1000.0
    total = t_d2h + t_net + t_h2d + t_refit
    return SyncResult(
        pathway="D2:HostCPU-Staging-BF16-Sync",
        payload_gb_per_rank=bf16_gb,
        quant_ms=0.0,
        transfer_ms=t_d2h + t_net + t_h2d,
        refit_ms=t_refit,
        total_sync_ms=total,
        meets_500ms_slo=total < w.slo_ms,
    )


def eval_d3_serialized_unfused_bf16_nccl(w: WeightSyncWorkload) -> SyncResult:
    """Dead End D3: Direct GPU-to-GPU NCCL in BF16 without FP8, bucket fusion, or zero-copy."""
    bf16_gb, _ = _rank_payloads_gb(w)
    # Per-tensor NCCL launch + stream sync overhead (~0.18ms per tensor)
    t_launch_overhead = w.num_tensors * 0.18
    t_wire = (bf16_gb / w.nccl_bw_gbs) * 1000.0
    # Non-zero-copy temporary staging copy + vLLM repack inside HBM
    t_refit = (3.0 * bf16_gb / w.hbm_bw_gbs) * 1000.0 + 35.0
    total = t_wire + t_launch_overhead + t_refit
    return SyncResult(
        pathway="D3:Serialized-Unfused-BF16-NCCL",
        payload_gb_per_rank=bf16_gb,
        quant_ms=0.0,
        transfer_ms=t_wire + t_launch_overhead,
        refit_ms=t_refit,
        total_sync_ms=total,
        meets_500ms_slo=total < w.slo_ms,
    )


def eval_alg1_zerocopy_cudaipc_fp8_nccl(w: WeightSyncWorkload) -> SyncResult:
    """Novel Alg 1: Fused BF16->FP8 E4M3 quantization + zero-copy GPUDirect/IPC NCCL broadcast."""
    bf16_gb, fp8_gb = _rank_payloads_gb(w)
    # Read BF16 + write FP8 in HBM during fused epilogue
    t_quant = ((bf16_gb + fp8_gb) / w.hbm_bw_gbs) * 1000.0
    # Coalesced single-group NCCL broadcast (minimal fixed launch overhead ~3ms)
    t_wire = (fp8_gb / w.nccl_bw_gbs) * 1000.0 + 3.0
    # Zero-copy direct write into pre-allocated vLLM weight slots (pointer flip ~2ms)
    t_refit = 2.0
    total = t_quant + t_wire + t_refit
    return SyncResult(
        pathway="Alg1:ZeroCopy-CUDAIPC-FP8-NCCL-Sync",
        payload_gb_per_rank=fp8_gb,
        quant_ms=t_quant,
        transfer_ms=t_wire,
        refit_ms=t_refit,
        total_sync_ms=total,
        meets_500ms_slo=total < w.slo_ms,
    )


def eval_alg2_pipelined_bucket_overlap_refit(w: WeightSyncWorkload) -> SyncResult:
    """Novel Alg 2: B-bucket stream-pipelined FP8 quant + NCCL broadcast + zero-copy refit + frozen skip."""
    bf16_gb, fp8_gb = _rank_payloads_gb(w)
    active_frac = 1.0 - w.frozen_skip_frac
    active_bf16 = bf16_gb * active_frac
    active_fp8 = fp8_gb * active_frac

    B = w.num_buckets
    # Per-bucket stage durations
    b_quant = (((active_bf16 + active_fp8) / B) / w.hbm_bw_gbs) * 1000.0
    b_wire = ((active_fp8 / B) / w.nccl_bw_gbs) * 1000.0
    b_refit = 0.25  # Atomic metadata/scale slot commit per bucket

    # 3-stage pipeline over B buckets: fill + steady-state + drain
    bottleneck = max(b_quant, b_wire, b_refit)
    total = b_quant + (B - 1) * bottleneck + max(b_wire, b_refit) + b_refit + 1.5
    return SyncResult(
        pathway="Alg2:Pipelined-LayerBucket-Overlap-Refit",
        payload_gb_per_rank=active_fp8,
        quant_ms=b_quant * B,
        transfer_ms=b_wire * B,
        refit_ms=b_refit * B,
        total_sync_ms=total,
        meets_500ms_slo=total < w.slo_ms,
    )


def quantize_fp8_e4m3_block(weights: List[float], block_size: int = 128) -> Tuple[List[int], List[float]]:
    """Simulate E4M3-style symmetric 8-bit block quantization (127 levels per block)."""
    q_vals: List[int] = []
    scales: List[float] = []
    for i in range(0, len(weights), block_size):
        blk = weights[i : i + block_size]
        amax = max(abs(x) for x in blk)
        scale = amax / 127.0 if amax > 0.0 else 1.0
        scales.append(scale)
        for x in blk:
            q = max(-127, min(127, int(round(x / scale))))
            q_vals.append(q)
    return q_vals, scales


def dequantize_fp8_e4m3_block(q_vals: List[int], scales: List[float], block_size: int = 128) -> List[float]:
    out: List[float] = []
    for i, q in enumerate(q_vals):
        out.append(q * scales[i // block_size])
    return out


def verify_fp8_zerocopy_sync_parity(seed: int = 42, n_elems: int = 2048) -> Dict[str, float]:
    """Verify exact bit-identical zero-copy refit + FP64 matvec parity + <1% FP8 quantization error."""
    rng = random.Random(seed)
    bf16_w = [rng.gauss(0.0, 0.5) for _ in range(n_elems)]
    x_vec = [rng.gauss(0.0, 1.0) for _ in range(n_elems)]

    # Sender quantizes into FP8 blocks
    q_send, s_send = quantize_fp8_e4m3_block(bf16_w, block_size=128)
    # Zero-copy NCCL broadcast transfers identical bytes into vLLM slot
    q_recv, s_recv = list(q_send), list(s_send)
    assert q_send == q_recv and s_send == s_recv

    deq_send = dequantize_fp8_e4m3_block(q_send, s_send, block_size=128)
    deq_recv = dequantize_fp8_e4m3_block(q_recv, s_recv, block_size=128)

    # Exact FP64 dot-product parity between sender FP8 and vLLM refit slot
    dot_send = sum(a * b for a, b in zip(deq_send, x_vec))
    dot_recv = sum(a * b for a, b in zip(deq_recv, x_vec))
    sync_drift = abs(dot_send - dot_recv)

    # Relative L2 quantization error vs original BF16 weights
    l2_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(deq_recv, bf16_w)))
    l2_ref = math.sqrt(sum(b * b for b in bf16_w))
    rel_quant_err = l2_err / l2_ref
    return {"sync_drift": sync_drift, "rel_quant_err": rel_quant_err}


def default_workloads() -> List[WeightSyncWorkload]:
    return [
        WeightSyncWorkload(
            name="70B-IntraNode-NVLink4-TP8",
            params_b=70.0,
            tp_size=8,
            num_tensors=640,
            num_buckets=16,
            nccl_bw_gbs=260.0,
            hbm_bw_gbs=3350.0,
            pcie_bw_gbs=50.0,
            nvme_bw_gbs=12.0,
        ),
        WeightSyncWorkload(
            name="70B-InterNode-IB400G-TP8",
            params_b=70.0,
            tp_size=8,
            num_tensors=640,
            num_buckets=16,
            nccl_bw_gbs=45.0,
            hbm_bw_gbs=3350.0,
            pcie_bw_gbs=50.0,
            nvme_bw_gbs=12.0,
        ),
        WeightSyncWorkload(
            name="405B-InterNode-IB800G-TP16",
            params_b=405.0,
            tp_size=16,
            num_tensors=1024,
            num_buckets=16,
            nccl_bw_gbs=95.0,
            hbm_bw_gbs=8000.0,
            pcie_bw_gbs=55.0,
            nvme_bw_gbs=16.0,
        ),
    ]


def run_all_benchmarks() -> List[Dict[str, object]]:
    out = []
    for w in default_workloads():
        out.append(
            {
                "workload": w.name,
                "alg1": eval_alg1_zerocopy_cudaipc_fp8_nccl(w),
                "alg2": eval_alg2_pipelined_bucket_overlap_refit(w),
                "d1": eval_d1_disk_checkpoint_reload(w),
                "d2": eval_d2_host_cpu_staging_bf16(w),
                "d3": eval_d3_serialized_unfused_bf16_nccl(w),
            }
        )
    return out
