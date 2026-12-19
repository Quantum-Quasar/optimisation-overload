"""
Zero-Stall NVMe + Host-RAM ZeRO-3 Optimizer Offload Simulator.

Models 70B-class Transformer training with PCIe Gen6 x16 full-duplex DMA
(128 GB/s unidirectional per link) and 8-drive PCIe Gen5/Gen6 NVMe RAID-0
(96 GB/s aggregate sustained bandwidth) across an 8-GPU node.

Implements:
  - Strong Baselines:
      1. HBM-Only-ZeRO3 (ideal compute upper bound when model fits; OOMs at 80 GB HBM)
      2. Sync-HostRAM-ZeRO3 (blocking PCIe H2D/D2H transfers without double-buffering)
  - Novel Algorithm 1:
      `DoubleBuf-PCIe6-NVMe-Prefetch`:
      Double-buffered host-RAM staging + full-duplex asynchronous PCIe Gen6 DMA
      prefetch (H2D layer l+1 overlapped with compute layer l and D2H layer l-1)
      plus asynchronous NVMe RAID-0 ring-buffer optimizer-state streaming.
  - Novel Algorithm 2:
      `Tiered-8bit-Opt-HotCold-Offload`:
      BF16+SR weights + 8-bit quantized AdamW m/v states (4 B/param vs 12 B/param
      FP32 AdamW, exact 3.0x NVMe/PCIe optimizer traffic reduction) + hot-layer
      HBM pinning for low-arithmetic-intensity layers (embeddings/norms).
  - Falsified Dead Ends:
      D1. `SingleBuf-Sync-NVMe-Offload`: single-buffered synchronous NVMe+PCIe
          offload exposing 100% of transfer latency on the critical path.
      D2. `SmallBatch-Below-Roofline-Offload`: microbatch B=1 (below exact PCIe6/NVMe
          roofline crossover batch size B*) where T_DMA > T_comp makes zero-stall
          mathematically impossible even with ideal double-buffering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class HardwareSpec:
    num_layers: int = 80
    params_per_layer_m: float = 875.0  # 80 * 875M = 70B params
    dp_ranks: int = 8                  # 8-GPU node (8.75B sharded params/GPU)
    seq_len: int = 1024                # SFT / mid-context microbatch regime
    gpu_bf16_tflops: float = 989.0     # H100/B200-class peak BF16 TFLOP/s
    mfu_compute: float = 0.50          # 494.5 effective TFLOP/s
    pcie6_bw_gbps: float = 128.0       # PCIe Gen6 x16 full-duplex unidirectional
    nvme_raid_bw_gbps: float = 96.0    # 8x NVMe RAID-0 aggregate bandwidth
    hbm_capacity_gb: float = 80.0
    hot_layers: int = 4                # Embedding/LM-head/norm layers with low compute ratio
    hot_layer_compute_ratio: float = 0.15


def layer_compute_ms(
    params_m: float, microbatch: int, seq_len: int, eff_tflops: float, is_hot: bool = False, hot_ratio: float = 0.15
) -> float:
    """
    Forward + backward dense FLOPs per layer = 6 * P_layer * B * S.
    Returns compute time in milliseconds.
    """
    flops = 6.0 * (params_m * 1e6) * microbatch * seq_len
    if is_hot:
        flops *= hot_ratio
    return (flops / (eff_tflops * 1e12)) * 1e3


def compute_roofline_crossover_batch(hw: HardwareSpec, bytes_per_param_xfer: float = 2.0) -> float:
    """
    Exact minimum microbatch B* for zero-stall PCIe Gen6 overlap:
        T_comp(B*) >= T_DMA
        (6 * P * B* * S) / (eff_tflops * 1e12) >= (P * bytes_per_param_xfer) / (pcie6_bw * 1e9)
        B* = (bytes_per_param_xfer * eff_tflops * 1e3) / (6 * S * pcie6_bw)
    """
    eff_tflops = hw.gpu_bf16_tflops * hw.mfu_compute
    return (bytes_per_param_xfer * eff_tflops * 1e3) / (6.0 * hw.seq_len * hw.pcie6_bw_gbps)


def simulate_zero3_offload(
    hw: HardwareSpec = HardwareSpec(), microbatch: int = 2
) -> Dict[str, Dict[str, float]]:
    """
    Exact discrete-event layer-pipeline simulator for ZeRO-3 offload regimes.
    """
    eff_tflops = hw.gpu_bf16_tflops * hw.mfu_compute
    L = hw.num_layers
    P_layer = hw.params_per_layer_m * 1e6
    P_total = L * P_layer
    P_shard_layer = P_layer / hw.dp_ranks

    # Parameter gather (BF16 = 2B) + Gradient offload (BF16 = 2B) over PCIe Gen6 full-duplex
    param_bytes_layer = P_layer * 2.0  # 1.75 GB/layer
    t_dma_unidir_ms = (param_bytes_layer / (hw.pcie6_bw_gbps * 1e9)) * 1e3
    t_dma_halfdup_ms = (2.0 * param_bytes_layer / (hw.pcie6_bw_gbps * 1e9)) * 1e3

    # Optimizer state streaming from NVMe RAID-0 (per GPU shard):
    # FP32 AdamW = 12 B/param R + 12 B/param W = 24 B/param
    # BF16+SR + INT8 m/v = 4 B/param R + 4 B/param W = 8 B/param (exact 3.0x less)
    nvme_bytes_fp32_layer = P_shard_layer * 24.0
    nvme_bytes_8bit_layer = P_shard_layer * 8.0
    t_nvme_fp32_layer_ms = (nvme_bytes_fp32_layer / (hw.nvme_raid_bw_gbps * 1e9)) * 1e3
    t_nvme_8bit_layer_ms = (nvme_bytes_8bit_layer / (hw.nvme_raid_bw_gbps * 1e9)) * 1e3

    layer_comp = [
        layer_compute_ms(
            hw.params_per_layer_m,
            microbatch,
            hw.seq_len,
            eff_tflops,
            is_hot=(i < hw.hot_layers),
            hot_ratio=hw.hot_layer_compute_ratio,
        )
        for i in range(L)
    ]
    total_comp_ms = float(sum(layer_comp))

    act_hbm_gb = 12.0
    hbm_only_gb = (P_total * 16.0 / hw.dp_ranks) / 1e9 + act_hbm_gb
    double_buf_hbm_gb = (2.0 * P_layer * 4.0) / 1e9 + act_hbm_gb
    tiered_hbm_gb = ((hw.hot_layers + 2.0) * P_layer * 4.0) / 1e9 + act_hbm_gb

    # 1. Baseline: HBM-Only-ZeRO3 (ideal compute bound, OOMs 80 GB HBM)
    hbm_only_step_ms = total_comp_ms

    # 2. Dead End D1: SingleBuf-Sync-NVMe-Offload
    single_buf_stall_ms = sum(t_dma_halfdup_ms + t_nvme_fp32_layer_ms for _ in range(L))
    single_buf_step_ms = total_comp_ms + single_buf_stall_ms

    # 3. Strong Baseline: Sync-HostRAM-ZeRO3
    sync_host_stall_ms = sum(t_dma_halfdup_ms for _ in range(L))
    sync_host_step_ms = total_comp_ms + sync_host_stall_ms

    # 4. Novel Algorithm 1: DoubleBuf-PCIe6-NVMe-Prefetch (FP32 NVMe + double-buf PCIe6)
    dbuf_layer_times = [max(c, t_dma_unidir_ms, t_nvme_fp32_layer_ms) for c in layer_comp]
    dbuf_step_ms = t_dma_unidir_ms + float(sum(dbuf_layer_times))
    dbuf_exposed_stall_ms = dbuf_step_ms - total_comp_ms
    dbuf_overlap_eff = 1.0 - (dbuf_exposed_stall_ms / single_buf_stall_ms)

    # 5. Novel Algorithm 2: Tiered-8bit-Opt-HotCold-Offload (8-bit NVMe + hot-layer HBM pinning)
    tiered_layer_times = []
    for i, c in enumerate(layer_comp):
        if i < hw.hot_layers:
            tiered_layer_times.append(c)
        else:
            tiered_layer_times.append(max(c, t_dma_unidir_ms, t_nvme_8bit_layer_ms))
    tiered_step_ms = t_dma_unidir_ms + float(sum(tiered_layer_times))
    tiered_exposed_stall_ms = tiered_step_ms - total_comp_ms
    tiered_overlap_eff = 1.0 - (tiered_exposed_stall_ms / single_buf_stall_ms)

    # 6. Dead End D2: SmallBatch-Below-Roofline-Offload (microbatch = 1 < B* = 1.258)
    b1_comp = [
        layer_compute_ms(
            hw.params_per_layer_m,
            1,
            hw.seq_len,
            eff_tflops,
            is_hot=(i < hw.hot_layers),
            hot_ratio=hw.hot_layer_compute_ratio,
        )
        for i in range(L)
    ]
    b1_total_comp_ms = float(sum(b1_comp))
    b1_step_ms = t_dma_unidir_ms + float(sum(max(c, t_dma_unidir_ms, t_nvme_fp32_layer_ms) for c in b1_comp))
    b1_exposed_stall_ms = b1_step_ms - b1_total_comp_ms

    b_star = compute_roofline_crossover_batch(hw, bytes_per_param_xfer=2.0)

    return {
        "roofline": {
            "crossover_batch_b_star": b_star,
            "t_dma_unidir_ms": t_dma_unidir_ms,
            "t_nvme_fp32_layer_ms": t_nvme_fp32_layer_ms,
            "t_nvme_8bit_layer_ms": t_nvme_8bit_layer_ms,
            "opt_traffic_reduction_x": nvme_bytes_fp32_layer / nvme_bytes_8bit_layer,
        },
        "HBM-Only-ZeRO3": {
            "step_ms": hbm_only_step_ms,
            "exposed_stall_ms": 0.0,
            "peak_hbm_gb": hbm_only_gb,
            "fits_80gb_hbm": float(hbm_only_gb <= hw.hbm_capacity_gb),
            "achieved_mfu": hw.mfu_compute,
        },
        "Sync-HostRAM-ZeRO3": {
            "step_ms": sync_host_step_ms,
            "exposed_stall_ms": sync_host_stall_ms,
            "peak_hbm_gb": double_buf_hbm_gb,
            "fits_80gb_hbm": float(double_buf_hbm_gb <= hw.hbm_capacity_gb),
            "achieved_mfu": hw.mfu_compute * (total_comp_ms / sync_host_step_ms),
        },
        "DoubleBuf-PCIe6-NVMe-Prefetch": {
            "step_ms": dbuf_step_ms,
            "exposed_stall_ms": dbuf_exposed_stall_ms,
            "overlap_efficiency": dbuf_overlap_eff,
            "peak_hbm_gb": double_buf_hbm_gb,
            "fits_80gb_hbm": float(double_buf_hbm_gb <= hw.hbm_capacity_gb),
            "achieved_mfu": hw.mfu_compute * (total_comp_ms / dbuf_step_ms),
            "nvme_gb_per_step": (L * nvme_bytes_fp32_layer) / 1e9,
        },
        "Tiered-8bit-Opt-HotCold-Offload": {
            "step_ms": tiered_step_ms,
            "exposed_stall_ms": tiered_exposed_stall_ms,
            "overlap_efficiency": tiered_overlap_eff,
            "peak_hbm_gb": tiered_hbm_gb,
            "fits_80gb_hbm": float(tiered_hbm_gb <= hw.hbm_capacity_gb),
            "achieved_mfu": hw.mfu_compute * (total_comp_ms / tiered_step_ms),
            "nvme_gb_per_step": ((L - hw.hot_layers) * nvme_bytes_8bit_layer) / 1e9,
        },
        "SingleBuf-Sync-NVMe-Offload": {
            "step_ms": single_buf_step_ms,
            "exposed_stall_ms": single_buf_stall_ms,
            "peak_hbm_gb": double_buf_hbm_gb,
            "fits_80gb_hbm": float(double_buf_hbm_gb <= hw.hbm_capacity_gb),
            "achieved_mfu": hw.mfu_compute * (total_comp_ms / single_buf_step_ms),
        },
        "SmallBatch-Below-Roofline-Offload": {
            "step_ms": b1_step_ms,
            "total_comp_ms": b1_total_comp_ms,
            "exposed_stall_ms": b1_exposed_stall_ms,
            "stall_fraction": b1_exposed_stall_ms / b1_step_ms,
            "achieved_mfu": hw.mfu_compute * (b1_total_comp_ms / b1_step_ms),
        },
    }
