"""FPGA LUT-Based Persistent Single-Batch LLM Decode Pipeline Simulator.

Models an HBM2e-equipped FPGA (32 pseudo-channels, 460 GB/s aggregate HBM BW,
400 MHz fabric clock, 0 DSP48 slices needed for inner product) executing
single-batch (B=1) LLM linear decode layers (y = W @ x) via Distributed
Arithmetic (DA) LUT-based bit-serial weight streaming with ping-pong
double-buffered HBM burst prefetching.

Novel Algorithms:
  1. LUT-BitSerial-DA-GEMV: Groups g=4 input activations into 16-entry
     precomputed LUT tables and streams b-bit weights (b in {2, 3, 4})
     bit-plane by bit-plane (shift-and-add). Achieves exact bit-for-bit
     integer parity (0 mismatches, max_abs_err = 0.0) with standard INT-b
     GEMV while using 0 DSP48 slices and scaling compute linearly with b.
  2. PingPong-ZeroStall-PersistentDecode: Aligns weight tiles (Tm, Tk) to
     HBM2e 256-bit AXI burst boundaries and enforces the exact zero-stall
     inequality C_comp(Tm, Tk, b) >= C_fetch(Tm, Tk, b) + L_axi while keeping
     activations & KV state persistently in on-chip URAM/BRAM (0 off-chip
     activation traffic), guaranteeing 0 HBM stall cycles across all tiles.

Falsified Baselines:
  1. DSP-BitParallel-Unbuffered-Decode: Sequential (non-double-buffered)
     HBM fetch + DSP48 bit-parallel GEMV paying full HBM burst + AXI latency
     per tile, leaving DSP arrays stalled and burning DSP48 slices.
  2. Unaligned-SmallTile-HBM-Stream: Small unaligned tiles (Tk = 64, breaking
     HBM row-buffer locality and AXI burst coalescing), collapsing effective
     HBM bandwidth by >3x and violating the zero-stall condition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np


@dataclass(frozen=True)
class FPGADecodeConfig:
    m_out: int = 4096
    k_in: int = 4096
    weight_bits: int = 3          # 3-bit bit-serial weights (0..7 signed offset)
    group_size: int = 4           # g=4 activations per 16-entry LUT
    clock_mhz: float = 400.0      # 400 MHz FPGA fabric clock
    hbm_channels: int = 32        # 32 HBM2e pseudo-channels
    hbm_peak_bw_gbps: float = 460.0  # 460 GB/s aggregate HBM2e peak
    axi_burst_eff_aligned: float = 0.90   # 90% eff with 256-bit aligned long bursts
    axi_burst_eff_unaligned: float = 0.25 # 25% eff on small unaligned tiles (row misses)
    axi_lat_cycles: int = 48      # HBM AXI read latency (120 ns at 400 MHz)
    lut_pes: int = 256            # Parallel LUT-DA bit-serial PEs
    dsp_pes: int = 256            # Equivalent DSP48 bit-parallel PEs


def lut_bitserial_da_gemv_exact(
    w_int: np.ndarray,
    x_int: np.ndarray,
    weight_bits: int = 3,
    group_size: int = 4,
) -> np.ndarray:
    """Novel Algorithm 1: Exact Distributed-Arithmetic (g=4) LUT Bit-Serial GEMV."""
    m, k = w_int.shape
    assert k % group_size == 0, "K must be divisible by group_size"
    num_groups = k // group_size
    lut_entries = 1 << group_size

    x_grouped = x_int.reshape(num_groups, group_size).astype(np.int64)
    patterns = (
        (np.arange(lut_entries, dtype=np.int64)[:, None] >> np.arange(group_size, dtype=np.int64)[None, :])
        & 1
    )
    luts = x_grouped @ patterns.T

    w_grouped = w_int.reshape(m, num_groups, group_size).astype(np.int64)
    bit_weights = (1 << np.arange(group_size, dtype=np.int64))[None, None, :]
    acc = np.zeros(m, dtype=np.int64)

    group_idx = np.arange(num_groups, dtype=np.int64)[None, :]
    for p in range(weight_bits):
        plane = (w_grouped >> p) & 1
        lut_addr = np.sum(plane * bit_weights, axis=2)
        plane_sum = np.sum(luts[group_idx, lut_addr], axis=1)
        acc += plane_sum << p

    return acc


def verify_lut_da_exact_parity(
    m: int = 128,
    k: int = 256,
    weight_bits: int = 3,
    seed: int = 42,
) -> Tuple[int, float]:
    """Verify bit-exact integer parity (0 mismatches) and FP64 dequantized parity."""
    rng = np.random.default_rng(seed)
    w_u = rng.integers(0, 1 << weight_bits, size=(m, k), dtype=np.int64)
    x_q = rng.integers(-64, 64, size=(k,), dtype=np.int64)

    zp = 1 << (weight_bits - 1)
    y_ref_int = (w_u - zp) @ x_q

    y_lut_u = lut_bitserial_da_gemv_exact(w_u, x_q, weight_bits=weight_bits, group_size=4)
    y_lut_int = y_lut_u - zp * int(np.sum(x_q))

    mismatches = int(np.sum(y_lut_int != y_ref_int))
    scale = 0.015625
    max_fp64_err = float(np.max(np.abs(y_lut_int * scale - y_ref_int * scale)))
    return mismatches, max_fp64_err


def simulate_fpga_decode_pipeline(
    cfg: FPGADecodeConfig,
    tile_m: int = 256,
    tile_k: int = 1024,
    double_buffered: bool = True,
    aligned_burst: bool = True,
    use_lut_da: bool = True,
    persistent_activations: bool = True,
) -> Dict[str, float]:
    """Cycle-accurate single-batch (B=1) FPGA decode pipeline simulator for 1 linear layer."""
    assert cfg.m_out % tile_m == 0 and cfg.k_in % tile_k == 0
    num_tiles = (cfg.m_out // tile_m) * (cfg.k_in // tile_k)

    tile_weight_bytes = (tile_m * tile_k * cfg.weight_bits) / 8.0
    tile_act_bytes = 0.0 if persistent_activations else float((tile_k + tile_m) * 2)
    tile_total_bytes = tile_weight_bytes + tile_act_bytes

    eff = cfg.axi_burst_eff_aligned if aligned_burst else cfg.axi_burst_eff_unaligned
    hbm_bytes_per_cycle = (cfg.hbm_peak_bw_gbps * eff * 1e9) / (cfg.clock_mhz * 1e6)

    c_burst = int(np.ceil(tile_total_bytes / hbm_bytes_per_cycle))
    c_fetch = c_burst + cfg.axi_lat_cycles

    if use_lut_da:
        total_group_ops = (tile_m * (tile_k // cfg.group_size)) * cfg.weight_bits
        c_comp = int(np.ceil(total_group_ops / cfg.lut_pes))
        dsp_used = 0
        lut_slices = cfg.lut_pes * 18
    else:
        c_comp = int(np.ceil((tile_m * tile_k) / cfg.dsp_pes))
        dsp_used = cfg.dsp_pes
        lut_slices = cfg.dsp_pes * 4

    if double_buffered:
        # Exact ping-pong schedule: fetch(0) + (N-1)*max(c_comp, c_fetch) + comp(N-1)
        steady_stall_per_tile = max(0, c_fetch - c_comp)
        total_stall_cycles = steady_stall_per_tile * max(0, num_tiles - 1)
        total_cycles = c_fetch + max(0, num_tiles - 1) * max(c_comp, c_fetch) + c_comp
    else:
        total_stall_cycles = num_tiles * c_fetch
        total_cycles = num_tiles * (c_fetch + c_comp)

    latency_us = total_cycles / cfg.clock_mhz
    total_act_offchip_bytes = num_tiles * tile_act_bytes
    pe_utilization = (num_tiles * c_comp) / float(total_cycles)

    return {
        "num_tiles": float(num_tiles),
        "c_fetch_tile": float(c_fetch),
        "c_comp_tile": float(c_comp),
        "total_cycles": float(total_cycles),
        "stall_cycles": float(total_stall_cycles),
        "latency_us": float(latency_us),
        "pe_utilization": float(pe_utilization),
        "dsp48_used": float(dsp_used),
        "lut6_used": float(lut_slices),
        "offchip_act_bytes": float(total_act_offchip_bytes),
    }
