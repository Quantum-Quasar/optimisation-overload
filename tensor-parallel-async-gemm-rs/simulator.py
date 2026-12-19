"""Deterministic simulator & exact FP64 GEMM+Collective reference for
`tensor-parallel-async-gemm-rs/`.

Models 8-GPU NVLink-5 Tensor Parallelism (Async-TP / Flux) for a Transformer MLP
block (ColumnParallel AllGather+GEMM followed by RowParallel GEMM+ReduceScatter):
  - Novel Algorithm 1: Flux-TilePipe-GEMM-RS (Swizzled Tile-Pipelined RowParallel GEMM + ReduceScatter)
  - Novel Algorithm 2: AsyncTP-Swizzled-AG-GEMM (Consumer-Producer Swizzled AllGather + ColumnParallel GEMM)
  - Falsified Baseline F1: Sync-TP-Bulk-Barrier (Megatron-LM Synchronous Bulk Collectives + Barrier)
  - Falsified Baseline F2: OverTiled-MicroChunk-TP (256-Tile Micro-Chunking Suffering Wave Quantization & Launch Overhead)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class AsyncTPConfig:
    """Hardware and workload configuration for 8-GPU NVLink-5 Tensor Parallelism."""

    tp_size: int = 8
    m_tokens: int = 4096            # Sequence * microbatch tokens
    k_hidden: int = 8192            # Model hidden dim
    n_ffn: int = 28672              # SwiGLU intermediate dim (total across TP)
    dtype_bytes: int = 2            # BF16
    gpu_tflops: float = 900.0       # Peak sustained BF16 Tensor Core TFLOP/s (B200/H200)
    nvlink_bw_gbps: float = 450.0   # Effective unidirectional ring NVLink-5 BW per GPU (GB/s)
    barrier_us: float = 12.0        # Synchronous TP global barrier + kernel launch gap (us)
    tile_launch_us: float = 1.8     # Per-tile TMA/NVLink-DMA signal overhead (us)
    num_layers: int = 32


def _gemm_time_ms(m: int, k: int, n: int, tflops: float) -> float:
    flops = 2.0 * float(m) * float(k) * float(n)
    return (flops / (tflops * 1e12)) * 1e3


def _ring_collective_time_ms(total_bytes: int, tp: int, bw_gbps: float) -> float:
    # Ring AllGather or ReduceScatter moves ((tp - 1) / tp) * total_bytes per rank
    moved = total_bytes * ((tp - 1.0) / float(tp))
    return (moved / (bw_gbps * 1e9)) * 1e3


def _tc_utilization_for_tiles(m_tokens: int, num_tiles: int) -> float:
    """Tensor Core utilization factor as a function of M-rows per tile.

    Tiles with >= 128 rows saturate B200/H200 WGMMA/UMMA warpgroups (1.0x).
    Tiny micro-tiles (< 64 rows) suffer severe MMA padding & L2 thrashing.
    """
    rows_per_tile = m_tokens / float(num_tiles)
    if rows_per_tile >= 128.0:
        return 1.0
    if rows_per_tile >= 64.0:
        return 0.85
    if rows_per_tile >= 32.0:
        return 0.60
    return 0.35


def simulate_sync_tp_bulk(cfg: AsyncTPConfig) -> Dict[str, float]:
    """F1 Baseline: Synchronous Megatron-LM TP (Bulk AG -> Barrier -> ColGEMM -> RowGEMM -> Barrier -> Bulk RS)."""
    tp = cfg.tp_size
    n_local = cfg.n_ffn // tp
    act_bytes = cfg.m_tokens * cfg.k_hidden * cfg.dtype_bytes

    t_ag = _ring_collective_time_ms(act_bytes, tp, cfg.nvlink_bw_gbps)
    t_col_gemm = _gemm_time_ms(cfg.m_tokens, cfg.k_hidden, n_local, cfg.gpu_tflops)
    t_row_gemm = _gemm_time_ms(cfg.m_tokens, n_local, cfg.k_hidden, cfg.gpu_tflops)
    t_rs = _ring_collective_time_ms(act_bytes, tp, cfg.nvlink_bw_gbps)
    t_barriers = 2.0 * (cfg.barrier_us / 1e3)

    layer_ms = t_ag + t_col_gemm + t_row_gemm + t_rs + t_barriers
    pure_comp_ms = t_col_gemm + t_row_gemm
    exposed_comm_ms = t_ag + t_rs + t_barriers
    return {
        "layer_ms": layer_ms,
        "step_ms": layer_ms * cfg.num_layers,
        "pure_comp_ms": pure_comp_ms,
        "exposed_comm_ms": exposed_comm_ms,
        "ag_rs_overlap_eff": 0.0,
        "tc_utilization": 1.0,
    }


def simulate_flux_tilepipe_gemm_rs(cfg: AsyncTPConfig, num_tiles: int = 16) -> Dict[str, float]:
    """Novel Algorithm 1: Flux-TilePipe-GEMM-RS (Swizzled Tile-Pipelined RowParallel GEMM + ReduceScatter).

    Keeps AG synchronous or paired, while pipelining the RowParallel GEMM + ReduceScatter across S tiles:
    tile s's ReduceScatter overlaps with tile s+1's RowParallel GEMM, leaving only a 1/S tail drain
    and eliminating the synchronous RowGEMM->RS barrier bubble.
    """
    tp = cfg.tp_size
    n_local = cfg.n_ffn // tp
    act_bytes = cfg.m_tokens * cfg.k_hidden * cfg.dtype_bytes
    util = _tc_utilization_for_tiles(cfg.m_tokens, num_tiles)

    t_ag = _ring_collective_time_ms(act_bytes, tp, cfg.nvlink_bw_gbps)
    t_col_gemm = _gemm_time_ms(cfg.m_tokens, cfg.k_hidden, n_local, cfg.gpu_tflops)

    t_row_tile = _gemm_time_ms(cfg.m_tokens, n_local, cfg.k_hidden, cfg.gpu_tflops * util) / num_tiles
    t_rs_tile = _ring_collective_time_ms(act_bytes, tp, cfg.nvlink_bw_gbps) / num_tiles
    t_sig = cfg.tile_launch_us / 1e3

    # Pipelined RowGEMM + RS: 1st tile compute + (S-1) overlapped tiles + final tile RS drain
    t_row_rs_pipe = t_row_tile + (num_tiles - 1) * max(t_row_tile, t_rs_tile + t_sig) + (t_rs_tile + t_sig)
    t_barrier_ag = cfg.barrier_us / 1e3

    layer_ms = t_ag + t_barrier_ag + t_col_gemm + t_row_rs_pipe
    pure_comp_ms = t_col_gemm + _gemm_time_ms(cfg.m_tokens, n_local, cfg.k_hidden, cfg.gpu_tflops)
    exposed_rs = max(0.0, t_row_rs_pipe - _gemm_time_ms(cfg.m_tokens, n_local, cfg.k_hidden, cfg.gpu_tflops))
    t_rs_full = _ring_collective_time_ms(act_bytes, tp, cfg.nvlink_bw_gbps)
    rs_overlap_eff = 1.0 - (exposed_rs / t_rs_full)
    return {
        "tiles": float(num_tiles),
        "layer_ms": layer_ms,
        "step_ms": layer_ms * cfg.num_layers,
        "pure_comp_ms": pure_comp_ms,
        "exposed_comm_ms": layer_ms - pure_comp_ms,
        "rs_overlap_eff": rs_overlap_eff,
        "tc_utilization": util,
    }


def simulate_asynctp_full_swizzled(cfg: AsyncTPConfig, num_tiles: int = 16) -> Dict[str, float]:
    """Novel Algorithm 2: Full Async-TP combining Consumer-Producer Swizzled AllGather+ColGEMM
    with Flux Tile-Pipelined RowGEMM+ReduceScatter.

    In AG+ColGEMM: rank r computes its local shard first while prefetching shard (r-1) mod T over NVLink,
    overlapping all T-1 remote AG stages with ColGEMM compute (0 barrier bubble).
    Combined with Flux-TilePipe-GEMM-RS on the second MLP projection, hides >90% of all TP collectives.
    """
    tp = cfg.tp_size
    n_local = cfg.n_ffn // tp
    act_bytes = cfg.m_tokens * cfg.k_hidden * cfg.dtype_bytes
    util = _tc_utilization_for_tiles(cfg.m_tokens, num_tiles)

    # Stage 1: Swizzled AG + ColGEMM over TP ring stages (each stage computes 1/tp of M rows)
    t_col_stage = _gemm_time_ms(cfg.m_tokens, cfg.k_hidden, n_local, cfg.gpu_tflops) / tp
    t_ag_stage = (act_bytes / float(tp)) / (cfg.nvlink_bw_gbps * 1e9) * 1e3 + (cfg.tile_launch_us / 1e3)
    # Local shard 0 needs no AG; stages 1..tp-1 overlap next AG with current ColGEMM
    t_ag_col_pipe = (tp - 1) * max(t_col_stage, t_ag_stage) + t_col_stage

    # Stage 2: Flux Tile-Pipelined RowGEMM + RS
    t_row_tile = _gemm_time_ms(cfg.m_tokens, n_local, cfg.k_hidden, cfg.gpu_tflops * util) / num_tiles
    t_rs_tile = _ring_collective_time_ms(act_bytes, tp, cfg.nvlink_bw_gbps) / num_tiles
    t_sig = cfg.tile_launch_us / 1e3
    t_row_rs_pipe = t_row_tile + (num_tiles - 1) * max(t_row_tile, t_rs_tile + t_sig) + (t_rs_tile + t_sig)

    layer_ms = t_ag_col_pipe + t_row_rs_pipe
    pure_comp_ms = (
        _gemm_time_ms(cfg.m_tokens, cfg.k_hidden, n_local, cfg.gpu_tflops)
        + _gemm_time_ms(cfg.m_tokens, n_local, cfg.k_hidden, cfg.gpu_tflops)
    )
    total_comm_ms = 2.0 * _ring_collective_time_ms(act_bytes, tp, cfg.nvlink_bw_gbps) + 2.0 * (cfg.barrier_us / 1e3)
    exposed_comm_ms = max(0.0, layer_ms - pure_comp_ms)
    overlap_eff = 1.0 - (exposed_comm_ms / total_comm_ms)
    return {
        "tiles": float(num_tiles),
        "layer_ms": layer_ms,
        "step_ms": layer_ms * cfg.num_layers,
        "pure_comp_ms": pure_comp_ms,
        "exposed_comm_ms": exposed_comm_ms,
        "ag_rs_overlap_eff": overlap_eff,
        "tc_utilization": util,
    }


def simulate_overtiled_microchunk_tp(cfg: AsyncTPConfig, num_tiles: int = 256) -> Dict[str, float]:
    """F2 Baseline: Over-tiled micro-chunking (S=256, 16 rows/tile).

    Destroys Tensor Core utilization (35% of peak) and pays 256x per-tile NVLink signal
    overhead, performing far worse than both Async-TP and even Synchronous TP.
    """
    return simulate_asynctp_full_swizzled(cfg, num_tiles=num_tiles)


def exact_tp_mlp_parity_fp64(
    m: int = 128, k: int = 64, n: int = 128, tp: int = 8, tiles: int = 16, seed: int = 42
) -> Tuple[float, float]:
    """Verify exact FP64 parity for Swizzled AG+ColGEMM and Flux Tile-Pipelined RowGEMM+RS.

    Returns (rel_l2_col_ag, rel_l2_row_rs) against monolithic FP64 matmuls.
    """
    rng = np.random.default_rng(seed)
    x_full = rng.standard_normal((m, k))
    w1_full = rng.standard_normal((k, n))
    w2_full = rng.standard_normal((n, k))

    # Monolithic reference
    h_ref = x_full @ w1_full
    y_ref = h_ref @ w2_full

    # 1. Swizzled AG + ColumnParallel GEMM
    x_shards = np.split(x_full, tp, axis=0)
    w1_shards = np.split(w1_full, tp, axis=1)
    h_tp = [np.zeros((m, n // tp), dtype=np.float64) for _ in range(tp)]
    m_shard = m // tp
    for r in range(tp):
        # Swizzled ring order: rank r processes shard (r - stage) % tp
        for stage in range(tp):
            src = (r - stage) % tp
            row_start = src * m_shard
            row_end = (src + 1) * m_shard
            h_tp[r][row_start:row_end, :] = x_shards[src] @ w1_shards[r]
    h_reconstructed = np.concatenate(h_tp, axis=1)
    rel_l2_col = float(np.linalg.norm(h_reconstructed - h_ref) / np.linalg.norm(h_ref))

    # 2. Flux Tile-Pipelined RowParallel GEMM + ReduceScatter
    w2_shards = np.split(w2_full, tp, axis=0)
    tile_m = m // tiles
    y_scattered = [np.zeros((m_shard, k), dtype=np.float64) for _ in range(tp)]
    for t_idx in range(tiles):
        r0 = t_idx * tile_m
        r1 = (t_idx + 1) * tile_m
        # Partial sum across TP ranks for tile t_idx, then reduced onto owner rank
        tile_sum = np.zeros((tile_m, k), dtype=np.float64)
        for r in range(tp):
            tile_sum += h_tp[r][r0:r1, :] @ w2_shards[r]
        owner = r0 // m_shard
        local_r0 = r0 - owner * m_shard
        local_r1 = r1 - owner * m_shard
        y_scattered[owner][local_r0:local_r1, :] = tile_sum
    y_reconstructed = np.concatenate(y_scattered, axis=0)
    rel_l2_row = float(np.linalg.norm(y_reconstructed - y_ref) / np.linalg.norm(y_ref))
    return rel_l2_col, rel_l2_row


def run_benchmark_suite(seed: int = 42) -> Dict[str, object]:
    cfg = AsyncTPConfig()
    f1 = simulate_sync_tp_bulk(cfg)
    f2 = simulate_overtiled_microchunk_tp(cfg, num_tiles=256)
    c1 = simulate_flux_tilepipe_gemm_rs(cfg, num_tiles=16)
    c2 = simulate_asynctp_full_swizzled(cfg, num_tiles=16)
    rel_l2_col, rel_l2_row = exact_tp_mlp_parity_fp64(seed=seed)
    return {
        "config": cfg,
        "f1_sync_tp": f1,
        "f2_overtiled": f2,
        "c1_flux_rs": c1,
        "c2_asynctp_full": c2,
        "rel_l2_col": rel_l2_col,
        "rel_l2_row": rel_l2_row,
    }


if __name__ == "__main__":
    res = run_benchmark_suite()
    print(f"F1 Sync-TP-Bulk step_ms:       {res['f1_sync_tp']['step_ms']:.3f}")
    print(f"F2 OverTiled-256 step_ms:      {res['f2_overtiled']['step_ms']:.3f} (TC util={res['f2_overtiled']['tc_utilization']:.2f})")
    print(f"C1 Flux-TilePipe-RS step_ms:   {res['c1_flux_rs']['step_ms']:.3f} (RS overlap={res['c1_flux_rs']['rs_overlap_eff']:.4f})")
    print(f"C2 AsyncTP-Full step_ms:       {res['c2_asynctp_full']['step_ms']:.3f} (AG+RS overlap={res['c2_asynctp_full']['ag_rs_overlap_eff']:.4f})")
    print(f"FP64 Parity relL2 (Col / Row): {res['rel_l2_col']:.3e} / {res['rel_l2_row']:.3e}")
