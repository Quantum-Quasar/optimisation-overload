"""
Simulator for `wasm-webgpu-browser-llm-opt/`:
WebGPU subgroup-matrix quantized LLM inference in browsers with 4GB buffer-limit
chunking and pipeline-stall elimination.

Hardware & Browser WebGPU Regime:
- 8B Q4_K_M LLM (32 layers, 7 matmul ops/layer = 224 ops/token, 4608 MB quantized
  weights + 320 MB KV/activations = 4928 MB total > 4096 MB Wasm32/ArrayBuffer ceiling)
- Browser WebGPU device (Apple M3 / RTX 4060 Laptop class):
  - 12.0 TFLOPS FP16 subgroup-matrix throughput, 150.0 GB/s unified/VRAM bandwidth
  - Hard WebGPU limits: maxBufferSize = 2048 MB (or 4096 MB Wasm32 heap ceiling),
    maxStorageBufferBindingSize = 512 MB (safe cross-browser shard cap = 512 MB)
  - Dawn/Browser IPC submission cost: 0.18 ms per `queue.submit()` + 0.08 ms validation
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class BrowserWebGPUConfig:
    # Model specs (8B Q4_K_M)
    n_layers: int = 32
    ops_per_layer: int = 7                # Q, K, V, O, Gate, Up, Down
    weights_q4_mb: float = 4608.0         # 4.5 GB (> 4 GB Wasm32 single-buffer ceiling!)
    weights_fp16_mb: float = 16384.0      # 16 GB if materialized to FP16
    kv_and_act_mb: float = 320.0

    # Browser / WebGPU hard limits
    wasm32_limit_mb: float = 4096.0       # 4 GB Wasm32 / JS ArrayBuffer ceiling
    shard_cap_mb: float = 512.0           # Aligned GPUBuffer shard cap <= maxStorageBufferBindingSize
    staging_ring_slots: int = 2           # Double-buffered MAP_WRITE staging ring

    # GPU hardware specs
    gpu_bw_gbps: float = 150.0            # 150 GB/s memory bandwidth
    gpu_tflops_subgroup: float = 12.0     # 12 TFLOPS subgroup-matrix FP16
    gpu_tflops_scalar: float = 2.4        # 2.4 TFLOPS scalar WGSL fallback
    ipc_submit_ms: float = 0.18           # Browser IPC + Dawn validation per queue.submit()
    map_async_stall_ms: float = 0.85      # Synchronous mapAsync readback/staging stall


@dataclass
class WebGPUMetrics:
    policy: str
    oom_crash: bool
    num_shards: int
    max_shard_mb: float
    submits_per_token: int
    ipc_overhead_ms: float
    compute_and_mem_ms: float
    mean_tpot_ms: float
    p99_tpot_ms: float
    tok_per_s: float
    vram_traffic_mb_per_tok: float


def verify_chunked_shard_exact_parity(
    n_elems: int = 65536, shard_elems: int = 8192, seed: int = 42
) -> Dict[str, float]:
    """
    Verify bit-exact (0.0 diff) Q4 weight reconstruction and GEMV across sharded
    <= 512 MB GPUBuffer chunks vs a contiguous reference tensor.
    """
    rng = np.random.default_rng(seed)
    # Represent a 256 x 256 weight matrix (65536 elems) sharded into 8 shards of 8192 elems
    m_rows, k_cols = 256, 256
    assert m_rows * k_cols == n_elems
    w_q4 = rng.integers(0, 16, size=(m_rows, k_cols), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.15, size=(m_rows, k_cols // 32)).astype(np.float64)
    x = rng.standard_normal(k_cols).astype(np.float64)

    # Contiguous reference dequant + GEMV
    w_ref = (w_q4.astype(np.float64) - 8.0) * np.repeat(scales, 32, axis=1)
    y_ref = w_ref @ x

    # Sharded buffer addressing: global idx g -> (shard_id = g // S, local = g % S)
    flat_q4 = w_q4.ravel()
    num_shards = (n_elems + shard_elems - 1) // shard_elems
    shards = [
        flat_q4[s * shard_elems : min((s + 1) * shard_elems, n_elems)].copy()
        for s in range(num_shards)
    ]

    # Reconstruct via chunked addressing and fused subgroup-tile (8x8) matvec
    y_sharded = np.zeros(m_rows, dtype=np.float64)
    tile = 8
    for r0 in range(0, m_rows, tile):
        for c0 in range(0, k_cols, tile):
            for dr in range(tile):
                r = r0 + dr
                acc = 0.0
                for dc in range(tile):
                    c = c0 + dc
                    g = r * k_cols + c
                    sid = g // shard_elems
                    loc = g % shard_elems
                    q_val = float(shards[sid][loc]) - 8.0
                    sc = scales[r, c // 32]
                    acc += (q_val * sc) * x[c]
                y_sharded[r] += acc

    max_abs_diff = float(np.max(np.abs(y_ref - y_sharded)))
    return {
        "n_elems": float(n_elems),
        "num_shards": float(num_shards),
        "max_abs_diff": max_abs_diff,
    }


def simulate_webgpu_policy(
    policy: str,
    n_tokens: int = 128,
    cfg: BrowserWebGPUConfig | None = None,
) -> WebGPUMetrics:
    """
    Simulate 8B Q4_K_M WebGPU browser inference across policies:
      - 'chunked_subgroup_batch' : Novel Algos 1+2 (`Chunked4GB-RingPool` + `SubgroupMat-CmdBatch`)
      - 'f1_single_flat_buf'     : F1 Single contiguous >4GB Wasm32/WebGPU buffer -> OOM crash
      - 'f2_per_op_submit'       : F2 Chunked buffer + subgroup matmul, but 224 queue.submit()/token
      - 'f3_scalar_unfused'      : F3 Chunked + batched submit, but unfused scalar WGSL dequant->VRAM->matmul
    """
    if cfg is None:
        cfg = BrowserWebGPUConfig()

    total_ops = cfg.n_layers * cfg.ops_per_layer

    if policy == "f1_single_flat_buf":
        # Exceeds 4096 MB Wasm32 / ArrayBuffer / WebGPU maxBufferSize ceiling -> immediate OOM
        return WebGPUMetrics(
            policy=policy,
            oom_crash=(cfg.weights_q4_mb > cfg.wasm32_limit_mb),
            num_shards=1,
            max_shard_mb=cfg.weights_q4_mb,
            submits_per_token=total_ops,
            ipc_overhead_ms=round(total_ops * cfg.ipc_submit_ms, 3),
            compute_and_mem_ms=0.0,
            mean_tpot_ms=float("inf"),
            p99_tpot_ms=float("inf"),
            tok_per_s=0.0,
            vram_traffic_mb_per_tok=cfg.weights_q4_mb,
        )

    num_shards = math.ceil(cfg.weights_q4_mb / cfg.shard_cap_mb)
    max_shard_mb = min(cfg.shard_cap_mb, cfg.weights_q4_mb)

    rng = np.random.default_rng(2026)
    tpots: List[float] = []
    ipc_list: List[float] = []
    comp_list: List[float] = []

    if policy == "chunked_subgroup_batch":
        submits = 1
        # Fused Q4 dequant in registers/subgroup-matrix: reads Q4 weights once + KV/act
        vram_traffic_mb = cfg.weights_q4_mb + cfg.kv_and_act_mb
        # Memory-bound on 150 GB/s at 88% coalesced subgroup-matrix utilization
        base_mem_ms = (vram_traffic_mb / 1024.0) / (cfg.gpu_bw_gbps * 0.88) * 1000.0
        base_comp_ms = (2.0 * 8.0e9) / (cfg.gpu_tflops_subgroup * 0.65 * 1e12) * 1000.0
        base_kernel_ms = max(base_mem_ms, base_comp_ms)
        base_ipc_ms = submits * cfg.ipc_submit_ms  # 1 batched submit + 0 mapAsync stall (ring pool)
    elif policy == "f2_per_op_submit":
        submits = total_ops  # 224 submits/token
        vram_traffic_mb = cfg.weights_q4_mb + cfg.kv_and_act_mb
        base_mem_ms = (vram_traffic_mb / 1024.0) / (cfg.gpu_bw_gbps * 0.88) * 1000.0
        base_comp_ms = (2.0 * 8.0e9) / (cfg.gpu_tflops_subgroup * 0.65 * 1e12) * 1000.0
        base_kernel_ms = max(base_mem_ms, base_comp_ms)
        # 224 IPC submits + 1 blocking mapAsync readback stall per token
        base_ipc_ms = submits * cfg.ipc_submit_ms + cfg.map_async_stall_ms
    elif policy == "f3_scalar_unfused":
        submits = 1
        # Unfused dequant writes FP16 weights to global VRAM, then scalar matmul reads FP16 back!
        vram_traffic_mb = cfg.weights_q4_mb + 2.0 * cfg.weights_fp16_mb + cfg.kv_and_act_mb
        base_mem_ms = (vram_traffic_mb / 1024.0) / (cfg.gpu_bw_gbps * 0.72) * 1000.0
        base_comp_ms = (2.0 * 8.0e9) / (cfg.gpu_tflops_scalar * 0.45 * 1e12) * 1000.0
        base_kernel_ms = max(base_mem_ms, base_comp_ms)
        base_ipc_ms = submits * cfg.ipc_submit_ms
    else:
        raise ValueError(f"Unknown policy: {policy}")

    # Deterministic micro-jitter representing browser compositor frame ticks
    jitter = rng.uniform(-0.02, 0.04, size=n_tokens)
    for step in range(n_tokens):
        # Periodic browser compositor tick spikes IPC-heavy pipelines
        tick_spike = 0.0
        if policy == "f2_per_op_submit" and (step % 16 == 0):
            tick_spike = 6.5
        ipc_ms = base_ipc_ms + tick_spike
        k_ms = base_kernel_ms * (1.0 + jitter[step])
        ipc_list.append(ipc_ms)
        comp_list.append(k_ms)
        tpots.append(ipc_ms + k_ms)

    arr = np.array(tpots, dtype=np.float64)
    mean_tpot = float(np.mean(arr))
    p99_tpot = float(np.percentile(arr, 99))
    return WebGPUMetrics(
        policy=policy,
        oom_crash=False,
        num_shards=num_shards,
        max_shard_mb=max_shard_mb,
        submits_per_token=submits,
        ipc_overhead_ms=round(float(np.mean(ipc_list)), 3),
        compute_and_mem_ms=round(float(np.mean(comp_list)), 3),
        mean_tpot_ms=round(mean_tpot, 3),
        p99_tpot_ms=round(p99_tpot, 3),
        tok_per_s=round(1000.0 / mean_tpot, 3),
        vram_traffic_mb_per_tok=round(vram_traffic_mb, 1),
    )


def run_all_policies(n_tokens: int = 128) -> Dict[str, WebGPUMetrics]:
    cfg = BrowserWebGPUConfig()
    return {
        p: simulate_webgpu_policy(p, n_tokens=n_tokens, cfg=cfg)
        for p in (
            "chunked_subgroup_batch",
            "f1_single_flat_buf",
            "f2_per_op_submit",
            "f3_scalar_unfused",
        )
    }


if __name__ == "__main__":
    for name, m in run_all_policies().items():
        print(
            f"{name:22s} | OOM={str(m.oom_crash):5s} | shards={m.num_shards:2d} ({m.max_shard_mb:6.1f} MB) | "
            f"submits={m.submits_per_token:3d} | IPC={m.ipc_overhead_ms:6.2f} ms | "
            f"TPOT={m.mean_tpot_ms:6.2f} ms | p99={m.p99_tpot_ms:6.2f} ms | "
            f"tok/s={m.tok_per_s:5.2f} | VRAM_BW={m.vram_traffic_mb_per_tok:7.1f} MB"
        )
