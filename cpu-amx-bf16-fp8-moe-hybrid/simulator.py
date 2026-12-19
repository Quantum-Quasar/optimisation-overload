"""
Simulator for `cpu-amx-bf16-fp8-moe-hybrid/`:
Hybrid GPU-dense + CPU-AMX-cold-expert MoE inference with PCIe Gen5/CXL
asynchronous expert-overlap scheduling.

Hardware & Model Regime:
- 235B-A22B-class Sparse MoE (64 layers, E=128 experts/layer, top-8 active,
  hidden_dim=4096, ffn_dim=2048, FP8 expert weight = 25.17 MB/expert/layer ->
  206.2 GB total expert weights across 64 layers, exceeding single 80 GB GPU HBM!)
- Single 80 GB H100/B100-class GPU (1000 TFLOPS FP8, 3350 GB/s HBM3, 80 GB HBM)
  + Dual-Socket Xeon Granite Rapids CPU with Intel AMX BF16/FP8 tiles
  (160 TFLOPS AMX FP8/BF16, 20 TFLOPS AVX-512 fallback, 600 GB/s DDR5-6400)
  + PCIe Gen5 x16 (64 GB/s) + CXL 2.0/3.0 Type-3 memory pool (64 GB/s, 128 GB/s dual-path).
- Zipfian routing (alpha=1.15): top 16 hot experts/layer pinned in GPU HBM (25.8 GB
  for 64 layers, fitting comfortably in 80 GB GPU alongside attention + KV), serving ~75%
  of token-expert routes; 112 cold experts resident in CPU DDR5/CXL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class HybridMoEConfig:
    # Model specs (235B-class FP8 MoE)
    n_layers: int = 64
    n_experts: int = 128
    top_k: int = 8
    hot_pinned: int = 16                  # Top-16 hot experts pinned in GPU HBM
    hidden_dim: int = 4096
    ffn_dim: int = 2048
    batch_size: int = 64
    expert_weight_mb_fp8: float = 24.0    # 3 * 4096 * 2048 * 1 byte = 25.17 MB (~24 MiB)
    dense_and_kv_gpu_gb: float = 28.0     # Attention weights + KV cache on GPU
    gpu_hbm_gb: float = 80.0

    # Hardware specs
    gpu_tflops_fp8: float = 1000.0
    gpu_hbm_bw_gbps: float = 3350.0
    cpu_amx_tflops: float = 160.0         # Dual-socket Xeon Granite Rapids AMX BF16/FP8
    cpu_avx512_tflops: float = 20.0       # Non-AMX AVX-512 fallback (8x slower)
    cpu_ddr5_bw_gbps: float = 600.0
    pcie_gen5_bw_gbps: float = 64.0
    cxl_bw_gbps: float = 64.0
    pcie_rtt_ms: float = 0.012            # 12 us PCIe/CXL dispatch+gather latency


@dataclass
class HybridMoEMetrics:
    policy: str
    gpu_hbm_used_gb: float
    fits_single_gpu: bool
    hot_route_frac: float
    pcie_mb_per_layer: float
    mean_tpot_ms: float
    p99_tpot_ms: float
    tok_per_s: float
    overlap_efficiency: float


def generate_zipf_moe_routes(
    num_steps: int = 80,
    cfg: HybridMoEConfig | None = None,
    alpha: float = 1.15,
    seed: int = 2026,
) -> np.ndarray:
    """
    Generate deterministic Zipfian top-k expert routing counts per step.
    Returns array of shape (num_steps, n_experts) with total B * top_k routes per step.
    """
    if cfg is None:
        cfg = HybridMoEConfig()
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, cfg.n_experts + 1, dtype=np.float64)
    probs = 1.0 / (ranks ** alpha)
    probs /= probs.sum()

    total_routes = cfg.batch_size * cfg.top_k
    counts = np.zeros((num_steps, cfg.n_experts), dtype=np.int64)
    for t in range(num_steps):
        # Slight per-step hot-tail jitter while keeping Zipfian head dominant
        p_t = probs * rng.uniform(0.92, 1.08, size=cfg.n_experts)
        p_t /= p_t.sum()
        counts[t] = rng.multinomial(total_routes, p_t)
    return counts


def verify_hybrid_token_recombination_parity(
    batch_size: int = 64,
    hidden_dim: int = 128,
    n_experts: int = 16,
    hot_pinned: int = 4,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Verify exact FP64 token-recombination parity (max_abs_diff < 1e-12) and exact
    token conservation when hot experts execute on GPU and cold experts execute on CPU-AMX.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((batch_size, hidden_dim))
    weights = [rng.standard_normal((hidden_dim, hidden_dim)) * 0.05 for _ in range(n_experts)]
    # Each token routes to top-2 experts with normalized gates
    top_k = 2
    expert_ids = rng.integers(0, n_experts, size=(batch_size, top_k))
    gates = rng.uniform(0.1, 1.0, size=(batch_size, top_k))
    gates /= gates.sum(axis=1, keepdims=True)

    # Monolithic reference
    y_ref = np.zeros_like(x)
    for b in range(batch_size):
        for k in range(top_k):
            e = int(expert_ids[b, k])
            y_ref[b] += gates[b, k] * (x[b] @ weights[e])

    # Hybrid split: hot (< hot_pinned) on GPU, cold (>= hot_pinned) on CPU-AMX
    y_gpu = np.zeros_like(x)
    y_cpu = np.zeros_like(x)
    hot_routes = 0
    cold_routes = 0
    for b in range(batch_size):
        for k in range(top_k):
            e = int(expert_ids[b, k])
            if e < hot_pinned:
                y_gpu[b] += gates[b, k] * (x[b] @ weights[e])
                hot_routes += 1
            else:
                y_cpu[b] += gates[b, k] * (x[b] @ weights[e])
                cold_routes += 1

    y_hybrid = y_gpu + y_cpu
    max_abs_diff = float(np.max(np.abs(y_ref - y_hybrid)))
    return {
        "total_routes": float(batch_size * top_k),
        "hot_plus_cold": float(hot_routes + cold_routes),
        "max_abs_diff": max_abs_diff,
    }


def simulate_hybrid_policy(
    policy: str,
    routes: np.ndarray,
    cfg: HybridMoEConfig | None = None,
) -> HybridMoEMetrics:
    """
    Simulate 64-layer 235B MoE decode across policies:
      - 'hybrid_amx_async'  : Novel Algos 1+2 (GPU-hot + CPU-AMX-cold + 2-microbatch PCIe/CXL overlap)
      - 'f1_pcie_weight_off': F1 Naive PCIe Weight Offload (streams active cold expert weights to GPU)
      - 'f2_sync_no_overlap': F2 GPU-hot + CPU-AMX-cold executed synchronously (zero microbatch overlap)
      - 'f3_cpu_avx512_cold': F3 GPU-hot + CPU-AVX512 cold experts (no AMX tiles, 8x slower CPU compute)
    """
    if cfg is None:
        cfg = HybridMoEConfig()

    # GPU HBM footprint: dense+KV + hot_pinned experts across 64 layers
    hot_weights_gb = (cfg.n_layers * cfg.hot_pinned * cfg.expert_weight_mb_fp8) / 1024.0
    gpu_hbm_gb = cfg.dense_and_kv_gpu_gb + hot_weights_gb
    fits_gpu = gpu_hbm_gb <= cfg.gpu_hbm_gb

    # Per-layer dense attention + shared compute on GPU (ms)
    t_gpu_dense_ms = 0.28
    # Per-expert FLOPs per token: 3 * 2 * hidden * ffn = 6 * 4096 * 2048 = 50.33 MFLOPs
    flops_per_route = 6.0 * cfg.hidden_dim * cfg.ffn_dim
    # Activation payload per cold route (send + recv BF16 hidden vector)
    act_bytes_per_route = 2.0 * cfg.hidden_dim * 2.0  # 16 KB round-trip per route

    tpots_ms: List[float] = []
    pcie_mbs: List[float] = []
    hot_fracs: List[float] = []
    overlap_effs: List[float] = []

    dual_bw_bps = (cfg.pcie_gen5_bw_gbps + cfg.cxl_bw_gbps) * 1e9
    pcie_bw_bps = cfg.pcie_gen5_bw_gbps * 1e9

    for step in range(routes.shape[0]):
        cnt = routes[step]
        hot_tokens = int(cnt[: cfg.hot_pinned].sum())
        cold_tokens = int(cnt[cfg.hot_pinned :].sum())
        active_cold_experts = int(np.count_nonzero(cnt[cfg.hot_pinned :]))
        total_routes = hot_tokens + cold_tokens
        hot_fracs.append(hot_tokens / max(total_routes, 1))

        # GPU hot-expert time (compute + HBM weight read for active hot experts)
        active_hot_experts = int(np.count_nonzero(cnt[: cfg.hot_pinned]))
        t_gpu_hot_mem_ms = (
            (active_hot_experts * cfg.expert_weight_mb_fp8 * 1024.0 * 1024.0)
            / (cfg.gpu_hbm_bw_gbps * 0.85 * 1e9)
            * 1000.0
        )
        t_gpu_hot_comp_ms = (
            (hot_tokens * flops_per_route) / (cfg.gpu_tflops_fp8 * 0.55 * 1e12) * 1000.0
        )
        t_gpu_layer_ms = t_gpu_dense_ms + max(t_gpu_hot_mem_ms, t_gpu_hot_comp_ms)

        if policy == "f1_pcie_weight_off":
            # F1: Stream all active cold expert weights over PCIe Gen5 64 GB/s to GPU!
            cold_weight_bytes = active_cold_experts * cfg.expert_weight_mb_fp8 * 1024.0 * 1024.0
            pcie_mbs.append(cold_weight_bytes / (1024.0 * 1024.0))
            t_pcie_ms = (cold_weight_bytes / (pcie_bw_bps * 0.85)) * 1000.0 + cfg.pcie_rtt_ms
            t_gpu_cold_comp_ms = (
                (cold_tokens * flops_per_route) / (cfg.gpu_tflops_fp8 * 0.55 * 1e12) * 1000.0
            )
            t_layer_ms = t_gpu_layer_ms + t_pcie_ms + t_gpu_cold_comp_ms
            overlap_effs.append(0.0)
        else:
            # Activation-only scatter/gather over PCIe/CXL (tiny compared to weights!)
            act_bytes = cold_tokens * act_bytes_per_route
            pcie_mbs.append(act_bytes / (1024.0 * 1024.0))
            bw = dual_bw_bps if policy == "hybrid_amx_async" else pcie_bw_bps
            t_pcie_ms = (act_bytes / (bw * 0.85)) * 1000.0 + cfg.pcie_rtt_ms

            # Cold expert execution on CPU
            cold_weight_bytes = active_cold_experts * cfg.expert_weight_mb_fp8 * 1024.0 * 1024.0
            # CPU DDR5 bandwidth read for cold experts (partially cached in L3 across microbatches)
            t_cpu_mem_ms = (
                (cold_weight_bytes * 0.22) / (cfg.cpu_ddr5_bw_gbps * 0.80 * 1e9) * 1000.0
            )
            if policy == "f3_cpu_avx512_cold":
                t_cpu_comp_ms = (
                    (cold_tokens * flops_per_route)
                    / (cfg.cpu_avx512_tflops * 0.35 * 1e12)
                    * 1000.0
                )
            else:
                t_cpu_comp_ms = (
                    (cold_tokens * flops_per_route)
                    / (cfg.cpu_amx_tflops * 0.65 * 1e12)
                    * 1000.0
                )
            t_cold_total_ms = t_pcie_ms + max(t_cpu_mem_ms, t_cpu_comp_ms)

            if policy == "hybrid_amx_async":
                # 2-microbatch overlap: microbatch A cold overlaps with microbatch B GPU
                # Critical path per layer = max(t_gpu, t_cold) + 0.12 * min(t_gpu, t_cold) sync tax
                t_serial = t_gpu_layer_ms + t_cold_total_ms
                t_layer_ms = max(t_gpu_layer_ms, t_cold_total_ms) + 0.12 * min(
                    t_gpu_layer_ms, t_cold_total_ms
                )
                overlap_effs.append(1.0 - (t_layer_ms - max(t_gpu_layer_ms, t_cold_total_ms)) / max(min(t_gpu_layer_ms, t_cold_total_ms), 1e-9))
            elif policy == "f2_sync_no_overlap":
                t_layer_ms = t_gpu_layer_ms + t_cold_total_ms
                overlap_effs.append(0.0)
            else:
                # F3 AVX-512 even with overlap is crushed by CPU compute bottleneck
                t_layer_ms = max(t_gpu_layer_ms, t_cold_total_ms) + 0.12 * min(
                    t_gpu_layer_ms, t_cold_total_ms
                )
                overlap_effs.append(0.88)

        tpots_ms.append(t_layer_ms * cfg.n_layers)

    arr = np.array(tpots_ms, dtype=np.float64)
    mean_tpot = float(np.mean(arr))
    p99_tpot = float(np.percentile(arr, 99))
    # Batch throughput in tok/s = batch_size * 1000 / mean_tpot
    tok_per_s = (cfg.batch_size * 1000.0) / mean_tpot

    return HybridMoEMetrics(
        policy=policy,
        gpu_hbm_used_gb=round(gpu_hbm_gb, 2),
        fits_single_gpu=fits_gpu,
        hot_route_frac=round(float(np.mean(hot_fracs)), 4),
        pcie_mb_per_layer=round(float(np.mean(pcie_mbs)), 3),
        mean_tpot_ms=round(mean_tpot, 3),
        p99_tpot_ms=round(p99_tpot, 3),
        tok_per_s=round(tok_per_s, 2),
        overlap_efficiency=round(float(np.mean(overlap_effs)), 3),
    )


def run_all_policies(num_steps: int = 80, seed: int = 2026) -> Dict[str, HybridMoEMetrics]:
    cfg = HybridMoEConfig()
    routes = generate_zipf_moe_routes(num_steps=num_steps, cfg=cfg, seed=seed)
    return {
        p: simulate_hybrid_policy(p, routes=routes, cfg=cfg)
        for p in (
            "hybrid_amx_async",
            "f1_pcie_weight_off",
            "f2_sync_no_overlap",
            "f3_cpu_avx512_cold",
        )
    }


if __name__ == "__main__":
    for name, m in run_all_policies().items():
        print(
            f"{name:18s} | HBM={m.gpu_hbm_used_gb:5.2f}GB (fit={m.fits_single_gpu}) | "
            f"hot={m.hot_route_frac*100:5.1f}% | PCIe={m.pcie_mb_per_layer:7.2f} MB/L | "
            f"TPOT={m.mean_tpot_ms:7.2f} ms | p99={m.p99_tpot_ms:7.2f} ms | "
            f"tok/s={m.tok_per_s:7.1f} | ovlp={m.overlap_efficiency:.2f}"
        )
