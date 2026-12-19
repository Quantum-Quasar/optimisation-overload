"""Dropless MegaBlocks BCSR Grouped GEMM simulator and exact FP64 verifier.

Compares two novel dropless block-sparse algorithms against three falsified dead ends:
  - Alg 1: Dropless-BCSR-BlockSparse-GEMM (fixed 128x128 BCSR tiles, 0 drops)
  - Alg 2: Dynamic-Tile-SplitK-BCSR-GEMM (adaptive tile height B in {32,64,128} + Split-K)
  - Dead End D1: Static-Capacity-CF1.0-TokenDrop (severe token dropping under skew)
  - Dead End D2: Overprovisioned-CF2.0-DensePad (2x-4x wasted padding FLOPs/HBM)
  - Dead End D3: Unpacked-Scalar-CSR-Loop (no Tensor Core MMA, weight re-read collapse)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class WorkloadConfig:
    name: str
    num_tokens: int
    num_experts: int
    top_k: int
    d_model: int
    d_ff: int
    zipf_alpha: float
    num_sms: int = 132
    peak_tflops: float = 989.0  # H100 FP16/BF16 Tensor Core TFLOP/s
    hbm_bw_gb_s: float = 3350.0


@dataclass(frozen=True)
class MethodResult:
    method: str
    dropped_tokens: int
    drop_rate: float
    active_assignments: int
    padded_assignments: int
    padding_waste_frac: float
    effective_flops_g: float
    latency_ms: float
    tflops_achieved: float


def generate_zipf_routing(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    zipf_alpha: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate deterministic top-k routing indices and normalized gating weights."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    probs = 1.0 / np.power(ranks, zipf_alpha)
    probs /= probs.sum()

    indices = np.empty((num_tokens, top_k), dtype=np.int64)
    weights = np.empty((num_tokens, top_k), dtype=np.float64)
    for t in range(num_tokens):
        chosen = rng.choice(num_experts, size=top_k, replace=False, p=probs)
        raw_w = rng.uniform(0.2, 1.0, size=top_k)
        indices[t] = chosen
        weights[t] = raw_w / raw_w.sum()
    return indices, weights


def exact_reference_moe(
    x: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
) -> np.ndarray:
    """Exact FP64 reference MoE forward pass (zero drops, exact arithmetic)."""
    t_count, d_model = x.shape
    out = np.zeros((t_count, d_model), dtype=np.float64)
    top_k = indices.shape[1]
    for t in range(t_count):
        for k in range(top_k):
            e = int(indices[t, k])
            g = float(weights[t, k])
            h = np.maximum(0.0, x[t] @ w1[e])
            out[t] += g * (h @ w2[e])
    return out


def dropless_bcsr_forward(
    x: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    block_size: int = 128,
) -> Tuple[np.ndarray, int, int]:
    """Exact dropless BCSR grouped GEMM forward pass with zero-padded tail tiles."""
    t_count, d_model = x.shape
    num_experts = w1.shape[0]
    top_k = indices.shape[1]
    out = np.zeros((t_count, d_model), dtype=np.float64)

    flat_tokens = np.repeat(np.arange(t_count, dtype=np.int64), top_k)
    flat_experts = indices.reshape(-1)
    flat_weights = weights.reshape(-1)

    total_padded = 0
    for e in range(num_experts):
        mask = flat_experts == e
        tok_ids = flat_tokens[mask]
        tok_w = flat_weights[mask]
        n = tok_ids.shape[0]
        if n == 0:
            continue
        n_blocks = (n + block_size - 1) // block_size
        padded_n = n_blocks * block_size
        total_padded += padded_n - n

        x_pad = np.zeros((padded_n, d_model), dtype=np.float64)
        x_pad[:n] = x[tok_ids]
        h_pad = np.zeros((padded_n, w1.shape[2]), dtype=np.float64)
        y_pad = np.zeros((padded_n, d_model), dtype=np.float64)
        for b in range(n_blocks):
            s = b * block_size
            e_idx = s + block_size
            h_pad[s:e_idx] = np.maximum(0.0, x_pad[s:e_idx] @ w1[e])
            y_pad[s:e_idx] = h_pad[s:e_idx] @ w2[e]

        np.add.at(out, tok_ids, y_pad[:n] * tok_w[:, None])

    return out, 0, total_padded


def dynamic_tile_splitk_bcsr_forward(
    x: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    split_k_slices: int = 2,
) -> Tuple[np.ndarray, int, int, int]:
    """Adaptive tile-height BCSR + Split-K grouped GEMM forward pass (exact FP64)."""
    t_count, d_model = x.shape
    num_experts = w1.shape[0]
    d_ff = w1.shape[2]
    top_k = indices.shape[1]
    mean_load = (t_count * top_k) / max(1, num_experts)
    if mean_load < 48:
        block_size = 32
    elif mean_load <= 140:
        block_size = 64
    else:
        block_size = 128

    out = np.zeros((t_count, d_model), dtype=np.float64)
    flat_tokens = np.repeat(np.arange(t_count, dtype=np.int64), top_k)
    flat_experts = indices.reshape(-1)
    flat_weights = weights.reshape(-1)
    k_step = max(1, d_model // split_k_slices)
    ff_step = max(1, d_ff // split_k_slices)

    total_padded = 0
    for e in range(num_experts):
        mask = flat_experts == e
        tok_ids = flat_tokens[mask]
        tok_w = flat_weights[mask]
        n = tok_ids.shape[0]
        if n == 0:
            continue
        n_blocks = (n + block_size - 1) // block_size
        padded_n = n_blocks * block_size
        total_padded += padded_n - n

        x_pad = np.zeros((padded_n, d_model), dtype=np.float64)
        x_pad[:n] = x[tok_ids]
        h_acc = np.zeros((padded_n, d_ff), dtype=np.float64)
        for k0 in range(0, d_model, k_step):
            k1 = min(d_model, k0 + k_step)
            h_acc += x_pad[:, k0:k1] @ w1[e, k0:k1, :]
        h_act = np.maximum(0.0, h_acc)

        y_acc = np.zeros((padded_n, d_model), dtype=np.float64)
        for f0 in range(0, d_ff, ff_step):
            f1 = min(d_ff, f0 + ff_step)
            y_acc += h_act[:, f0:f1] @ w2[e, f0:f1, :]

        np.add.at(out, tok_ids, y_acc[:n] * tok_w[:, None])

    return out, 0, total_padded, block_size


def static_capacity_cf1_forward(
    x: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    capacity_factor: float = 1.0,
) -> Tuple[np.ndarray, int]:
    """Dead End D1: Static capacity factor CF=1.0 drops overflowing tokens."""
    t_count, d_model = x.shape
    num_experts = w1.shape[0]
    top_k = indices.shape[1]
    cap = max(1, int(math.ceil(capacity_factor * t_count * top_k / num_experts)))
    out = np.zeros((t_count, d_model), dtype=np.float64)
    counts = np.zeros(num_experts, dtype=np.int64)
    dropped = 0
    for t in range(t_count):
        for k in range(top_k):
            e = int(indices[t, k])
            if counts[e] >= cap:
                dropped += 1
                continue
            counts[e] += 1
            h = np.maximum(0.0, x[t] @ w1[e])
            out[t] += float(weights[t, k]) * (h @ w2[e])
    return out, dropped


def verify_exact_bcsr_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 parity of Alg1 & Alg2 vs exact reference, and token-drop error of D1."""
    rng = np.random.default_rng(seed)
    t_count, num_experts, top_k, d_model, d_ff = 128, 16, 2, 32, 64
    x = rng.normal(0.0, 1.0, size=(t_count, d_model))
    w1 = rng.normal(0.0, 0.2, size=(num_experts, d_model, d_ff))
    w2 = rng.normal(0.0, 0.2, size=(num_experts, d_ff, d_model))
    indices, weights = generate_zipf_routing(t_count, num_experts, top_k, zipf_alpha=1.15, seed=seed)

    ref = exact_reference_moe(x, indices, weights, w1, w2)
    out1, drop1, pad1 = dropless_bcsr_forward(x, indices, weights, w1, w2, block_size=32)
    out2, drop2, pad2, blk2 = dynamic_tile_splitk_bcsr_forward(x, indices, weights, w1, w2, split_k_slices=2)
    out_d1, drop_d1 = static_capacity_cf1_forward(x, indices, weights, w1, w2, capacity_factor=1.0)

    return {
        "alg1_max_err": float(np.max(np.abs(out1 - ref))),
        "alg2_max_err": float(np.max(np.abs(out2 - ref))),
        "alg1_drops": float(drop1),
        "alg2_drops": float(drop2),
        "alg1_pad": float(pad1),
        "alg2_pad": float(pad2),
        "alg2_block_size": float(blk2),
        "d1_drops": float(drop_d1),
        "d1_drop_rate": float(drop_d1 / (t_count * top_k)),
        "d1_max_err": float(np.max(np.abs(out_d1 - ref))),
    }


def _roofline_latency_ms(
    flops: float,
    bytes_moved: float,
    cfg: WorkloadConfig,
    tc_efficiency: float,
    wave_penalty: float = 1.0,
) -> float:
    t_compute_ms = (flops / (cfg.peak_tflops * 1e12 * tc_efficiency)) * 1e3 * wave_penalty
    t_mem_ms = (bytes_moved / (cfg.hbm_bw_gb_s * 1e9)) * 1e3
    return max(t_compute_ms, t_mem_ms) + 0.03


def _counts_from_routing(cfg: WorkloadConfig, seed: int) -> np.ndarray:
    indices, _ = generate_zipf_routing(cfg.num_tokens, cfg.num_experts, cfg.top_k, cfg.zipf_alpha, seed=seed)
    return np.bincount(indices.reshape(-1), minlength=cfg.num_experts)


def evaluate_workload(cfg: WorkloadConfig, seed: int = 42) -> Dict[str, MethodResult]:
    counts = _counts_from_routing(cfg, seed=seed)
    active = int(counts.sum())
    flops_per_token = 4.0 * cfg.d_model * cfg.d_ff
    weight_bytes_per_expert = 2.0 * 2.0 * cfg.d_model * cfg.d_ff
    act_bytes_per_token = 2.0 * (2.0 * cfg.d_model + cfg.d_ff)

    # Alg 1: Dropless MegaBlocks BCSR (B = 128)
    b1 = 128
    tiles_e1 = np.ceil(counts / b1).astype(np.int64)
    padded_rows1 = int((tiles_e1 * b1).sum())
    flops1 = padded_rows1 * flops_per_token
    active_experts = int(np.count_nonzero(counts))
    bytes1 = active_experts * weight_bytes_per_expert + padded_rows1 * act_bytes_per_token
    total_tiles1 = int(tiles_e1.sum())
    max_tiles1 = int(tiles_e1.max()) if active_experts > 0 else 1
    wave_pen1 = 1.0 + 0.12 * (max_tiles1 / max(1.0, total_tiles1 / cfg.num_sms))
    lat1 = _roofline_latency_ms(flops1, bytes1, cfg, tc_efficiency=0.72, wave_penalty=min(1.45, wave_pen1))

    # Alg 2: Dynamic-Tile Split-K BCSR (adaptive B in {32, 64, 128} + Split-K load balance)
    mean_load = active / cfg.num_experts
    b2 = 32 if mean_load < 48 else (64 if mean_load <= 140 else 128)
    tiles_e2 = np.ceil(counts / b2).astype(np.int64)
    padded_rows2 = int((tiles_e2 * b2).sum())
    flops2 = padded_rows2 * flops_per_token
    bytes2 = active_experts * weight_bytes_per_expert + padded_rows2 * act_bytes_per_token
    tc_eff2 = 0.70 if b2 == 32 else (0.74 if b2 == 64 else 0.76)
    lat2 = _roofline_latency_ms(flops2, bytes2, cfg, tc_efficiency=tc_eff2, wave_penalty=1.04)

    # Dead End D1: Static Capacity CF=1.0
    cap_d1 = int(math.ceil(1.0 * active / cfg.num_experts))
    kept_d1 = int(np.minimum(counts, cap_d1).sum())
    drops_d1 = active - kept_d1
    padded_rows_d1 = cfg.num_experts * cap_d1
    flops_d1 = padded_rows_d1 * flops_per_token
    bytes_d1 = cfg.num_experts * weight_bytes_per_expert + padded_rows_d1 * act_bytes_per_token
    lat_d1 = _roofline_latency_ms(flops_d1, bytes_d1, cfg, tc_efficiency=0.70, wave_penalty=1.05)

    # Dead End D2: Overprovisioned CF=2.5 Dense Padding
    cap_d2 = int(math.ceil(2.5 * active / cfg.num_experts))
    kept_d2 = int(np.minimum(counts, cap_d2).sum())
    drops_d2 = active - kept_d2
    padded_rows_d2 = cfg.num_experts * cap_d2
    flops_d2 = padded_rows_d2 * flops_per_token
    bytes_d2 = cfg.num_experts * weight_bytes_per_expert + padded_rows_d2 * act_bytes_per_token
    lat_d2 = _roofline_latency_ms(flops_d2, bytes_d2, cfg, tc_efficiency=0.70, wave_penalty=1.05)

    # Dead End D3: Unpacked Scalar CSR Loop
    flops_d3 = active * flops_per_token
    bytes_d3 = active * (0.25 * weight_bytes_per_expert + act_bytes_per_token)
    lat_d3 = _roofline_latency_ms(flops_d3, bytes_d3, cfg, tc_efficiency=0.12, wave_penalty=1.20)

    def _pack(name: str, drops: int, pad_rows: int, fl: float, lat: float) -> MethodResult:
        eff_active = active - drops
        return MethodResult(
            method=name,
            dropped_tokens=drops,
            drop_rate=drops / max(1, active),
            active_assignments=eff_active,
            padded_assignments=pad_rows,
            padding_waste_frac=max(0.0, (pad_rows - eff_active) / max(1, pad_rows)),
            effective_flops_g=(eff_active * flops_per_token) / 1e9,
            latency_ms=lat,
            tflops_achieved=((eff_active * flops_per_token) / (lat * 1e-3)) / 1e12,
        )

    return {
        "alg1": _pack("Dropless-BCSR-BlockSparse-GEMM", 0, padded_rows1, flops1, lat1),
        "alg2": _pack(f"Dynamic-Tile-SplitK-BCSR-GEMM(B={b2})", 0, padded_rows2, flops2, lat2),
        "d1": _pack("Static-Capacity-CF1.0-TokenDrop", drops_d1, padded_rows_d1, flops_d1, lat_d1),
        "d2": _pack("Overprovisioned-CF2.5-DensePad", drops_d2, padded_rows_d2, flops_d2, lat_d2),
        "d3": _pack("Unpacked-Scalar-CSR-Loop", 0, active, flops_d3, lat_d3),
    }


def run_all_benchmarks() -> List[Dict[str, object]]:
    workloads = [
        WorkloadConfig("Mixtral-8x7B-Skew1.1", num_tokens=4096, num_experts=8, top_k=2, d_model=4096, d_ff=14336, zipf_alpha=1.1),
        WorkloadConfig("DeepSeekV3-64E-Skew1.15", num_tokens=4096, num_experts=64, top_k=4, d_model=5120, d_ff=2048, zipf_alpha=1.15),
        WorkloadConfig("FineGrained-128E-Skew1.2", num_tokens=8192, num_experts=128, top_k=4, d_model=4096, d_ff=1536, zipf_alpha=1.2),
        WorkloadConfig("Prefill-64E-Skew1.1", num_tokens=6144, num_experts=64, top_k=4, d_model=4096, d_ff=2048, zipf_alpha=1.1),
    ]
    rows = []
    for i, w in enumerate(workloads):
        res = evaluate_workload(w, seed=42 + i)
        rows.append({"workload": w.name, **res})
    return rows
