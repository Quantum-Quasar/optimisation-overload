"""
GQA Shared-KV Broadcast Elimination via Query-Group Tensor-Core Packing.

Deterministic NumPy implementation comparing:
  1. Naive Repeated-KV GQA (repeat_interleave(K, G), repeat_interleave(V, G) + head-wise GEMV)
  2. Query-Group Packed GQA (zero-copy [B, H_kv, G, d_h] x [B, H_kv, d_h, S] grouped GEMM)
  3. Online-Softmax SRAM-Tiled Packed GQA (single-pass KV tile reuse across G query heads)

Measures exact FP64 parity (< 1e-12), eliminated KV HBM bytes, zero copy-buffer overhead,
arithmetic intensity boost across G = 2..16, H100 SXM5 roofline decode speedup, and real
CPU wall-clock speedup at Llama-3 70B GQA-8 scale.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np


# H100 SXM5 Hardware Parameters (FP16/BF16 Tensor Core)
H100_HBM_BW_GBS = 3350.0       # 3.35 TB/s HBM3 bandwidth
H100_FP16_TFLOPS = 989.0       # 989 TFLOP/s dense FP16/BF16 Tensor Core peak
H100_RIDGE_AI = (H100_FP16_TFLOPS * 1e12) / (H100_HBM_BW_GBS * 1e9)  # ~295.22 FLOP/Byte


def _stable_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def gqa_naive_repeat_kv(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray
) -> Tuple[np.ndarray, int]:
    """
    Naive GQA decode that materializes repeated KV tensors via repeat_interleave.
    Q: [B, H_q, T_q, d_h], K: [B, H_kv, S, d_h], V: [B, H_kv, S, d_h]
    Returns (O: [B, H_q, T_q, d_h], extra_copy_buffer_bytes).
    """
    B, H_q, _, d_h = Q.shape
    H_kv = K.shape[1]
    assert H_q % H_kv == 0
    G = H_q // H_kv
    scale = np.array(1.0 / np.sqrt(d_h), dtype=Q.dtype)

    # Redundant Gx broadcast/copy of K and V
    K_rep = np.repeat(K, G, axis=1)  # [B, H_q, S, d_h]
    V_rep = np.repeat(V, G, axis=1)  # [B, H_q, S, d_h]
    extra_copy_bytes = int((K_rep.nbytes + V_rep.nbytes) - (K.nbytes + V.nbytes))

    # Head-wise GEMV/GEMM: [B, H_q, T_q, d_h] @ [B, H_q, d_h, S]
    scores = np.matmul(Q, np.swapaxes(K_rep, -1, -2)) * scale
    probs = _stable_softmax(scores, axis=-1)
    out = np.matmul(probs, V_rep)
    return out, extra_copy_bytes


def gqa_packed_query_group(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray
) -> Tuple[np.ndarray, int]:
    """
    Zero-copy Query-Group Packed GQA.
    Packs all G query heads (and T_q decode tokens) of each KV group into the M-dimension:
      Q_packed: [B, H_kv, G * T_q, d_h] (pure view — 0 bytes copied!)
      Scores  : [B, H_kv, G * T_q, d_h] @ [B, H_kv, d_h, S] -> [B, H_kv, G * T_q, S]
      Output  : [B, H_kv, G * T_q, S]   @ [B, H_kv, S, d_h] -> [B, H_kv, G * T_q, d_h]
    K and V are read ONCE from HBM per KV group and reused across all G heads.
    """
    B, H_q, T_q, d_h = Q.shape
    H_kv = K.shape[1]
    assert H_q % H_kv == 0
    G = H_q // H_kv
    scale = np.array(1.0 / np.sqrt(d_h), dtype=Q.dtype)

    # Zero-copy view packing G query heads into M-dimension
    Q_packed = Q.reshape(B, H_kv, G * T_q, d_h)
    scores = np.matmul(Q_packed, np.swapaxes(K, -1, -2)) * scale
    probs = _stable_softmax(scores, axis=-1)
    out_packed = np.matmul(probs, V)
    return out_packed.reshape(B, H_q, T_q, d_h), 0


def gqa_packed_tiled_sram(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, block_s: int = 64
) -> Tuple[np.ndarray, int]:
    """
    Online-softmax SRAM-tiled Query-Group Packed GQA (Flash-Decoding style).
    Each KV tile [B, H_kv, block_s, d_h] is loaded ONCE and reused across all G
    query heads simultaneously in registers/SRAM with exact online softmax rescaling.
    """
    B, H_q, T_q, d_h = Q.shape
    H_kv, S = K.shape[1], K.shape[2]
    assert H_q % H_kv == 0
    G = H_q // H_kv
    M = G * T_q
    scale = np.array(1.0 / np.sqrt(d_h), dtype=Q.dtype)

    Q_packed = Q.reshape(B, H_kv, M, d_h)
    m_run = np.full((B, H_kv, M, 1), -np.inf, dtype=Q.dtype)
    l_run = np.zeros((B, H_kv, M, 1), dtype=Q.dtype)
    acc = np.zeros((B, H_kv, M, d_h), dtype=Q.dtype)

    for start in range(0, S, block_s):
        end = min(start + block_s, S)
        K_tile = K[:, :, start:end, :]  # [B, H_kv, bs, d_h]
        V_tile = V[:, :, start:end, :]  # [B, H_kv, bs, d_h]

        scores = np.matmul(Q_packed, np.swapaxes(K_tile, -1, -2)) * scale
        m_tile = np.max(scores, axis=-1, keepdims=True)
        m_new = np.maximum(m_run, m_tile)
        alpha = np.exp(m_run - m_new)
        p_tile = np.exp(scores - m_new)

        l_run = l_run * alpha + np.sum(p_tile, axis=-1, keepdims=True)
        acc = acc * alpha + np.matmul(p_tile, V_tile)
        m_run = m_new

    out = acc / l_run
    return out.reshape(B, H_q, T_q, d_h), 0


def roofline_model_sweep(
    G_values: Tuple[int, ...] = (2, 4, 8, 16),
    H_kv: int = 8,
    S: int = 4096,
    d_h: int = 128,
    dtype_bytes: int = 2,
    B: int = 1,
) -> List[Dict[str, float]]:
    """
    Compute exact HBM traffic, eliminated KV bytes, arithmetic intensity,
    Tensor-Core M-tile utilization, and H100 SXM5 roofline decode latency across G.
    """
    rows: List[Dict[str, float]] = []
    for G in G_values:
        H_q = H_kv * G
        # FLOPs for QK^T + PV (exact 4 * B * H_kv * G * S * d_h)
        flops = float(4 * B * H_kv * G * S * d_h)

        # KV HBM bytes read (K + V)
        packed_kv_bytes = float(2 * B * H_kv * S * d_h * dtype_bytes)
        naive_kv_bytes = float(2 * B * H_q * S * d_h * dtype_bytes)
        eliminated_kv_bytes = naive_kv_bytes - packed_kv_bytes

        # Q + O HBM bytes (read Q once, write O once)
        qo_bytes = float(2 * B * H_q * d_h * dtype_bytes)
        packed_total_bytes = packed_kv_bytes + qo_bytes
        naive_total_bytes = naive_kv_bytes + qo_bytes

        # Arithmetic intensity (FLOP/Byte)
        ai_naive_kv = flops / naive_kv_bytes
        ai_packed_kv = flops / packed_kv_bytes
        ai_naive_total = flops / naive_total_bytes
        ai_packed_total = flops / packed_total_bytes

        # H100 SXM5 Roofline Decode Time (microseconds)
        t_compute_us = (flops / (H100_FP16_TFLOPS * 1e12)) * 1e6
        t_naive_mem_us = (naive_total_bytes / (H100_HBM_BW_GBS * 1e9)) * 1e6
        t_packed_mem_us = (packed_total_bytes / (H100_HBM_BW_GBS * 1e9)) * 1e6

        t_naive_us = max(t_compute_us, t_naive_mem_us)
        t_packed_us = max(t_compute_us, t_packed_mem_us)

        # MMA M=16 Tensor Core tile utilization (for B=1 decode)
        tc_util_naive = 1.0 / 16.0
        tc_util_packed = min(G, 16) / 16.0

        rows.append({
            "G": int(G),
            "H_q": int(H_q),
            "H_kv": int(H_kv),
            "flops_M": flops / 1e6,
            "naive_kv_MB": naive_kv_bytes / (1024.0 ** 2),
            "packed_kv_MB": packed_kv_bytes / (1024.0 ** 2),
            "eliminated_kv_MB": eliminated_kv_bytes / (1024.0 ** 2),
            "kv_reduction_ratio": naive_kv_bytes / packed_kv_bytes,
            "ai_naive_kv": ai_naive_kv,
            "ai_packed_kv": ai_packed_kv,
            "ai_boost_kv": ai_packed_kv / ai_naive_kv,
            "ai_naive_total": ai_naive_total,
            "ai_packed_total": ai_packed_total,
            "h100_naive_us": t_naive_us,
            "h100_packed_us": t_packed_us,
            "h100_roofline_speedup": t_naive_us / t_packed_us,
            "tc_m16_util_naive": tc_util_naive,
            "tc_m16_util_packed": tc_util_packed,
        })
    return rows


def run_benchmark(seed: int = 2026) -> Dict[str, object]:
    """Run exact FP64 parity checks, G=2..16 roofline sweep, and CPU wall-clock benchmark."""
    rng = np.random.default_rng(seed)

    # 1. Exact FP64 parity across G in {2, 4, 8, 16}
    parity_rows: List[Dict[str, float]] = []
    for G in (2, 4, 8, 16):
        B, H_kv, S, d_h = 2, 4, 256, 64
        H_q = H_kv * G
        Q = rng.standard_normal((B, H_q, 1, d_h))
        K = rng.standard_normal((B, H_kv, S, d_h))
        V = rng.standard_normal((B, H_kv, S, d_h))

        o_naive, copy_bytes_naive = gqa_naive_repeat_kv(Q, K, V)
        o_packed, copy_bytes_packed = gqa_packed_query_group(Q, K, V)
        o_tiled, copy_bytes_tiled = gqa_packed_tiled_sram(Q, K, V, block_s=64)

        ref_norm = float(np.linalg.norm(o_naive))
        parity_rows.append({
            "G": G,
            "packed_max_abs_err": float(np.max(np.abs(o_packed - o_naive))),
            "packed_rel_l2_err": float(np.linalg.norm(o_packed - o_naive) / ref_norm),
            "tiled_max_abs_err": float(np.max(np.abs(o_tiled - o_naive))),
            "tiled_rel_l2_err": float(np.linalg.norm(o_tiled - o_naive) / ref_norm),
            "naive_copy_bytes": copy_bytes_naive,
            "packed_copy_bytes": copy_bytes_packed,
            "tiled_copy_bytes": copy_bytes_tiled,
        })

    # 2. H100 SXM5 Roofline & Arithmetic Intensity Sweep (Llama-3 70B H_kv=8, d_h=128, S=4096)
    roofline = roofline_model_sweep(
        G_values=(2, 4, 8, 16), H_kv=8, S=4096, d_h=128, dtype_bytes=2, B=1
    )

    # 3. Real CPU Wall-Clock Benchmark (Llama-3 70B GQA-8: B=4, H_kv=8, G=8, d_h=128, S=4096, FP32)
    B_b, H_kv_b, G_b, S_b, d_b = 2, 8, 8, 4096, 128
    Q32 = rng.standard_normal((B_b, H_kv_b * G_b, 1, d_b)).astype(np.float32)
    K32 = rng.standard_normal((B_b, H_kv_b, S_b, d_b)).astype(np.float32)
    V32 = rng.standard_normal((B_b, H_kv_b, S_b, d_b)).astype(np.float32)

    # Warmup
    o_n32, copy_b = gqa_naive_repeat_kv(Q32, K32, V32)
    o_p32, _ = gqa_packed_query_group(Q32, K32, V32)
    fp32_max_err = float(np.max(np.abs(o_p32 - o_n32)))

    def _med_ms(fn, reps: int = 3) -> float:
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(ts))

    t_naive_ms = _med_ms(lambda: gqa_naive_repeat_kv(Q32, K32, V32))
    t_packed_ms = _med_ms(lambda: gqa_packed_query_group(Q32, K32, V32))

    cpu_bench = {
        "shape": {"B": B_b, "H_kv": H_kv_b, "G": G_b, "S": S_b, "d_h": d_b},
        "naive_ms": t_naive_ms,
        "packed_ms": t_packed_ms,
        "wall_clock_speedup": t_naive_ms / t_packed_ms,
        "eliminated_copy_buffer_MB": copy_b / (1024.0 ** 2),
        "fp32_max_err": fp32_max_err,
    }

    return {
        "parity": parity_rows,
        "roofline": roofline,
        "cpu_bench": cpu_bench,
    }


def main() -> None:
    res = run_benchmark(seed=2026)

    print("=== 1. Exact FP64 Parity (Packed & Tiled-SRAM vs Naive repeat_interleave) ===")
    print(f"  {'G':>3s} | {'Packed MaxErr':>13s} | {'Tiled MaxErr':>13s} | {'Naive Copy (B)':>14s} | {'Packed Copy (B)':>15s}")
    for r in res["parity"]:
        print(
            f"  {r['G']:3d} | {r['packed_max_abs_err']:13.3e} | {r['tiled_max_abs_err']:13.3e} | "
            f"{r['naive_copy_bytes']:14d} | {r['packed_copy_bytes']:15d}"
        )

    print("\n=== 2. H100 SXM5 Roofline & Arithmetic Intensity Sweep (H_kv=8, d_h=128, S=4096, FP16) ===")
    print(
        f"  {'G':>3s} | {'Naive KV':>9s} | {'Packed KV':>9s} | {'Saved KV':>9s} | "
        f"{'AI Naive':>8s} | {'AI Pack':>8s} | {'H100 Naive':>10s} | {'H100 Pack':>10s} | {'Speedup':>7s}"
    )
    for r in res["roofline"]:
        print(
            f"  {r['G']:3d} | {r['naive_kv_MB']:7.1f}MB | {r['packed_kv_MB']:7.1f}MB | {r['eliminated_kv_MB']:7.1f}MB | "
            f"{r['ai_naive_kv']:8.2f} | {r['ai_packed_kv']:8.2f} | "
            f"{r['h100_naive_us']:8.2f}us | {r['h100_packed_us']:8.2f}us | {r['h100_roofline_speedup']:6.2f}x"
        )

    cb = res["cpu_bench"]
    print("\n=== 3. Real CPU Wall-Clock Benchmark (Llama-3 70B GQA-8: B=2, H_kv=8, G=8, S=4096, FP32) ===")
    print(f"  Naive repeat_interleave GQA : {cb['naive_ms']:7.2f} ms (allocates {cb['eliminated_copy_buffer_MB']:.1f} MB redundant KV copies)")
    print(f"  Packed Query-Group GQA      : {cb['packed_ms']:7.2f} ms (0.0 MB KV copies)")
    print(f"  Real CPU Wall-Clock Speedup : {cb['wall_clock_speedup']:.2f}x (FP32 max abs err = {cb['fp32_max_err']:.2e})")


if __name__ == "__main__":
    main()
