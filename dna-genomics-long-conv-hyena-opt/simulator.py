"""
Wave 41-42 Lab 4: Sub-Quadratic FFT-Convolutional Hyena/Evo Kernels for 10M-bp Genomic Sequences
with Exact Circular-to-Causal Overlap-Save Tiling (`dna-genomics-long-conv-hyena-opt/`).

Implements:
1. Exact causal linear convolution + Hyena multiplicative gating reference.
2. Novel Algorithm 1 (`Exact-OverlapSave-Tiled-Hyena`): Exact circular-to-causal overlap-save
   tiled FFT convolution with tile size B = 2K, stride S = B - K + 1, exact FP64 parity (<1e-12),
   strict zero future-token leakage, and O(B) L2/SRAM-resident workspace.
3. Novel Algorithm 2 (`Fused-FlashFFTConv-Monarch-Hyena`): Exact 4-step Monarch 2D GEMM FFT
   (B = R x C) fused with Hyena pre-gating and post-gating in SRAM.
4. Falsified Baselines:
   - `Naive-Circular-FFT-NoPad`: Unpadded length-N circular FFT leaking future bases (counterexample).
   - `Quadratic-Attention-10M-bp`: O(N^2) attention at 10M bp (hardware_wall: >100,000x FLOPs).
   - `Unfused-FullSeq-2N-FFT`: Monolithic 2N FFT spilling HBM + unfused gating (overhead_exceeds_gain).
5. NVIDIA B200 Roofline Model at N = 10,000,000 bp, C = 256 channels, K = 32,768.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def direct_causal_hyena_reference(
    v: np.ndarray,
    x_in: np.ndarray,
    x_out: np.ndarray,
    h: np.ndarray,
) -> np.ndarray:
    """Exact time-domain causal Hyena operator: y = x_out * CausalConv(h, x_in * v).
    v, x_in, x_out: (N,), h: (K,)
    """
    u = x_in * v
    full = np.convolve(u, h, mode="full")[: len(u)]
    return x_out * full


def overlap_save_tiled_hyena(
    v: np.ndarray,
    x_in: np.ndarray,
    x_out: np.ndarray,
    h: np.ndarray,
    tile_B: int,
) -> Tuple[np.ndarray, int]:
    """Novel Algorithm 1: Exact Circular-to-Causal Overlap-Save Tiled FFT Hyena.
    Uses tile length B >= K with stride S = B - K + 1. Discards first K-1 circularly
    aliased samples per tile -> bit-exact causal linear convolution with O(B) workspace.
    """
    N = len(v)
    K = len(h)
    assert tile_B >= K + 1, "Tile size B must exceed filter length K"
    S = tile_B - K + 1

    # Precompute length-B real FFT of zero-padded filter h
    h_pad = np.zeros(tile_B, dtype=np.float64)
    h_pad[:K] = h
    H_f = np.fft.rfft(h_pad)

    # Prepend K-1 zeros for exact causal boundary at t=0
    u = x_in * v
    u_padded = np.concatenate([np.zeros(K - 1, dtype=np.float64), u])

    y_conv = np.empty(N, dtype=np.float64)
    n_tiles = math.ceil(N / S)
    for t in range(n_tiles):
        start = t * S
        chunk = u_padded[start : start + tile_B]
        if len(chunk) < tile_B:
            chunk = np.pad(chunk, (0, tile_B - len(chunk)))
        conv_tile = np.fft.irfft(np.fft.rfft(chunk) * H_f, n=tile_B)
        valid = conv_tile[K - 1 :]  # Exact non-aliased causal outputs of length S
        out_end = min(start + S, N)
        y_conv[start:out_end] = valid[: out_end - start]

    return x_out * y_conv, n_tiles


def _dft_matrix(m: int, inverse: bool = False) -> np.ndarray:
    """Exact m x m DFT (or IDFT) matrix for Monarch 2D GEMM FFT factorization."""
    j = np.arange(m)[:, None]
    k = np.arange(m)[None, :]
    sign = 1.0 if inverse else -1.0
    mat = np.exp(sign * 2j * np.pi * (j * k) / m)
    return mat / m if inverse else mat


def monarch_2d_fft(x: np.ndarray, R: int, C: int, inverse: bool = False) -> np.ndarray:
    """Exact 4-step Cooley-Tukey / Monarch matrix-multiply FFT for length B = R * C.
    Maps length-B 1D FFT onto two dense Tensor Core GEMMs (F_R and F_C) + twiddle multiply.
    """
    B = R * C
    X = x.reshape(R, C)
    F_R = _dft_matrix(R, inverse=inverse)
    F_C = _dft_matrix(C, inverse=inverse)
    # Step 1: Column FFTs via GEMM
    Y = F_R @ X
    # Step 2: Twiddle factor multiply
    r_idx = np.arange(R)[:, None]
    c_idx = np.arange(C)[None, :]
    sign = 1.0 if inverse else -1.0
    twiddle = np.exp(sign * 2j * np.pi * (r_idx * c_idx) / B)
    Y = Y * twiddle
    # Step 3: Row FFTs via GEMM
    Z = Y @ F_C.T
    # Step 4: Transpose read-out (standard 4-step index permutation)
    return Z.T.reshape(B)


def fused_monarch_hyena(
    v: np.ndarray,
    x_in: np.ndarray,
    x_out: np.ndarray,
    h: np.ndarray,
    R: int,
    C: int,
) -> np.ndarray:
    """Novel Algorithm 2: Fused FlashFFTConv Monarch-2D GEMM Overlap-Save Hyena.
    Uses exact Monarch B = R * C GEMM FFT fused with input/output gating in SRAM.
    """
    B = R * C
    N = len(v)
    K = len(h)
    S = B - K + 1

    h_pad = np.zeros(B, dtype=np.complex128)
    h_pad[:K] = h
    H_f = monarch_2d_fft(h_pad, R, C, inverse=False)

    # Fused pre-gate + overlap-save tiling
    u_padded = np.concatenate([np.zeros(K - 1, dtype=np.float64), x_in * v])
    out = np.empty(N, dtype=np.float64)
    n_tiles = math.ceil(N / S)
    for t in range(n_tiles):
        start = t * S
        chunk = u_padded[start : start + B]
        if len(chunk) < B:
            chunk = np.pad(chunk, (0, B - len(chunk)))
        X_f = monarch_2d_fft(chunk.astype(np.complex128), R, C, inverse=False)
        conv_tile = monarch_2d_fft(X_f * H_f, R, C, inverse=True).real
        valid = conv_tile[K - 1 :]
        out_end = min(start + S, N)
        # Fused post-gate in SRAM before writing output
        out[start:out_end] = x_out[start:out_end] * valid[: out_end - start]
    return out


def naive_circular_fft_nopad_hyena(
    v: np.ndarray,
    x_in: np.ndarray,
    x_out: np.ndarray,
    h: np.ndarray,
) -> np.ndarray:
    """Falsified Baseline 1: Unpadded length-N circular FFT convolution (leaks future bases!)."""
    N = len(v)
    u = x_in * v
    h_pad = np.zeros(N, dtype=np.float64)
    h_pad[: len(h)] = h
    y_circ = np.fft.irfft(np.fft.rfft(u) * np.fft.rfft(h_pad), n=N)
    return x_out * y_circ


@dataclass
class GenomicsRoofline:
    pathway: str
    workspace_mb_per_ch: float
    flops: float
    hbm_bytes: float
    b200_ms: float


def evaluate_10m_bp_roofline(
    N: int = 10_000_000,
    K: int = 32_768,
    B: int = 65_536,
    C: int = 256,
) -> Dict[str, GenomicsRoofline]:
    """Analytical NVIDIA B200 Roofline (2250 TFLOP/s Tensor Core, 100 TFLOP/s FP32 FFT,
    8.0 TB/s HBM) for a 10M-bp genomic sequence (C=256 channels, BF16/FP16 = 2 B/elem).
    """
    elem_b = 2.0
    S = B - K + 1
    n_tiles = math.ceil(N / S)

    # 1. Quadratic-Attention-10M-bp (dense O(N^2) attention, 1 layer, C=256):
    # FLOPs = 4 * N^2 * C; HBM bytes (even with FlashAttention tiling, still computes 4*N^2*C FLOPs!)
    flops_attn = 4.0 * float(N) * float(N) * C
    bytes_attn = float(N) * float(N) * 2.0  # materialized 1-head score matrix alone = 200 TB!
    t_attn = max(flops_attn / 2250e12, bytes_attn / 8.0e12) * 1e3
    ws_attn = (float(N) * float(N) * elem_b) / 1e6

    # 2. Unfused-FullSeq-2N-FFT:
    # Monolithic 2N-point FFT (2*10M = 20M) spills L2 cache -> requires ~4 HBM passes for radix stages
    # PLUS 4 separate HBM passes for pre-gate (v, x_in -> u) and post-gate (y_conv, x_out -> y).
    N2 = 2 * N
    flops_full = C * (2.0 * 5.0 * N2 * math.log2(N2) + 8.0 * N2)
    bytes_full = C * elem_b * (4.0 * N + 2.0 * N + 8.0 * N2)  # gating + multi-pass HBM FFT
    t_full = max(flops_full / 100e12, bytes_full / 8.0e12) * 1e3
    ws_full = (N2 * 8.0) / 1e6  # FP32 complex workspace per channel

    # 3. Exact-OverlapSave-Tiled-Hyena (B=65536 fits in L2/SRAM, 1 HBM read/write for conv + unfused gating):
    flops_os = C * n_tiles * (2.0 * 5.0 * B * math.log2(B) + 8.0 * B)
    bytes_os = C * elem_b * (6.0 * N)  # read v, x_in, x_out + write/read intermediate u, y_conv + write y
    t_os = max(flops_os / 100e12, bytes_os / 8.0e12) * 1e3
    ws_os = (B * 8.0) / 1e6

    # 4. Fused-FlashFFTConv-Monarch-Hyena (4-factor 16x16x16x16 Monarch MMA on Tensor Cores + fused SRAM gating):
    # Only 1 HBM pass: read v, x_in, x_out (3N), write y (1N) = 4N elements total!
    # 4-factor radix-16 Monarch GEMM FLOPs per tile (fwd + bwd): 2 * 4 * (8 * 16) * B = 1024 * B
    radix_m = 16
    n_factors = max(1, int(round(math.log(B, radix_m))))
    flops_monarch = C * n_tiles * (2.0 * n_factors * (8.0 * radix_m) * B)
    bytes_monarch = C * elem_b * (4.0 * N)
    t_monarch = max(flops_monarch / 2250e12, bytes_monarch / 8.0e12) * 1e3
    ws_monarch = (B * 8.0) / 1e6

    return {
        "Quadratic-Attention-10M-bp": GenomicsRoofline("Quadratic-Attention-10M-bp", ws_attn, flops_attn, bytes_attn, t_attn),
        "Unfused-FullSeq-2N-FFT": GenomicsRoofline("Unfused-FullSeq-2N-FFT", ws_full, flops_full, bytes_full, t_full),
        "Exact-OverlapSave-Tiled-Hyena": GenomicsRoofline("Exact-OverlapSave-Tiled-Hyena", ws_os, flops_os, bytes_os, t_os),
        "Fused-FlashFFTConv-Monarch-Hyena": GenomicsRoofline("Fused-FlashFFTConv-Monarch-Hyena", ws_monarch, flops_monarch, bytes_monarch, t_monarch),
    }


def run_all_experiments(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    N = 1024
    K = 64
    B = 256  # R=16, C=16
    R, C_dim = 16, 16

    v = rng.standard_normal(N)
    x_in = rng.standard_normal(N)
    x_out = rng.standard_normal(N)
    # Exponentially decaying genomic long-conv filter
    h = rng.standard_normal(K) * np.exp(-np.arange(K) / 32.0)

    # 1. Exact parity checks
    ref = direct_causal_hyena_reference(v, x_in, x_out, h)
    os_out, n_tiles = overlap_save_tiled_hyena(v, x_in, x_out, h, tile_B=B)
    mon_out = fused_monarch_hyena(v, x_in, x_out, h, R=R, C=C_dim)
    os_max_err = float(np.max(np.abs(ref - os_out)))
    mon_max_err = float(np.max(np.abs(ref - mon_out)))

    # 2. Strict zero future-token leakage test (perturb tail t >= N//2, check prefix t < N//2)
    v_pert = v.copy()
    v_pert[N // 2 :] += 100.0
    os_pert, _ = overlap_save_tiled_hyena(v_pert, x_in, x_out, h, tile_B=B)
    os_future_leak = float(np.max(np.abs(os_out[: N // 2] - os_pert[: N // 2])))

    # 3. Falsified Baseline 1: Naive-Circular-FFT-NoPad
    circ_out = naive_circular_fft_nopad_hyena(v, x_in, x_out, h)
    circ_pert = naive_circular_fft_nopad_hyena(v_pert, x_in, x_out, h)
    circ_prefix_rel_err = float(np.linalg.norm(ref[: K - 1] - circ_out[: K - 1]) / np.linalg.norm(ref[: K - 1]))
    circ_future_leak = float(np.max(np.abs(circ_out[: K - 1] - circ_pert[: K - 1])))

    # 4. 10M-bp Roofline on NVIDIA B200
    roof = evaluate_10m_bp_roofline(N=10_000_000, K=32_768, B=65_536, C=256)

    return {
        "N": N,
        "K": K,
        "B": B,
        "n_tiles": n_tiles,
        "os_max_err": os_max_err,
        "mon_max_err": mon_max_err,
        "os_future_leak": os_future_leak,
        "circ_prefix_rel_err": circ_prefix_rel_err,
        "circ_future_leak": circ_future_leak,
        "roof": roof,
    }


if __name__ == "__main__":
    res = run_all_experiments()
    rf = res["roof"]
    print(f"Overlap-Save parity err: {res['os_max_err']:.3e} | future leak: {res['os_future_leak']:.3e}")
    print(f"Fused-Monarch parity err: {res['mon_max_err']:.3e}")
    print(f"Naive-Circular-NoPad prefix rel err: {res['circ_prefix_rel_err']:.4f} | future leak: {res['circ_future_leak']:.2f}")
    q = rf["Quadratic-Attention-10M-bp"]
    u = rf["Unfused-FullSeq-2N-FFT"]
    o = rf["Exact-OverlapSave-Tiled-Hyena"]
    m = rf["Fused-FlashFFTConv-Monarch-Hyena"]
    print(f"10M-bp B200: QuadAttn={q.b200_ms:.1f}ms | Unfused2N={u.b200_ms:.2f}ms (ws={u.workspace_mb_per_ch:.1f}MB/ch)")
    print(f"  OverlapSave={o.b200_ms:.2f}ms (ws={o.workspace_mb_per_ch:.2f}MB/ch, {u.workspace_mb_per_ch/o.workspace_mb_per_ch:.0f}x ws red)")
    print(f"  FusedMonarch={m.b200_ms:.2f}ms ({u.b200_ms/m.b200_ms:.1f}x vs Unfused2N, {q.b200_ms/m.b200_ms:.0f}x vs QuadAttn)")
