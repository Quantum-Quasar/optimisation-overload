"""Simulator for `differential-transformer-fused-attn`.

Fused two-stream Differential Transformer attention eliminating double HBM reads
and canceling common-mode attention noise:
- Novel Algorithm 1: `Fused-SinglePass-DiffFlash` (single-pass V tile load in SRAM, dual online softmax (m1, l1, O1) & (m2, l2, O2), fused subtraction + RMSNorm epilogue)
- Novel Algorithm 2: `Fused-SplitK-DiffDecode-SharedV` (Split-K parallel decode over long KV contexts sharing V load in SRAM with exact log-sum-exp dual-stream merge)
- Dead End D1: `Naive-TwoCall-FlashAttn` (2 separate FlashAttention calls reading V twice + writing O1, O2 to HBM + 3rd subtract/norm kernel)
- Dead End D2: `SingleAccum-SharedDenom-Approx` (attempts to share 1 online-softmax denominator across both streams -> catastrophic exactness failure)
- Dead End D3: `Standard-SingleStream-Softmax` (no differential cancellation -> fails to suppress common-mode distractor noise)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class DiffAttnConfig:
    name: str
    batch_size: int
    num_heads: int
    seq_len: int
    head_dim_qk: int  # d per sub-stream (Q1, Q2 each have head_dim_qk)
    head_dim_v: int   # 2 * head_dim_qk
    split_k: int = 8
    bytes_per_elem: int = 2  # BF16
    hbm_bw_tbps: float = 3.35  # H100 SXM5
    peak_tflops: float = 989.0


@dataclass(frozen=True)
class DiffAttnMetrics:
    pathway: str
    launches: int
    v_hbm_reads: int
    intermediate_o_hbm_bytes: int
    total_hbm_bytes: int
    latency_us: float


def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _rmsnorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms


def reference_twocall_diff_attn_fp64(
    q1: np.ndarray,
    q2: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
    v: np.ndarray,
    lam: float,
    lam_init: float = 0.8,
) -> np.ndarray:
    """Golden FP64 Differential Transformer attention: RMSNorm((softmax(Q1 K1^T/sqrt(d)) - lam*softmax(Q2 K2^T/sqrt(d))) V) * (1 - lam_init)."""
    d = q1.shape[-1]
    scale = 1.0 / math.sqrt(d)
    p1 = _softmax((q1 @ k1.T) * scale)
    p2 = _softmax((q2 @ k2.T) * scale)
    o1 = p1 @ v
    o2 = p2 @ v
    diff = o1 - lam * o2
    return _rmsnorm(diff) * (1.0 - lam_init)


def fused_singlepass_diffflash_fp64(
    q1: np.ndarray,
    q2: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
    v: np.ndarray,
    lam: float,
    lam_init: float = 0.8,
    tile_n: int = 16,
) -> Tuple[np.ndarray, int]:
    """Novel Algorithm 1: Single-pass V-tile SRAM online-softmax Differential FlashAttention."""
    M, d = q1.shape
    N, dv = v.shape
    scale = 1.0 / math.sqrt(d)

    m1 = np.full((M, 1), -np.inf, dtype=np.float64)
    l1 = np.zeros((M, 1), dtype=np.float64)
    o1 = np.zeros((M, dv), dtype=np.float64)

    m2 = np.full((M, 1), -np.inf, dtype=np.float64)
    l2 = np.zeros((M, 1), dtype=np.float64)
    o2 = np.zeros((M, dv), dtype=np.float64)

    v_tile_loads = 0
    for start in range(0, N, tile_n):
        end = min(start + tile_n, N)
        k1_t = k1[start:end]
        k2_t = k2[start:end]
        v_t = v[start:end]
        v_tile_loads += 1  # Loaded ONCE into SRAM and shared by both streams

        s1 = (q1 @ k1_t.T) * scale
        m1_new = np.maximum(m1, np.max(s1, axis=-1, keepdims=True))
        a1 = np.exp(m1 - m1_new)
        p1 = np.exp(s1 - m1_new)
        l1 = a1 * l1 + np.sum(p1, axis=-1, keepdims=True)
        o1 = a1 * o1 + p1 @ v_t
        m1 = m1_new

        s2 = (q2 @ k2_t.T) * scale
        m2_new = np.maximum(m2, np.max(s2, axis=-1, keepdims=True))
        a2 = np.exp(m2 - m2_new)
        p2 = np.exp(s2 - m2_new)
        l2 = a2 * l2 + np.sum(p2, axis=-1, keepdims=True)
        o2 = a2 * o2 + p2 @ v_t
        m2 = m2_new

    diff = (o1 / l1) - lam * (o2 / l2)
    out = _rmsnorm(diff) * (1.0 - lam_init)
    return out, v_tile_loads


def fused_splitk_diffdecode_sharedv_fp64(
    q1: np.ndarray,
    q2: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
    v: np.ndarray,
    lam: float,
    lam_init: float = 0.8,
    split_k: int = 4,
) -> Tuple[np.ndarray, int]:
    """Novel Algorithm 2: Split-K parallel decode with single-pass shared V + exact LSE merge."""
    M, d = q1.shape
    N, dv = v.shape
    scale = 1.0 / math.sqrt(d)
    chunk = (N + split_k - 1) // split_k

    # Parallel Split-K partials for both streams
    partials = []
    v_reads = 0
    for s in range(split_k):
        st = s * chunk
        en = min(st + chunk, N)
        if st >= en:
            continue
        k1_c, k2_c, v_c = k1[st:en], k2[st:en], v[st:en]
        v_reads += (en - st)

        s1 = (q1 @ k1_c.T) * scale
        m1_c = np.max(s1, axis=-1, keepdims=True)
        e1_c = np.exp(s1 - m1_c)
        l1_c = np.sum(e1_c, axis=-1, keepdims=True)
        o1_c = e1_c @ v_c

        s2 = (q2 @ k2_c.T) * scale
        m2_c = np.max(s2, axis=-1, keepdims=True)
        e2_c = np.exp(s2 - m2_c)
        l2_c = np.sum(e2_c, axis=-1, keepdims=True)
        o2_c = e2_c @ v_c
        partials.append((m1_c, l1_c, o1_c, m2_c, l2_c, o2_c))

    # Exact log-sum-exp reduction across Split-K partitions
    m1_g = np.max([p[0] for p in partials], axis=0)
    m2_g = np.max([p[3] for p in partials], axis=0)
    l1_g = np.zeros((M, 1), dtype=np.float64)
    o1_g = np.zeros((M, dv), dtype=np.float64)
    l2_g = np.zeros((M, 1), dtype=np.float64)
    o2_g = np.zeros((M, dv), dtype=np.float64)
    for m1_c, l1_c, o1_c, m2_c, l2_c, o2_c in partials:
        w1 = np.exp(m1_c - m1_g)
        l1_g += w1 * l1_c
        o1_g += w1 * o1_c
        w2 = np.exp(m2_c - m2_g)
        l2_g += w2 * l2_c
        o2_g += w2 * o2_c

    diff = (o1_g / l1_g) - lam * (o2_g / l2_g)
    return _rmsnorm(diff) * (1.0 - lam_init), v_reads


def dead_end_shared_denom_approx_fp64(
    q1: np.ndarray,
    q2: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
    v: np.ndarray,
    lam: float,
    lam_init: float = 0.8,
) -> np.ndarray:
    """Dead End D2: Incorrectly shares a single softmax denominator across both streams."""
    d = q1.shape[-1]
    scale = 1.0 / math.sqrt(d)
    s1 = (q1 @ k1.T) * scale
    s2 = (q2 @ k2.T) * scale
    m = np.maximum(np.max(s1, axis=-1, keepdims=True), np.max(s2, axis=-1, keepdims=True))
    e1 = np.exp(s1 - m)
    e2 = np.exp(s2 - m)
    l_shared = 0.5 * (np.sum(e1, axis=-1, keepdims=True) + np.sum(e2, axis=-1, keepdims=True))
    diff = ((e1 - lam * e2) / l_shared) @ v
    return _rmsnorm(diff) * (1.0 - lam_init)


def measure_common_mode_noise_cancellation(seed: int = 42) -> Dict[str, float]:
    """Compare Differential Attention vs Standard Single-Stream Softmax on common-mode distractor noise."""
    rng = np.random.default_rng(seed)
    N, d, dv = 64, 16, 32
    # Needle at index 0 with signal value; distractors at indices 1..N-1 carry identical common-mode score
    v = np.zeros((N, dv), dtype=np.float64)
    v[0] = 1.0  # pure needle signal
    v[1:] = -2.0  # distractor noise value

    # Scores: both streams see identical distractor logits (common-mode noise), while stream 1 also sees the needle
    s_noise = rng.uniform(1.0, 3.0, size=(1, N))
    s1 = s_noise.copy()
    s1[0, 0] += 2.0  # needle boost only on stream 1
    s2 = s_noise.copy()

    p1 = _softmax(s1)
    p2 = _softmax(s2)
    # Standard single-stream attention retains huge distractor weight mass
    std_distractor_mass = float(np.sum(p1[0, 1:]))
    # Differential attention cancels common-mode distractor mass
    diff_weights = p1 - 0.9 * p2
    diff_distractor_mass = float(np.sum(np.abs(diff_weights[0, 1:])))
    return {
        "std_distractor_mass": std_distractor_mass,
        "diff_distractor_mass": diff_distractor_mass,
        "noise_reduction_ratio": std_distractor_mass / max(diff_distractor_mass, 1e-12),
    }


def verify_numerical_parity(seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    M, N, d, dv = 8, 64, 16, 32
    q1 = rng.standard_normal((M, d))
    q2 = rng.standard_normal((M, d)) * 1.4 + 0.5  # distinct logit distribution
    k1 = rng.standard_normal((N, d))
    k2 = rng.standard_normal((N, d)) * 0.7 - 0.3
    v = rng.standard_normal((N, dv))
    lam = 0.75

    ref = reference_twocall_diff_attn_fp64(q1, q2, k1, k2, v, lam)
    out_a1, _ = fused_singlepass_diffflash_fp64(q1, q2, k1, k2, v, lam, tile_n=16)
    out_a2, v_reads = fused_splitk_diffdecode_sharedv_fp64(q1, q2, k1, k2, v, lam, split_k=4)
    out_d2 = dead_end_shared_denom_approx_fp64(q1, q2, k1, k2, v, lam)
    noise = measure_common_mode_noise_cancellation(seed)

    return {
        "a1_max_err": float(np.max(np.abs(out_a1 - ref))),
        "a2_max_err": float(np.max(np.abs(out_a2 - ref))),
        "d2_max_err": float(np.max(np.abs(out_d2 - ref))),
        "v_reads_single_pass": v_reads == N,
        **noise,
    }


def evaluate_config(cfg: DiffAttnConfig) -> Dict[str, DiffAttnMetrics]:
    """Deterministic HBM-roofline latency & traffic model for Differential Attention decode."""
    k_bytes = 2 * cfg.batch_size * cfg.num_heads * cfg.seq_len * cfg.head_dim_qk * cfg.bytes_per_elem
    v_bytes = cfg.batch_size * cfg.num_heads * cfg.seq_len * cfg.head_dim_v * cfg.bytes_per_elem
    o_bytes = cfg.batch_size * cfg.num_heads * cfg.head_dim_v * cfg.bytes_per_elem
    q_bytes = 2 * cfg.batch_size * cfg.num_heads * cfg.head_dim_qk * cfg.bytes_per_elem

    bw_b_per_us = cfg.hbm_bw_tbps * 1e6
    launch_us = 5.0

    # Novel Alg 1: Fused-SinglePass-DiffFlash (1 launch, 1 V read, 0 intermediate O HBM)
    a1_hbm = q_bytes + k_bytes + v_bytes + o_bytes
    # At low batch decode without Split-K, SM occupancy is ~78%
    a1_lat = launch_us + (a1_hbm / (bw_b_per_us * 0.78))

    # Novel Alg 2: Fused-SplitK-DiffDecode-SharedV (1 persistent launch, 1 V read, DSMEM LSE merge, 95% BW util)
    a2_hbm = q_bytes + k_bytes + v_bytes + o_bytes
    a2_lat = launch_us + (a2_hbm / (bw_b_per_us * 0.95))

    # Dead End D1: Naive-TwoCall-FlashAttn (3 launches: FA1 + FA2 + Sub/RMSNorm; 2x V read; 4*o_bytes intermediate)
    d1_inter = 4 * o_bytes
    d1_hbm = q_bytes + k_bytes + 2 * v_bytes + d1_inter + o_bytes
    d1_lat = 3 * launch_us + (d1_hbm / (bw_b_per_us * 0.78))

    return {
        "alg1": DiffAttnMetrics("Fused-SinglePass-DiffFlash", 1, 1, 0, a1_hbm, a1_lat),
        "alg2": DiffAttnMetrics("Fused-SplitK-DiffDecode-SharedV", 1, 1, 0, a2_hbm, a2_lat),
        "d1": DiffAttnMetrics("Naive-TwoCall-FlashAttn", 3, 2, d1_inter, d1_hbm, d1_lat),
    }


def run_all_benchmarks() -> List[Dict[str, object]]:
    configs = [
        DiffAttnConfig("Diff3B-8K-B4", batch_size=4, num_heads=16, seq_len=8192, head_dim_qk=64, head_dim_v=128),
        DiffAttnConfig("Diff13B-16K-B8", batch_size=8, num_heads=20, seq_len=16384, head_dim_qk=64, head_dim_v=128),
        DiffAttnConfig("Diff70B-32K-B8", batch_size=8, num_heads=32, seq_len=32768, head_dim_qk=64, head_dim_v=128),
    ]
    return [{"config": cfg, **evaluate_config(cfg)} for cfg in configs]
