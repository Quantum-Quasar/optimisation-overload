"""Exact FP64 NumPy implementation & analytical roofline simulator for
Multi-Head Latent Attention (MLA) Matrix Absorption (`deepseek-ai/FlashMLA`).

Implements and compares:
1. Standard Decompressed MLA (on-the-fly K/V decompression from compressed c_KV)
2. Absorbed MLA (FlashMLA matrix absorption: Q' = Q W_UK, O = (A c_KV) (W_UV^T W_O))
3. Uncompressed Full-KV MHA baseline (caching full K, V per head in HBM)

Verifies:
- Exact numerical output parity (<1e-12 max abs error in FP64) for both standard and
  decoupled-RoPE MLA.
- Exact FLOP crossover vs sequence length S (decode S_q=1 vs prefill S_q=S).
- KV cache HBM compression ratio (>93% reduction; 98.24%-98.44% at DeepSeek-V3 H=128).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import math
import numpy as np


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


@dataclass
class ParityResult:
    """Exact FP64 numerical parity check between Decompressed and Absorbed MLA."""

    num_heads: int
    seq_len_q: int
    seq_len_kv: int
    d_h: int
    d_c: int
    d_r: int
    d_out: int
    max_abs_err_nope: float
    max_abs_err_with_rope: float
    max_attn_score_err: float


def verify_exact_mla_absorption_parity(
    num_heads: int = 8,
    seq_len_q: int = 4,
    seq_len_kv: int = 64,
    d_h: int = 32,
    d_c: int = 64,
    d_r: int = 16,
    d_out: int = 64,
    seed: int = 42,
) -> ParityResult:
    """Run exact FP64 Decompressed MLA vs Absorbed MLA and verify <1e-12 parity.

    Shapes:
      Q_nope: [H, S_q, d_h]
      c_KV:   [S_kv, d_c]            (shared across all H heads!)
      W_UK:   [H, d_h, d_c]          (K_h = c_KV @ W_UK_h^T -> [S_kv, d_h])
      W_UV:   [H, d_h, d_c]          (V_h = c_KV @ W_UV_h^T -> [S_kv, d_h])
      W_O:    [H, d_h, d_out]        (per-head slice of output projection)
      Q_rope: [H, S_q, d_r], K_rope: [S_kv, d_r] (shared decoupled RoPE key)
    """
    rng = np.random.default_rng(seed)
    scale_nope = 1.0 / math.sqrt(float(d_h))
    scale_full = 1.0 / math.sqrt(float(d_h + d_r))

    Q_nope = rng.standard_normal((num_heads, seq_len_q, d_h)).astype(np.float64)
    c_KV = rng.standard_normal((seq_len_kv, d_c)).astype(np.float64)
    W_UK = rng.standard_normal((num_heads, d_h, d_c)).astype(np.float64) * 0.25
    W_UV = rng.standard_normal((num_heads, d_h, d_c)).astype(np.float64) * 0.25
    W_O = rng.standard_normal((num_heads, d_h, d_out)).astype(np.float64) * 0.25
    Q_rope = rng.standard_normal((num_heads, seq_len_q, d_r)).astype(np.float64)
    K_rope = rng.standard_normal((seq_len_kv, d_r)).astype(np.float64)

    # --- 1. Pure NoPE MLA: Standard Decompressed vs Absorbed ---
    # Standard: K = c_KV @ W_UK^T, V = c_KV @ W_UV^T, O = sum_h (softmax(Q K^T) V) W_O
    K_decomp = np.einsum("sc,hdc->hsd", c_KV, W_UK)         # [H, S_kv, d_h]
    V_decomp = np.einsum("sc,hdc->hsd", c_KV, W_UV)         # [H, S_kv, d_h]
    scores_decomp = np.einsum("hqd,hsd->hqs", Q_nope, K_decomp) * scale_nope
    attn_decomp = _softmax(scores_decomp, axis=-1)
    ctx_decomp = np.einsum("hqs,hsd->hqd", attn_decomp, V_decomp)
    out_decomp = np.einsum("hqd,hdo->qo", ctx_decomp, W_O)  # [S_q, d_out]

    # Absorbed: Q' = Q @ W_UK, A = softmax(Q' @ c_KV^T), O = sum_h (A @ c_KV) @ (W_UV^T @ W_O)
    Q_absorbed = np.einsum("hqd,hdc->hqc", Q_nope, W_UK)    # [H, S_q, d_c]
    scores_absorb = np.einsum("hqc,sc->hqs", Q_absorbed, c_KV) * scale_nope
    attn_absorb = _softmax(scores_absorb, axis=-1)
    latent_ctx = np.einsum("hqs,sc->hqc", attn_absorb, c_KV)  # [H, S_q, d_c]
    # Pre-folded W_UV_O = W_UV^T @ W_O: [H, d_c, d_out]
    W_UV_O = np.einsum("hdc,hdo->hco", W_UV, W_O)
    out_absorb = np.einsum("hqc,hco->qo", latent_ctx, W_UV_O)

    max_score_err = float(np.max(np.abs(scores_decomp - scores_absorb)))
    max_err_nope = float(np.max(np.abs(out_decomp - out_absorb)))

    # --- 2. Full DeepSeek-V3/FlashMLA with Decoupled RoPE (d_c + d_r = 576 layout) ---
    scores_rope_decomp = (
        np.einsum("hqd,hsd->hqs", Q_nope, K_decomp) +
        np.einsum("hqr,sr->hqs", Q_rope, K_rope)
    ) * scale_full
    attn_rope_decomp = _softmax(scores_rope_decomp, axis=-1)
    out_rope_decomp = np.einsum("hqs,hsd,hdo->qo", attn_rope_decomp, V_decomp, W_O)

    # Concatenated absorbed query [Q', Q_rope] against single latent cache [c_KV, K_rope]
    Q_cat = np.concatenate([Q_absorbed, Q_rope], axis=-1)   # [H, S_q, d_c + d_r]
    KV_cat = np.concatenate([c_KV, K_rope], axis=-1)        # [S_kv, d_c + d_r]
    scores_rope_absorb = np.einsum("hqc,sc->hqs", Q_cat, KV_cat) * scale_full
    attn_rope_absorb = _softmax(scores_rope_absorb, axis=-1)
    latent_ctx_rope = np.einsum("hqs,sc->hqc", attn_rope_absorb, c_KV)
    out_rope_absorb = np.einsum("hqc,hco->qo", latent_ctx_rope, W_UV_O)

    max_err_rope = float(np.max(np.abs(out_rope_decomp - out_rope_absorb)))

    return ParityResult(
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        d_h=d_h,
        d_c=d_c,
        d_r=d_r,
        d_out=d_out,
        max_abs_err_nope=max_err_nope,
        max_abs_err_with_rope=max_err_rope,
        max_attn_score_err=max_score_err,
    )


@dataclass
class MLAConfig:
    """DeepSeek-V3 / FlashMLA architectural dimensions."""

    name: str = "DeepSeek-V3/FlashMLA (H=128)"
    num_heads: int = 128        # h_q = 128
    d_h: int = 128              # per-head nope / v dim
    d_c: int = 512              # compressed KV latent rank
    d_r: int = 64               # decoupled RoPE dim (total cached = 576)
    bytes_per_elem: int = 2     # BF16 = 2 bytes (FP8 = 1 byte)
    gpu_bw_tbs: float = 3.35    # H800 SXM5 HBM3 bandwidth (TB/s)
    gpu_tflops: float = 865.0   # H800 SXM5 practical throttled peak (TFLOPS)


@dataclass
class DecodePerfResult:
    """Analytical FLOP, KV HBM traffic, arithmetic intensity, and latency comparison."""

    seq_len: int
    s_q: int
    kv_mha_mb: float
    kv_mla_mb: float
    kv_compression_ratio: float
    kv_hbm_reduction_pct: float
    decomp_gflops: float
    absorb_gflops: float
    mha_cached_gflops: float
    flop_speedup_vs_decomp: float
    ai_mha_flops_per_byte: float
    ai_absorb_flops_per_byte: float
    mha_latency_us: float
    decomp_latency_us: float
    absorb_latency_us: float
    wall_speedup_vs_mha: float
    wall_speedup_vs_decomp: float


def evaluate_mla_performance(
    cfg: MLAConfig,
    seq_len: int,
    s_q: int = 1,
) -> DecodePerfResult:
    """Compute exact FLOPs, KV HBM bytes, arithmetic intensity, and H800 roofline latency."""
    H, d_h, d_c, d_r = cfg.num_heads, cfg.d_h, cfg.d_c, cfg.d_r
    bpe = cfg.bytes_per_elem

    # 1. KV cache HBM footprint per layer (1 request, seq_len tokens)
    # Standard MHA caches K_nope + V (2 * H * d_h) + K_rope (H * d_r) or 2 * H * d_h baseline
    mha_kv_bytes = seq_len * (2 * H * d_h) * bpe
    mla_kv_bytes = seq_len * (d_c + d_r) * bpe
    kv_comp = mha_kv_bytes / float(mla_kv_bytes)
    kv_red_pct = 100.0 * (1.0 - mla_kv_bytes / float(mha_kv_bytes))

    # 2. Exact FLOPs (NoPE + RoPE)
    # Standard cached MHA: 2 * H * s_q * seq_len * ((d_h + d_r) + d_h)
    mha_flops = 2.0 * H * s_q * seq_len * (2 * d_h + d_r)

    # On-the-fly Decompressed MLA: decompress K & V (4 * H * seq_len * d_c * d_h) + MHA core
    decomp_flops = 4.0 * H * seq_len * d_c * d_h + mha_flops

    # Absorbed MLA (FlashMLA):
    # - Q absorption (2 * H * s_q * d_h * d_c) + O absorption (2 * H * s_q * d_c * d_h)
    # - Core attention in latent space: 2 * H * s_q * seq_len * ((d_c + d_r) + d_c)
    absorb_proj_flops = 4.0 * H * s_q * d_c * d_h
    absorb_attn_flops = 2.0 * H * s_q * seq_len * (2 * d_c + d_r)
    absorb_flops = absorb_proj_flops + absorb_attn_flops

    # 3. Arithmetic intensity (FLOPs / KV HBM byte)
    ai_mha = mha_flops / float(mha_kv_bytes)
    ai_absorb = absorb_flops / float(mla_kv_bytes)

    # 4. H800 SXM5 Roofline Latency (microseconds)
    # HBM read bytes + projection weight bytes (W_UK, W_UV for decomp; W_UK, W_UV_O for absorb)
    proj_weight_bytes = 2 * H * d_h * d_c * bpe
    bw_bps = cfg.gpu_bw_tbs * 1e12
    peak_fps = cfg.gpu_tflops * 1e12

    mha_lat_s = max(mha_kv_bytes / bw_bps, mha_flops / peak_fps)
    decomp_lat_s = max((mla_kv_bytes + proj_weight_bytes) / bw_bps, decomp_flops / peak_fps)
    absorb_lat_s = max((mla_kv_bytes + proj_weight_bytes) / bw_bps, absorb_flops / peak_fps)

    return DecodePerfResult(
        seq_len=seq_len,
        s_q=s_q,
        kv_mha_mb=mha_kv_bytes / (1024.0 ** 2),
        kv_mla_mb=mla_kv_bytes / (1024.0 ** 2),
        kv_compression_ratio=kv_comp,
        kv_hbm_reduction_pct=kv_red_pct,
        decomp_gflops=decomp_flops / 1e9,
        absorb_gflops=absorb_flops / 1e9,
        mha_cached_gflops=mha_flops / 1e9,
        flop_speedup_vs_decomp=decomp_flops / absorb_flops,
        ai_mha_flops_per_byte=ai_mha,
        ai_absorb_flops_per_byte=ai_absorb,
        mha_latency_us=mha_lat_s * 1e6,
        decomp_latency_us=decomp_lat_s * 1e6,
        absorb_latency_us=absorb_lat_s * 1e6,
        wall_speedup_vs_mha=mha_lat_s / absorb_lat_s,
        wall_speedup_vs_decomp=decomp_lat_s / absorb_lat_s,
    )


def compute_exact_flop_crossover_seq_len(cfg: MLAConfig, s_q: int = 1) -> float:
    """Solve absorb_flops(S) == decomp_flops(S) for sequence length S* (decode regime).

    absorb_flops = 4 H s_q d_c d_h + 2 H s_q S (2 d_c + d_r)
    decomp_flops = 4 H S d_c d_h + 2 H s_q S (2 d_h + d_r)
    """
    H, d_h, d_c = cfg.num_heads, cfg.d_h, cfg.d_c
    lhs_const = 4.0 * H * s_q * d_c * d_h
    denom = 4.0 * H * d_c * d_h - 4.0 * H * s_q * (d_c - d_h)
    if denom <= 0.0:
        return float("inf")
    return lhs_const / denom


def run_benchmark_suite() -> Tuple[ParityResult, List[DecodePerfResult], DecodePerfResult]:
    cfg = MLAConfig()
    parity = verify_exact_mla_absorption_parity()
    decode_sweep = [
        evaluate_mla_performance(cfg, seq_len=S, s_q=1)
        for S in (64, 512, 4096, 16384, 65536, 131072)
    ]
    prefill_check = evaluate_mla_performance(cfg, seq_len=4096, s_q=4096)
    return parity, decode_sweep, prefill_check


if __name__ == "__main__":
    cfg = MLAConfig()
    parity, decode_sweep, prefill_check = run_benchmark_suite()
    s_star_decode = compute_exact_flop_crossover_seq_len(cfg, s_q=1)
    s_star_mtp4 = compute_exact_flop_crossover_seq_len(cfg, s_q=4)

    print("=== Exact FP64 Numerical Parity Check ===")
    print(f"  Max Attention Score Error : {parity.max_attn_score_err:.3e}")
    print(f"  Max Output Error (NoPE)   : {parity.max_abs_err_nope:.3e}")
    print(f"  Max Output Error (+RoPE)  : {parity.max_abs_err_with_rope:.3e}")

    print(f"\n=== DeepSeek-V3/FlashMLA Decode Sweep (H={cfg.num_heads}, d_h={cfg.d_h}, d_c={cfg.d_c}, d_r={cfg.d_r}) ===")
    print(f"  FLOP Crossover S* (s_q=1): {s_star_decode:.2f} tokens | S* (MTP s_q=4): {s_star_mtp4:.2f} tokens")
    for r in decode_sweep:
        print(
            f"  S={r.seq_len:6d} | KV: {r.kv_mha_mb:7.1f}MB -> {r.kv_mla_mb:5.2f}MB "
            f"({r.kv_compression_ratio:4.1f}x, -{r.kv_hbm_reduction_pct:5.2f}%) "
            f"| FLOPs: Decomp={r.decomp_gflops:8.1f}G vs Absorb={r.absorb_gflops:6.2f}G ({r.flop_speedup_vs_decomp:5.1f}x) "
            f"| AI: {r.ai_mha_flops_per_byte:4.1f} -> {r.ai_absorb_flops_per_byte:5.1f} F/B "
            f"| Lat: {r.absorb_latency_us:6.1f}us ({r.wall_speedup_vs_mha:4.2f}x vs MHA, {r.wall_speedup_vs_decomp:5.1f}x vs Decomp)"
        )

    print(
        f"\n=== Prefill Graveyard Check (S=4096, S_q=4096) ===\n"
        f"  Decompressed MLA: {prefill_check.decomp_gflops/1e3:.2f} TFLOPs | "
        f"Absorbed MLA: {prefill_check.absorb_gflops/1e3:.2f} TFLOPs "
        f"(Absorbed is {prefill_check.absorb_gflops/prefill_check.decomp_gflops:.2f}x MORE expensive!)"
    )
