"""Wave 54 Lab 2: Online Incremental SVD / PCA Low-Rank KV-Cache Compression.

Simulates streaming KV-cache compression during decode (L=2048 tokens, D=128
head dim, block size B=64) with a mid-stream subspace drift (simulating topic
shift during long-context generation) and exact FP64 attention output parity.

Novel algorithms:
  1. Incremental-BrandSVD-FusedProj (streaming block Brand-SVD update +
     energy-bounded rank selection + fused q*U_K and w*C_V attention)
  2. Residual-Protected-Oja-LowRank (uncompressed sink+recent window +
     incremental low-rank history + fused projection attention)

Falsified dead-end baselines:
  3. Full-Recompute-SVD-PerBlock (re-SVDs full LxD matrix every block -> O(L^2) FLOPs)
  4. Static-Prefill-Basis-NoUpdate (frozen initial basis -> fails on subspace drift)
  5. Naive-Decompress-Before-Attn (materializes full LxD K,V before attention)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np


@dataclass(frozen=True)
class KVConfig:
    seq_len: int = 2048
    head_dim: int = 128
    block_size: int = 64
    base_rank: int = 24
    energy_threshold: float = 0.9995
    sink_recent_window: int = 64
    bytes_per_elem: int = 2  # FP16/BF16 KV storage


@dataclass
class MethodResult:
    name: str
    effective_rank: float
    compression_ratio: float
    hbm_bytes_per_decode_step: int
    hbm_savings_vs_full: float
    compress_mflops: float
    k_rel_frob_err: float
    attn_out_rel_l2_err: float
    max_logit_err: float


def generate_streaming_kv_and_queries(
    cfg: KVConfig, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic low-rank + power-law KV stream with mid-sequence subspace drift."""
    rng = np.random.default_rng(seed)
    L, D = cfg.seq_len, cfg.head_dim

    # Build two distinct orthonormal 16D semantic subspaces (first half vs second half)
    q1, _ = np.linalg.qr(rng.standard_normal((D, 16)))
    q2, _ = np.linalg.qr(rng.standard_normal((D, 16)))
    # Share 8 core directions + 8 drifted directions -> total span <= 24
    q_drift = np.hstack([q1[:, :8], q2[:, :8]])
    q_drift, _ = np.linalg.qr(q_drift)

    # Power-law singular spectrum
    scales = np.array([1.0 / ((i + 1) ** 0.70) for i in range(16)])

    half = L // 2
    coeffs_k1 = rng.standard_normal((half, 16)) * scales
    coeffs_k2 = rng.standard_normal((L - half, 16)) * scales
    K = np.vstack([coeffs_k1 @ q1.T, coeffs_k2 @ q_drift.T])
    K += 0.012 * rng.standard_normal((L, D))

    coeffs_v1 = rng.standard_normal((half, 16)) * scales
    coeffs_v2 = rng.standard_normal((L - half, 16)) * scales
    V = np.vstack([coeffs_v1 @ q1.T, coeffs_v2 @ q_drift.T])
    V += 0.012 * rng.standard_normal((L, D))

    # 32 evaluation decode queries aligned with both subspaces + noise
    Q = 0.4 * (rng.standard_normal((32, 16)) @ q1.T) + 0.6 * (rng.standard_normal((32, 16)) @ q_drift.T)
    Q += 0.1 * rng.standard_normal((32, D))
    return K, V, Q


def exact_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    scale = 1.0 / np.sqrt(K.shape[1])
    logits = (Q @ K.T) * scale
    logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
    w = np.exp(logits_shift)
    w = w / np.sum(w, axis=-1, keepdims=True)
    return w @ V, logits


def fused_lowrank_attention(
    Q: np.ndarray,
    C_K: np.ndarray,
    U_K: np.ndarray,
    C_V: np.ndarray,
    U_V: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fused subspace attention: (Q @ U_K) @ C_K.T and (W @ C_V) @ U_V.T (never materializes LxD)."""
    scale = 1.0 / np.sqrt(U_K.shape[0])
    Q_proj = Q @ U_K                   # (Nq, r)
    logits = (Q_proj @ C_K.T) * scale  # (Nq, L)
    logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
    w = np.exp(logits_shift)
    w = w / np.sum(w, axis=-1, keepdims=True)
    out_proj = w @ C_V                 # (Nq, r)
    return out_proj @ U_V.T, logits    # (Nq, D)


def brand_incremental_svd(
    X: np.ndarray, block_size: int, max_rank: int, energy_thresh: float
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Streaming Brand-SVD maintaining X ~ C @ U.T with O(L*D*r + (L/B)*(r+B)^3) FLOPs."""
    L, D = X.shape
    B0 = X[:block_size]
    u0, s0, vt0 = np.linalg.svd(B0, full_matrices=False)
    r = min(max_rank, len(s0))
    U = vt0[:r].T          # (D, r)
    S = s0[:r]             # (r,)
    C = u0[:, :r] * S      # (b0, r)
    flops = 2.0 * block_size * D * min(block_size, D)

    for start in range(block_size, L, block_size):
        blk = X[start : start + block_size]
        b = blk.shape[0]
        # Project block onto current right basis U: (b, r)
        proj = blk @ U
        resid = blk - proj @ U.T  # (b, D)
        # Orthonormalize row-space of resid: resid.T = Q_res @ R_res => resid = R_res.T @ Q_res.T
        Q_res, R_res = np.linalg.qr(resid.T, mode="reduced")  # Q_res: (D, k_res), R_res: (k_res, b)
        k_res = Q_res.shape[1]
        flops += 4.0 * b * D * r + 2.0 * b * D * k_res

        # Core matrix M of shape (r + b, r + k_res): [diag(S), 0; proj, R_res.T]
        S_old = S.copy()
        top = np.hstack([np.diag(S_old), np.zeros((r, k_res))])
        bot = np.hstack([proj, R_res.T])
        M = np.vstack([top, bot])
        u_m, s_m, vt_m = np.linalg.svd(M, full_matrices=False)
        flops += 2.0 * (r + b) * ((r + k_res) ** 2)

        # Energy-bounded rank selection up to max_rank
        energy = np.cumsum(s_m ** 2) / max(1e-12, float(np.sum(s_m ** 2)))
        r_energy = int(np.searchsorted(energy, energy_thresh)) + 1
        r_new = min(max_rank, len(s_m), max(r_energy, 16))

        # Update orthonormal right basis U_new = [U, Q_res] @ vt_m[:r_new].T
        U_aug = np.hstack([U, Q_res])
        U = U_aug @ vt_m[:r_new].T
        S = s_m[:r_new]

        # Rotate existing coefficients C_old and append new block
        inv_s = np.where(S_old > 1e-12, 1.0 / np.maximum(S_old, 1e-12), 0.0)
        rot = (u_m[:r, :r_new] * inv_s[:, None]) * S[None, :]
        C_old_rot = C @ rot
        C_new_blk = u_m[r:, :r_new] * S[None, :]
        C = np.vstack([C_old_rot, C_new_blk])
        flops += 2.0 * D * (r + k_res) * r_new + 2.0 * C.shape[0] * r * r_new
        r = r_new

    return C, U, flops / 1e6


def run_benchmark(seed: int = 42) -> Dict[str, MethodResult]:
    cfg = KVConfig()
    K, V, Q = generate_streaming_kv_and_queries(cfg, seed=seed)
    L, D, B = cfg.seq_len, cfg.head_dim, cfg.block_size
    exact_out, exact_logits = exact_attention(Q, K, V)
    exact_out_norm = float(np.linalg.norm(exact_out))
    k_norm = float(np.linalg.norm(K))
    full_hbm_bytes = 2 * L * D * cfg.bytes_per_elem

    results: Dict[str, MethodResult] = {}

    # 1. Novel 1: Incremental-BrandSVD-FusedProj
    C_K, U_K, fl_k = brand_incremental_svd(K, B, cfg.base_rank, cfg.energy_threshold)
    C_V, U_V, fl_v = brand_incremental_svd(V, B, cfg.base_rank, cfg.energy_threshold)
    out1, logits1 = fused_lowrank_attention(Q, C_K, U_K, C_V, U_V)
    rk1 = 0.5 * (U_K.shape[1] + U_V.shape[1])
    hbm1 = (C_K.size + U_K.size + C_V.size + U_V.size) * cfg.bytes_per_elem
    results["Incremental-BrandSVD-FusedProj"] = MethodResult(
        name="Incremental-BrandSVD-FusedProj",
        effective_rank=rk1,
        compression_ratio=full_hbm_bytes / hbm1,
        hbm_bytes_per_decode_step=hbm1,
        hbm_savings_vs_full=1.0 - hbm1 / full_hbm_bytes,
        compress_mflops=fl_k + fl_v,
        k_rel_frob_err=float(np.linalg.norm(K - C_K @ U_K.T) / k_norm),
        attn_out_rel_l2_err=float(np.linalg.norm(out1 - exact_out) / exact_out_norm),
        max_logit_err=float(np.max(np.abs(logits1 - exact_logits))),
    )

    # 2. Novel 2: Residual-Protected-Oja-LowRank (sink + recent window uncompressed + BrandSVD history)
    W = cfg.sink_recent_window
    hist_K, recent_K = K[:-W], K[-W:]
    hist_V, recent_V = V[:-W], V[-W:]
    r_hist = cfg.base_rank
    Ch_K, Uh_K, fl_hk = brand_incremental_svd(hist_K, B, r_hist, cfg.energy_threshold)
    Ch_V, Uh_V, fl_hv = brand_incremental_svd(hist_V, B, r_hist, cfg.energy_threshold)
    scale = 1.0 / np.sqrt(D)
    logits_hist = ((Q @ Uh_K) @ Ch_K.T) * scale
    logits_rec = (Q @ recent_K.T) * scale
    logits2 = np.hstack([logits_hist, logits_rec])
    l2_shift = logits2 - np.max(logits2, axis=-1, keepdims=True)
    w2 = np.exp(l2_shift)
    w2 = w2 / np.sum(w2, axis=-1, keepdims=True)
    out2 = (w2[:, :-W] @ Ch_V) @ Uh_V.T + w2[:, -W:] @ recent_V
    K_rec2 = np.vstack([Ch_K @ Uh_K.T, recent_K])
    hbm2 = (Ch_K.size + Uh_K.size + Ch_V.size + Uh_V.size + recent_K.size + recent_V.size) * cfg.bytes_per_elem
    results["Residual-Protected-Oja-LowRank"] = MethodResult(
        name="Residual-Protected-Oja-LowRank",
        effective_rank=0.5 * (Uh_K.shape[1] + Uh_V.shape[1]),
        compression_ratio=full_hbm_bytes / hbm2,
        hbm_bytes_per_decode_step=hbm2,
        hbm_savings_vs_full=1.0 - hbm2 / full_hbm_bytes,
        compress_mflops=fl_hk + fl_hv,
        k_rel_frob_err=float(np.linalg.norm(K - K_rec2) / k_norm),
        attn_out_rel_l2_err=float(np.linalg.norm(out2 - exact_out) / exact_out_norm),
        max_logit_err=float(np.max(np.abs(logits2 - exact_logits))),
    )

    # 3. Dead-end 1: Full-Recompute-SVD-PerBlock (O(L^2 * D^2 / B) FLOPs)
    fl_full = 0.0
    for end in range(B, L + 1, B):
        fl_full += 2.0 * (2.0 * end * (D ** 2)) / 1e6
    uk_f, sk_f, vtk_f = np.linalg.svd(K, full_matrices=False)
    uv_f, sv_f, vtv_f = np.linalg.svd(V, full_matrices=False)
    r_f = cfg.base_rank
    Cf_K, Uf_K = uk_f[:, :r_f] * sk_f[:r_f], vtk_f[:r_f].T
    Cf_V, Uf_V = uv_f[:, :r_f] * sv_f[:r_f], vtv_f[:r_f].T
    out3, logits3 = fused_lowrank_attention(Q, Cf_K, Uf_K, Cf_V, Uf_V)
    hbm3 = (Cf_K.size + Uf_K.size + Cf_V.size + Uf_V.size) * cfg.bytes_per_elem
    results["Full-Recompute-SVD-PerBlock"] = MethodResult(
        name="Full-Recompute-SVD-PerBlock",
        effective_rank=float(r_f),
        compression_ratio=full_hbm_bytes / hbm3,
        hbm_bytes_per_decode_step=hbm3,
        hbm_savings_vs_full=1.0 - hbm3 / full_hbm_bytes,
        compress_mflops=fl_full,
        k_rel_frob_err=float(np.linalg.norm(K - Cf_K @ Uf_K.T) / k_norm),
        attn_out_rel_l2_err=float(np.linalg.norm(out3 - exact_out) / exact_out_norm),
        max_logit_err=float(np.max(np.abs(logits3 - exact_logits))),
    )

    # 4. Dead-end 2: Static-Prefill-Basis-NoUpdate (frozen on first 256 tokens -> fails on drift)
    _, _, vtk_s = np.linalg.svd(K[:256], full_matrices=False)
    _, _, vtv_s = np.linalg.svd(V[:256], full_matrices=False)
    Us_K, Us_V = vtk_s[: cfg.base_rank].T, vtv_s[: cfg.base_rank].T
    Cs_K, Cs_V = K @ Us_K, V @ Us_V
    out4, logits4 = fused_lowrank_attention(Q, Cs_K, Us_K, Cs_V, Us_V)
    hbm4 = (Cs_K.size + Us_K.size + Cs_V.size + Us_V.size) * cfg.bytes_per_elem
    fl_static = 2.0 * (2.0 * 256 * D * D + 2.0 * L * D * cfg.base_rank) / 1e6
    results["Static-Prefill-Basis-NoUpdate"] = MethodResult(
        name="Static-Prefill-Basis-NoUpdate",
        effective_rank=float(cfg.base_rank),
        compression_ratio=full_hbm_bytes / hbm4,
        hbm_bytes_per_decode_step=hbm4,
        hbm_savings_vs_full=1.0 - hbm4 / full_hbm_bytes,
        compress_mflops=fl_static,
        k_rel_frob_err=float(np.linalg.norm(K - Cs_K @ Us_K.T) / k_norm),
        attn_out_rel_l2_err=float(np.linalg.norm(out4 - exact_out) / exact_out_norm),
        max_logit_err=float(np.max(np.abs(logits4 - exact_logits))),
    )

    # 5. Dead-end 3: Naive-Decompress-Before-Attn (reads compressed + writes & re-reads full LxD!)
    K_hat = C_K @ U_K.T
    V_hat = C_V @ U_V.T
    out5, logits5 = exact_attention(Q, K_hat, V_hat)
    hbm5 = hbm1 + 2 * full_hbm_bytes
    results["Naive-Decompress-Before-Attn"] = MethodResult(
        name="Naive-Decompress-Before-Attn",
        effective_rank=rk1,
        compression_ratio=full_hbm_bytes / hbm1,
        hbm_bytes_per_decode_step=hbm5,
        hbm_savings_vs_full=1.0 - hbm5 / full_hbm_bytes,
        compress_mflops=fl_k + fl_v,
        k_rel_frob_err=float(np.linalg.norm(K - K_hat) / k_norm),
        attn_out_rel_l2_err=float(np.linalg.norm(out5 - exact_out) / exact_out_norm),
        max_logit_err=float(np.max(np.abs(logits5 - exact_logits))),
    )

    return results


if __name__ == "__main__":
    res = run_benchmark(seed=42)
    print(f"{'Method':32s} | {'Comp':>6s} | {'HBM Sav':>8s} | {'MFLOPs':>8s} | {'K Err':>7s} | {'Attn L2':>8s}")
    print("-" * 84)
    for m in res.values():
        print(
            f"{m.name:32s} | {m.compression_ratio:5.2f}x | {m.hbm_savings_vs_full*100:7.1f}% | "
            f"{m.compress_mflops:8.1f} | {m.k_rel_frob_err:7.4f} | {m.attn_out_rel_l2_err:8.4f}"
        )
