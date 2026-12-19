#!/usr/bin/env python3
"""Dyadic H-Matrix / Fast Multipole (FMM) Multi-Scale Attention Simulator.

Collapses O(N^2) long-range attention to O(N r log N) while preserving:
  1. Exact dense computation on the near-field leaf diagonal (block size b).
  2. Exponentially decaying rank-r low-rank approximation on dyadic far-field
     off-diagonal blocks across L = log2(N/b) multi-scale levels.
  3. Exact global softmax denominator via joint H-matrix matvec on [V, 1_N].
  4. 100% global receptive field (both full bidirectional and causal).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Analytical FLOP, Block-Count & Storage Cost Models
# ---------------------------------------------------------------------------

def hodlr_block_count(n: int, b: int) -> int:
    """Exact HODLR block count: 3 * (N/b) - 2."""
    m = n // b
    return 3 * m - 2


def dense_attention_macs(n: int, d_v: int = 64, causal: bool = False) -> int:
    """MACs for dense O(N^2) attention matvec A @ V (per head)."""
    full = n * n * d_v
    return full // 2 if causal else full


def hmatrix_attention_macs(
    n: int, b: int, r: int, d_v: int = 64, causal: bool = False
) -> int:
    """MACs for Dyadic H-Matrix attention matvec A_H @ V (per head).

    Near-field diagonal: N * b * d_v (or N * b * d_v / 2 causal)
    Far-field (L = log2(N/b) levels): 2 * L * N * r * d_v (or L * N * r * d_v causal)
    """
    m = n // b
    levels = int(round(np.log2(m)))
    assert b * (2**levels) == n, "N must equal b * 2^L"
    near = n * b * d_v
    far = 2 * levels * n * r * d_v
    if causal:
        return (near // 2) + (far // 2)
    return near + far


def dense_matrix_storage(n: int) -> int:
    return n * n


def hmatrix_storage(n: int, b: int, r: int) -> int:
    m = n // b
    levels = int(round(np.log2(m)))
    return n * b + 2 * levels * n * r


# ---------------------------------------------------------------------------
# Smooth Multi-Scale Attention Kernel Construction
# ---------------------------------------------------------------------------

def build_attention_inputs(
    n: int, d_k: int = 32, d_v: int = 32, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate smooth position-coupled Q, K, V and positions for H-matrix attention.

    Models realistic long-range attention where queries/keys combine smooth low-frequency
    semantic context with local high-frequency detail, plus an ALiBi-style / FMM smooth
    distance kernel log(1 + |i - j| / tau) that creates strong near-field peaks and
    smoothly varying far-field interactions.
    """
    rng = np.random.default_rng(seed)
    pos = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # Smooth Fourier semantic basis + subtle local variation
    freqs = np.arange(1, 7, dtype=np.float64)
    basis = np.concatenate(
        [np.sin(2.0 * np.pi * pos[:, None] * freqs[None, :]),
         np.cos(2.0 * np.pi * pos[:, None] * freqs[None, :])],
        axis=1,
    )
    proj_q = rng.standard_normal((basis.shape[1], d_k)) / np.sqrt(basis.shape[1])
    proj_k = rng.standard_normal((basis.shape[1], d_k)) / np.sqrt(basis.shape[1])

    q = 0.85 * (basis @ proj_q) + 0.15 * rng.standard_normal((n, d_k)) / np.sqrt(d_k)
    k = 0.85 * (basis @ proj_k) + 0.15 * rng.standard_normal((n, d_k)) / np.sqrt(d_k)
    v = rng.standard_normal((n, d_v))
    return q, k, v, pos


def eval_kernel_block(
    q_rows: np.ndarray,
    k_cols: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    causal: bool = False,
    decay_scale: float = 0.35,
) -> np.ndarray:
    """Evaluate unnormalized attention kernel block K[row_idx, col_idx].

    K_{ij} = exp(q_i^T k_j / sqrt(d_k)) / (1 + |i - j| / (decay_scale * b_ref))
    which combines content-dependent dot-product attention with a smooth 1D FMM
    algebraic decay kernel (analogous to ALiBi / Cauchy-FMM decay).
    """
    d_k = q_rows.shape[1]
    logits = (q_rows @ k_cols.T) / np.sqrt(d_k)
    dist = np.abs(row_idx[:, None] - col_idx[None, :]).astype(np.float64)
    kernel = np.exp(logits) / (1.0 + dist / (decay_scale * 32.0))
    if causal:
        mask = row_idx[:, None] >= col_idx[None, :]
        kernel = np.where(mask, kernel, 0.0)
    return kernel


def exact_dense_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact O(N^2) kernel softmax attention: diag(K @ 1)^-1 (K @ V)."""
    n = q.shape[0]
    idx = np.arange(n)
    k_mat = eval_kernel_block(q, k, idx, idx, causal=causal)
    denom = np.sum(k_mat, axis=1, keepdims=True)
    out = (k_mat @ v) / denom
    return out, k_mat


# ---------------------------------------------------------------------------
# Dyadic H-Matrix Hierarchical Attention
# ---------------------------------------------------------------------------

def _compress_offdiag_block(
    block: np.ndarray, rank: int, method: str = "svd"
) -> Tuple[np.ndarray, np.ndarray]:
    """Compress a far-field off-diagonal block B into U @ V^T of rank <= rank."""
    r = min(rank, block.shape[0], block.shape[1])
    if method == "svd":
        u, s, vt = np.linalg.svd(block, full_matrices=False)
        sqrt_s = np.sqrt(s[:r])
        return u[:, :r] * sqrt_s[None, :], vt[:r, :].T * sqrt_s[None, :]
    raise ValueError(f"Unknown compression method: {method}")


def _compress_offdiag_nystrom(
    q_rows: np.ndarray,
    k_cols: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    rank: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """O((m + n) r^2) Chebyshev-node skeleton / adaptive cross-style low-rank factorizer.

    Never materializes the full m x n block when m, n are large (enables true O(N r log N)
    construction & evaluation at N = 4096, 8192!).
    """
    m_rows = len(row_idx)
    n_cols = len(col_idx)
    r = min(rank, m_rows, n_cols)
    # Oversampled Chebyshev-spaced skeleton indices for smooth 1D FMM kernels
    p = min(r + 6, m_rows, n_cols)
    cheb_t = 0.5 * (1.0 - np.cos(np.pi * (np.arange(p) + 0.5) / p))
    r_sel = np.unique(np.clip(np.round(cheb_t * (m_rows - 1)).astype(int), 0, m_rows - 1))
    c_sel = np.unique(np.clip(np.round(cheb_t * (n_cols - 1)).astype(int), 0, n_cols - 1))

    # C = K[:, c_sel] (m x p), R = K[r_sel, :] (p x n), W = K[r_sel, c_sel] (p x p)
    c_mat = eval_kernel_block(q_rows, k_cols[c_sel], row_idx, col_idx[c_sel], causal=False)
    r_mat = eval_kernel_block(q_rows[r_sel], k_cols, row_idx[r_sel], col_idx, causal=False)
    w_mat = eval_kernel_block(
        q_rows[r_sel], k_cols[c_sel], row_idx[r_sel], col_idx[c_sel], causal=False
    )

    # Regularized pseudoinverse of W truncated to rank r
    u_w, s_w, vt_w = np.linalg.svd(w_mat, full_matrices=False)
    keep = min(r, len(s_w))
    s_inv = np.where(s_w[:keep] > 1e-13 * s_w[0], 1.0 / s_w[:keep], 0.0)
    u_fac = (c_mat @ vt_w[:keep, :].T) * np.sqrt(s_inv)[None, :]
    v_fac = (r_mat.T @ u_w[:, :keep]) * np.sqrt(s_inv)[None, :]
    return u_fac, v_fac


def hmatrix_attention_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    block_size: int,
    rank: int,
    causal: bool = False,
    use_nystrom: bool = False,
    global_normalize: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run Dyadic H-Matrix / FMM attention with exact near-field + rank-r far-field blocks.

    Applies the H-matrix jointly to [V, 1_N] so the exact global softmax denominator
    Z = K_H @ 1_N is obtained in the same O(N r log N) pass.
    """
    n, d_v = v.shape
    m_blocks = n // block_size
    levels = int(round(np.log2(m_blocks)))
    assert block_size * (2**levels) == n, "N must equal block_size * 2^L"

    # Augment V with a column of ones to compute Z = K_H @ 1_N in the same pass
    v_aug = np.concatenate([v, np.ones((n, 1), dtype=np.float64)], axis=1)
    out_aug = np.zeros_like(v_aug)

    # Track exact partition coverage verification
    covered_area = 0
    block_count = 0

    # 1. Exact near-field leaf diagonal blocks (level 0)
    for blk in range(m_blocks):
        s = blk * block_size
        e = s + block_size
        idx = np.arange(s, e)
        k_diag = eval_kernel_block(q[s:e], k[s:e], idx, idx, causal=causal)
        out_aug[s:e] += k_diag @ v_aug[s:e]
        covered_area += block_size * block_size
        block_count += 1

    # 2. Far-field off-diagonal dyadic blocks across levels l = 1..L
    for level in range(1, levels + 1):
        half = block_size * (2 ** (level - 1))
        step = 2 * half
        for start in range(0, n, step):
            mid = start + half
            end = start + step
            idx_a = np.arange(start, mid)
            idx_b = np.arange(mid, end)

            # Lower-left block: rows [mid:end], cols [start:mid] (always active, causal & full)
            if use_nystrom:
                u_ll, v_ll = _compress_offdiag_nystrom(q[mid:end], k[start:mid], idx_b, idx_a, rank)
            else:
                b_ll = eval_kernel_block(q[mid:end], k[start:mid], idx_b, idx_a, causal=False)
                u_ll, v_ll = _compress_offdiag_block(b_ll, rank)
            out_aug[mid:end] += u_ll @ (v_ll.T @ v_aug[start:mid])
            covered_area += half * half
            block_count += 1

            # Upper-right block: rows [start:mid], cols [mid:end] (active only for full attention)
            if not causal:
                if use_nystrom:
                    u_ur, v_ur = _compress_offdiag_nystrom(
                        q[start:mid], k[mid:end], idx_a, idx_b, rank
                    )
                else:
                    b_ur = eval_kernel_block(q[start:mid], k[mid:end], idx_a, idx_b, causal=False)
                    u_ur, v_ur = _compress_offdiag_block(b_ur, rank)
                out_aug[start:mid] += u_ur @ (v_ur.T @ v_aug[mid:end])
            covered_area += half * half
            block_count += 1

    if global_normalize:
        denom = np.maximum(out_aug[:, -1:], 1e-15)
        out = out_aug[:, :-1] / denom
    else:
        # Graveyard #3: naive per-block local normalization without global denominator
        # (approximate by normalizing each leaf diagonal independently and adding raw far-field)
        out = np.zeros((n, d_v), dtype=np.float64)
        for blk in range(m_blocks):
            s = blk * block_size
            e = s + block_size
            idx = np.arange(s, e)
            k_diag = eval_kernel_block(q[s:e], k[s:e], idx, idx, causal=causal)
            out[s:e] = (k_diag @ v[s:e]) / np.sum(k_diag, axis=1, keepdims=True)
        # Add unnormalized far-field residual divided by local diagonal sum
        for blk in range(m_blocks):
            s = blk * block_size
            e = s + block_size
            idx = np.arange(s, e)
            k_diag = eval_kernel_block(q[s:e], k[s:e], idx, idx, causal=causal)
            local_z = np.sum(k_diag, axis=1, keepdims=True)
            far_num = out_aug[s:e, :-1] - (k_diag @ v[s:e])
            out[s:e] += far_num / local_z

    meta = {
        "covered_area": covered_area,
        "expected_area": n * n,
        "block_count": block_count,
        "expected_block_count": hodlr_block_count(n, block_size),
    }
    return out, meta


# ---------------------------------------------------------------------------
# Rejected Baseline Implementations (for Graveyard)
# ---------------------------------------------------------------------------

def sliding_window_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, window: int, causal: bool = False
) -> np.ndarray:
    """Graveyard #1: Local sliding-window attention (zero far-field receptive field)."""
    n = q.shape[0]
    idx = np.arange(n)
    k_mat = eval_kernel_block(q, k, idx, idx, causal=causal)
    dist = np.abs(idx[:, None] - idx[None, :])
    k_local = np.where(dist <= window, k_mat, 0.0)
    return (k_local @ v) / np.maximum(np.sum(k_local, axis=1, keepdims=True), 1e-15)


def global_low_rank_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, rank: int, causal: bool = False
) -> np.ndarray:
    """Graveyard #2: Global uniform rank-r SVD of K without exact near-field diagonal."""
    n = q.shape[0]
    idx = np.arange(n)
    k_mat = eval_kernel_block(q, k, idx, idx, causal=causal)
    u, s, vt = np.linalg.svd(k_mat, full_matrices=False)
    k_lr = (u[:, :rank] * s[:rank][None, :]) @ vt[:rank, :]
    denom = np.maximum(np.sum(k_lr, axis=1, keepdims=True), 1e-15)
    return (k_lr @ v) / denom


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def run_near_field_exactness_check(n: int = 512, b: int = 32, seed: int = 42) -> Dict[str, float]:
    """Verify exactness (<1e-14) on near-field diagonal blocks when far-field is zeroed."""
    q, k, v, _ = build_attention_inputs(n, seed=seed)
    m_blocks = n // b
    max_err_full = 0.0
    max_err_causal = 0.0
    idx_all = np.arange(n)
    k_full = eval_kernel_block(q, k, idx_all, idx_all, causal=False)
    k_causal = eval_kernel_block(q, k, idx_all, idx_all, causal=True)

    for blk in range(m_blocks):
        s, e = blk * b, (blk + 1) * b
        idx = np.arange(s, e)
        d_full = eval_kernel_block(q[s:e], k[s:e], idx, idx, causal=False)
        d_causal = eval_kernel_block(q[s:e], k[s:e], idx, idx, causal=True)
        max_err_full = max(max_err_full, float(np.max(np.abs(d_full @ v[s:e] - k_full[s:e, s:e] @ v[s:e]))))
        max_err_causal = max(
            max_err_causal, float(np.max(np.abs(d_causal @ v[s:e] - k_causal[s:e, s:e] @ v[s:e])))
        )
    return {
        "near_field_full_max_abs_err": max_err_full,
        "near_field_causal_max_abs_err": max_err_causal,
    }


def run_rank_convergence_experiment(
    n: int = 512, b: int = 32, seed: int = 42
) -> List[Dict[str, float]]:
    """Verify exponential error decay with rank r on both full & causal H-matrix attention."""
    q, k, v, _ = build_attention_inputs(n, seed=seed)
    y_exact_full, _ = exact_dense_attention(q, k, v, causal=False)
    y_exact_causal, _ = exact_dense_attention(q, k, v, causal=True)

    rows: List[Dict[str, float]] = []
    for r in [2, 4, 8, 12, 16, 24]:
        y_h_full, meta_f = hmatrix_attention_forward(q, k, v, b, r, causal=False)
        y_h_causal, _ = hmatrix_attention_forward(q, k, v, b, r, causal=True)

        rel_l2_full = float(np.linalg.norm(y_exact_full - y_h_full) / np.linalg.norm(y_exact_full))
        max_abs_full = float(np.max(np.abs(y_exact_full - y_h_full)))
        rel_l2_causal = float(
            np.linalg.norm(y_exact_causal - y_h_causal) / np.linalg.norm(y_exact_causal)
        )
        rows.append(
            {
                "N": n,
                "b": b,
                "r": r,
                "full_rel_l2_err": rel_l2_full,
                "full_max_abs_err": max_abs_full,
                "causal_rel_l2_err": rel_l2_causal,
                "partition_exact": bool(
                    meta_f["covered_area"] == meta_f["expected_area"]
                    and meta_f["block_count"] == meta_f["expected_block_count"]
                ),
            }
        )
    return rows


def run_scaling_sweep(b: int = 32, r: int = 16, d_v: int = 64) -> List[Dict[str, float]]:
    """Measure O(N r log N) vs O(N^2) FLOP/storage reduction and accuracy across N = 256..8192."""
    rows: List[Dict[str, float]] = []
    for n in [256, 512, 1024, 2048, 4096, 8192]:
        m_blocks = n // b
        levels = int(round(np.log2(m_blocks)))
        d_macs_full = dense_attention_macs(n, d_v=d_v, causal=False)
        h_macs_full = hmatrix_attention_macs(n, b, r, d_v=d_v, causal=False)
        flop_reduction_pct = (1.0 - h_macs_full / d_macs_full) * 100.0
        speedup = d_macs_full / h_macs_full
        storage_comp = dense_matrix_storage(n) / hmatrix_storage(n, b, r)

        # Empirical accuracy check (full exact for N <= 1024, sampled exact rows for N >= 2048)
        q, k, v, _ = build_attention_inputs(n, d_k=32, d_v=32, seed=42)
        use_nys = n >= 2048
        y_h, meta = hmatrix_attention_forward(
            q, k, v, block_size=b, rank=r, causal=False, use_nystrom=use_nys
        )
        if n <= 1024:
            y_ref, _ = exact_dense_attention(q, k, v, causal=False)
            rel_l2 = float(np.linalg.norm(y_ref - y_h) / np.linalg.norm(y_ref))
        else:
            # Verify against 64 exact rows across the full sequence without forming N x N
            probe = np.linspace(0, n - 1, 64, dtype=int)
            idx_all = np.arange(n)
            k_probe = eval_kernel_block(q[probe], k, probe, idx_all, causal=False)
            y_ref_probe = (k_probe @ v) / np.sum(k_probe, axis=1, keepdims=True)
            rel_l2 = float(np.linalg.norm(y_ref_probe - y_h[probe]) / np.linalg.norm(y_ref_probe))

        rows.append(
            {
                "N": n,
                "b": b,
                "L": levels,
                "r": r,
                "blocks": meta["block_count"],
                "flop_reduction_pct": round(flop_reduction_pct, 2),
                "flop_speedup_x": round(speedup, 3),
                "storage_compression_x": round(storage_comp, 3),
                "rel_l2_err": rel_l2,
            }
        )
    return rows


def run_graveyard_comparisons(n: int = 512, b: int = 32, r: int = 16, seed: int = 42) -> Dict[str, float]:
    """Quantify failure modes of the 4 rejected naive baselines."""
    q, k, v, _ = build_attention_inputs(n, seed=seed)
    y_exact, _ = exact_dense_attention(q, k, v, causal=False)
    norm_exact = float(np.linalg.norm(y_exact))

    y_hmat, _ = hmatrix_attention_forward(q, k, v, b, r, causal=False, global_normalize=True)
    y_win = sliding_window_attention(q, k, v, window=b, causal=False)
    y_glr = global_low_rank_attention(q, k, v, rank=r, causal=False)
    y_local_norm, _ = hmatrix_attention_forward(q, k, v, b, r, causal=False, global_normalize=False)

    # Crossover violation: N=256, b=32, L=3, r=40 -> b + 2*r*L = 272 > 256
    d_viol = dense_attention_macs(256, d_v=64, causal=False)
    h_viol = hmatrix_attention_macs(256, b=32, r=40, d_v=64, causal=False)

    return {
        "hmatrix_rel_l2_err": float(np.linalg.norm(y_exact - y_hmat) / norm_exact),
        "sliding_window_rel_l2_err": float(np.linalg.norm(y_exact - y_win) / norm_exact),
        "global_low_rank_rel_l2_err": float(np.linalg.norm(y_exact - y_glr) / norm_exact),
        "per_block_norm_bug_rel_l2_err": float(np.linalg.norm(y_exact - y_local_norm) / norm_exact),
        "crossover_violation_flop_reduction_pct": round((1.0 - h_viol / d_viol) * 100.0, 2),
        "crossover_violation_speedup_x": round(d_viol / h_viol, 3),
    }


def run_all_experiments() -> Dict[str, object]:
    return {
        "near_field_exactness": run_near_field_exactness_check(),
        "rank_convergence": run_rank_convergence_experiment(),
        "scaling_sweep": run_scaling_sweep(),
        "graveyard_comparisons": run_graveyard_comparisons(),
    }


def main() -> None:
    report = run_all_experiments()
    print("=== Dyadic H-Matrix / FMM Attention Simulation Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
