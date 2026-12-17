"""Pathway C: Hessian-Weighted Viterbi (CurveTQ-style) vs. Hadamard Rotation (QTIP/QuIP#).

Compares across 3 synthetic LLM weight + Hessian regimes (d_out=256, d_in=256):
  1. Anisotropic Activation Outliers (SmoothQuant/AWQ-like: 2% channels 100x H_jj, Gaussian W)
  2. Correlated Ill-Conditioned H (power-law spectrum + off-diag) + Mild Heavy-Tail W (Student-t nu=5)
  3. Extreme Weight Outliers (1% weights at +/- 12 sigma, aligned with outlier H channels)

Methods compared at K=2 and K=4 (L=6 CUBIC TCQ):
  - Unrotated Scalar (block-128 RTN)
  - AWQ-style Channel-Scaled Scalar (zero runtime rotation; folded scale)
  - Unrotated TCQ (ablation)
  - CurveTQ-Diag (Hessian-diagonal-weighted Viterbi, zero runtime rotation)
  - CurveTQ-LDL (LDL-diagonal-weighted Viterbi + block LDL error feedback, zero runtime rotation)
  - Hadamard + TCQ (QTIP-style randomized Hadamard rotation + TCQ, requires online FWHT)
  - Hadamard + E8 (QuIP#-style randomized Hadamard rotation + E8 lattice, requires online FWHT)
"""
from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
from scipy import linalg

from pathway_a_rate_distortion import (
    max_e8_shell_for_rate,
    quantize_rtn_block,
)
from tcq_bindings import MODE_CUBIC, e8_quantize, fwht, viterbi_encode


def relative_hessian_loss(W: np.ndarray, W_hat: np.ndarray, H: np.ndarray) -> float:
    """Exact layer-wise proxy loss: tr((W - W_hat) H (W - W_hat)^T) / tr(W H W^T)."""
    E = (W - W_hat).astype(np.float64)
    W64 = W.astype(np.float64)
    H64 = H.astype(np.float64)
    num = float(np.sum((E @ H64) * E))
    den = float(np.sum((W64 @ H64) * W64))
    return num / max(den, 1e-30)


def make_regimes(d_out: int = 256, d_in: int = 256, seed: int = 42) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    regimes: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    # --- Regime 1: Anisotropic Activation Outliers (SmoothQuant/AWQ-like) ---
    W1 = rng.standard_normal((d_out, d_in)).astype(np.float32)
    # Generate activation matrix X [4*d_in, d_in] with 2% outlier channels (std = 10 -> var = 100)
    scales1 = np.ones(d_in, dtype=np.float64)
    out_idx1 = rng.choice(d_in, size=max(1, d_in // 50), replace=False)
    scales1[out_idx1] = 10.0  # 100x Hessian variance
    # Mild correlation via AR(1) mixing
    X1 = rng.standard_normal((4 * d_in, d_in))
    for j in range(1, d_in):
        X1[:, j] = 0.2 * X1[:, j - 1] + np.sqrt(1.0 - 0.04) * X1[:, j]
    X1 *= scales1[None, :]
    H1 = (X1.T @ X1) / X1.shape[0] + 1e-4 * np.eye(d_in)
    regimes["R1_Activation_Outliers"] = (W1, H1.astype(np.float64))

    # --- Regime 2: Correlated Ill-Conditioned H + Student-t (nu=5) Weights ---
    U, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    eigvals = np.power(np.arange(1, d_in + 1, dtype=np.float64), -1.4)
    eigvals = eigvals / np.mean(eigvals)
    H2 = U @ np.diag(eigvals) @ U.T
    # Add 2% channel outliers on top
    scales2 = np.ones(d_in, dtype=np.float64)
    out_idx2 = rng.choice(d_in, size=max(1, d_in // 50), replace=False)
    scales2[out_idx2] = 6.0
    H2 = (scales2[:, None] * H2) * scales2[None, :] + 1e-4 * np.eye(d_in)
    # Heavy-tailed Student-t (nu=5) normalized to unit variance
    W2 = rng.standard_t(df=5.0, size=(d_out, d_in)) / np.sqrt(5.0 / 3.0)
    regimes["R2_Correlated_H_HeavyTail_W"] = (W2.astype(np.float32), H2.astype(np.float64))

    # --- Regime 3: Extreme Weight Outliers (1% weights at +/- 12 sigma) ---
    W3 = rng.standard_normal((d_out, d_in)).astype(np.float64)
    n_out = max(1, int(0.01 * d_out * d_in))
    flat_idx = rng.choice(d_out * d_in, size=n_out, replace=False)
    signs = rng.choice([-1.0, 1.0], size=n_out)
    W3.reshape(-1)[flat_idx] = signs * 12.0
    # Normalize overall RMS so scale is comparable, while kurtosis remains huge (>40)
    W3 = W3 / np.std(W3)
    regimes["R3_Extreme_Weight_Outliers"] = (W3.astype(np.float32), H1.astype(np.float64))

    return regimes


def ldl_decompose(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute LDL^T decomposition of SPD matrix H = L diag(D) L^T (L unit lower triangular)."""
    # Cholesky H = C C^T -> D_j = C_{jj}^2, L = C diag(1/C_{jj})
    C = linalg.cholesky(H, lower=True)
    d_sqrt = np.diag(C)
    D = d_sqrt ** 2
    L = C / d_sqrt[None, :]
    return L, D


def quantize_awq_scalar(W: np.ndarray, H: np.ndarray, K: int, block_size: int = 128) -> np.ndarray:
    """AWQ-style per-channel activation scaling s_j = (H_jj)^(alpha/2), grid-searched alpha in [0, 1]."""
    h_diag = np.maximum(np.diag(H), 1e-8)
    best_loss = float("inf")
    best_W = None
    for alpha in np.linspace(0.0, 1.0, 11):
        s = np.power(h_diag, 0.5 * alpha)
        s = s / np.exp(np.mean(np.log(s)))  # geometric mean 1
        W_scaled = W * s[None, :]
        # Quantize row-wise in blocks of 128
        Q_scaled = np.empty_like(W_scaled)
        for i in range(W.shape[0]):
            Q_scaled[i] = quantize_rtn_block(W_scaled[i], K=K, block_size=block_size)
        W_hat = Q_scaled / s[None, :]
        loss = relative_hessian_loss(W, W_hat, H)
        if loss < best_loss:
            best_loss = loss
            best_W = W_hat
    return best_W


def quantize_hadamard_tcq(
    W: np.ndarray,
    L_bits: int,
    K: int,
    rng: np.random.Generator,
    mode: int = MODE_CUBIC,
) -> np.ndarray:
    """QTIP-style randomized Hadamard rotation (right + left) + unweighted Viterbi TCQ."""
    d_out, d_in = W.shape
    s_in = rng.choice([-1.0, 1.0], size=d_in).astype(np.float32)
    s_out = rng.choice([-1.0, 1.0], size=d_out).astype(np.float32)

    # Rotate: W' = H_out (diag(s_out) W diag(s_in)) H_in^T
    W_rot = fwht(W * s_in[None, :])
    W_rot = fwht((W_rot * s_out[:, None]).T).T

    # Per-row optimal RMS scale (matches std * optimal shrink ~ 0.96 for K=2, 0.99 for K=4)
    shrink = 0.955 if K == 2 else (0.985 if K == 3 else 0.995)
    row_std = np.std(W_rot, axis=1, keepdims=True)
    W_norm = W_rot / np.maximum(row_std, 1e-8)
    _, _, Q_norm = viterbi_encode(W_norm, L=L_bits, K=K, mode=mode, seed=12345, scale=shrink)
    Q_rot = Q_norm * row_std

    # Inverse rotate
    Q = fwht(Q_rot.T).T * s_out[:, None]
    Q = fwht(Q) * s_in[None, :]
    return Q


def quantize_hadamard_e8(W: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """QuIP#-style randomized Hadamard rotation + spherical-shell E8 lattice quantizer."""
    d_out, d_in = W.shape
    s_in = rng.choice([-1.0, 1.0], size=d_in).astype(np.float32)
    s_out = rng.choice([-1.0, 1.0], size=d_out).astype(np.float32)

    W_rot = fwht(W * s_in[None, :])
    W_rot = fwht((W_rot * s_out[:, None]).T).T

    max_m, _ = max_e8_shell_for_rate(K)
    max_norm2 = float(2 * max_m)
    # Empirically optimal E8 scale for unit-variance Gaussian from Pathway A
    e8_scale = 0.89 if K == 2 else (0.58 if K == 3 else 0.36)
    row_std = np.std(W_rot, axis=1, keepdims=True)
    W_norm = W_rot / np.maximum(row_std, 1e-8)
    Q_norm = e8_quantize(W_norm, scale=e8_scale, max_norm2=max_norm2)
    Q_rot = Q_norm * row_std

    Q = fwht(Q_rot.T).T * s_out[:, None]
    Q = fwht(Q) * s_in[None, :]
    return Q


def quantize_curvetq_diag(
    W: np.ndarray,
    H: np.ndarray,
    L_bits: int,
    K: int,
    mode: int = MODE_CUBIC,
) -> np.ndarray:
    """CurveTQ-Diag: Hessian-diagonal-weighted Viterbi along rows, zero runtime rotation."""
    d_out, d_in = W.shape
    h_diag = np.maximum(np.diag(H), 1e-8).astype(np.float32)
    h_mat = np.broadcast_to(h_diag[None, :], (d_out, d_in)).copy()

    shrink = 0.955 if K == 2 else (0.985 if K == 3 else 0.995)
    row_std = np.std(W, axis=1, keepdims=True)
    W_norm = W / np.maximum(row_std, 1e-8)
    _, _, Q_norm = viterbi_encode(
        W_norm, L=L_bits, K=K, mode=mode, seed=12345, scale=shrink, hess_diag=h_mat
    )
    return Q_norm * row_std


def quantize_curvetq_ldl(
    W: np.ndarray,
    H: np.ndarray,
    L_bits: int,
    K: int,
    block_cols: int = 32,
    mode: int = MODE_CUBIC,
) -> np.ndarray:
    """CurveTQ-LDL: Folds Hessian LDL diagonal D into Viterbi + block LDL error feedback.

    For H = L D L^T (reverse-ordered or standard LDL), quantizing column blocks from right
    to left (j = d-1 down to 0) with LDL feedback eliminates off-diagonal error coupling
    while keeping ZERO runtime rotation!
    """
    d_out, d_in = W.shape
    # Reverse column order so standard lower-triangular Cholesky gives upper-triangular feedback
    # Equivalently, H = L D L^T => (W - Q) L D^{1/2} has row j depending on columns >= j.
    # Quantizing from col d_in-1 down to 0 lets error in col k feed back into col j < k!
    L_mat, D_vec = ldl_decompose(H)
    shrink = 0.955 if K == 2 else (0.985 if K == 3 else 0.995)
    row_std = np.std(W, axis=1, keepdims=True)
    W_orig = (W / np.maximum(row_std, 1e-8)).astype(np.float64)
    W_work = W_orig.copy()
    Q_norm = np.zeros_like(W_orig)

    # Exact block LDLQ: H = L D L^T (L unit lower-triangular).
    # (E L)_{:, k} = (W_{:, k} - Q_{:, k}) + sum_{j > k} (W_{:, j} - Q_{:, j}) L_{j, k}.
    # Processing right-to-left uses raw error E_blk = W_orig - Q_blk (not W_work - Q_blk!).
    for end in range(d_in, 0, -block_cols):
        start = max(0, end - block_cols)
        W_blk = W_work[:, start:end].astype(np.float32)
        d_blk = np.broadcast_to(D_vec[start:end].astype(np.float32)[None, :], W_blk.shape).copy()
        _, _, Q_blk = viterbi_encode(
            W_blk, L=L_bits, K=K, mode=mode, seed=12345, scale=shrink, hess_diag=d_blk
        )
        Q_norm[:, start:end] = Q_blk
        if start > 0:
            E_blk = W_orig[:, start:end] - Q_blk.astype(np.float64)
            W_work[:, :start] += E_blk @ L_mat[start:end, :start]

    return (Q_norm * row_std).astype(np.float32)


def benchmark_fwht_overhead(d: int = 4096) -> Dict[int, float]:
    """Measure CPU FWHT latency (ms) for batch sizes 1, 8, 32, 128 at hidden dim d=4096."""
    rng = np.random.default_rng(0)
    timings: Dict[int, float] = {}
    for batch in [1, 8, 32, 128]:
        x = rng.standard_normal((batch, d)).astype(np.float32)
        _ = fwht(x)  # warmup
        iters = 200 if batch <= 8 else 50
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fwht(x)
        t1 = time.perf_counter()
        timings[batch] = round(((t1 - t0) / iters) * 1000.0, 4)
    return timings


def run_pathway_c(d_out: int = 256, d_in: int = 256, L_bits: int = 6, seed: int = 42) -> Dict:
    regimes = make_regimes(d_out=d_out, d_in=d_in, seed=seed)
    rows: List[Dict] = []

    for r_name, (W, H) in regimes.items():
        w_kurt = float(np.mean(((W - np.mean(W)) / np.std(W)) ** 4))
        h_diag = np.diag(H)
        h_cond = float(np.linalg.cond(H))
        h_max_med = float(np.max(h_diag) / np.median(h_diag))

        for K in [2, 4]:
            rng = np.random.default_rng(seed + K)
            shrink = 0.955 if K == 2 else 0.995
            row_std = np.std(W, axis=1, keepdims=True)

            # 1. Unrotated Scalar RTN (blk-128)
            Q_rtn = np.vstack([quantize_rtn_block(W[i], K=K, block_size=128) for i in range(d_out)])
            loss_rtn = relative_hessian_loss(W, Q_rtn, H)

            # 2. AWQ-style Channel-Scaled Scalar (blk-128, zero runtime rotation)
            Q_awq = quantize_awq_scalar(W, H, K=K, block_size=128)
            loss_awq = relative_hessian_loss(W, Q_awq, H)

            # 3. Unrotated TCQ (ablation, unweighted Viterbi)
            _, _, Q_tcq_n = viterbi_encode(W / np.maximum(row_std, 1e-8), L=L_bits, K=K, mode=MODE_CUBIC, seed=12345, scale=shrink)
            Q_tcq = Q_tcq_n * row_std
            loss_tcq = relative_hessian_loss(W, Q_tcq, H)

            # 4. CurveTQ-Diag (Hessian-diagonal-weighted Viterbi, zero runtime rotation)
            Q_ctq_d = quantize_curvetq_diag(W, H, L_bits=L_bits, K=K, mode=MODE_CUBIC)
            loss_ctq_d = relative_hessian_loss(W, Q_ctq_d, H)

            # 5. CurveTQ-LDL (LDL-diagonal-weighted Viterbi + block LDL feedback, zero runtime rotation)
            Q_ctq_l = quantize_curvetq_ldl(W, H, L_bits=L_bits, K=K, block_cols=32, mode=MODE_CUBIC)
            loss_ctq_l = relative_hessian_loss(W, Q_ctq_l, H)

            # 6. Hadamard + TCQ (QTIP-style, requires online FWHT)
            Q_had_tcq = quantize_hadamard_tcq(W, L_bits=L_bits, K=K, rng=rng, mode=MODE_CUBIC)
            loss_had_tcq = relative_hessian_loss(W, Q_had_tcq, H)

            # 7. Hadamard + E8 (QuIP#-style, requires online FWHT)
            Q_had_e8 = quantize_hadamard_e8(W, K=K, rng=rng)
            loss_had_e8 = relative_hessian_loss(W, Q_had_e8, H)

            for m_name, loss_val, needs_rot in [
                ("Scalar RTN (blk-128)", loss_rtn, False),
                ("AWQ Channel-Scaled Scalar", loss_awq, False),
                ("Unrotated TCQ (unweighted)", loss_tcq, False),
                ("CurveTQ-Diag (H_jj Viterbi)", loss_ctq_d, False),
                ("CurveTQ-LDL (LDL + Viterbi)", loss_ctq_l, False),
                ("Hadamard + TCQ (QTIP-style)", loss_had_tcq, True),
                ("Hadamard + E8 (QuIP#-style)", loss_had_e8, True),
            ]:
                rows.append({
                    "regime": r_name,
                    "w_kurtosis": round(w_kurt, 2),
                    "h_cond": round(h_cond, 1),
                    "h_max_over_med": round(h_max_med, 1),
                    "K": K,
                    "L": L_bits,
                    "method": m_name,
                    "runtime_rotation": needs_rot,
                    "rel_hessian_mse": loss_val,
                })

    fwht_ms = benchmark_fwht_overhead(d=4096)
    return {
        "d_out": d_out,
        "d_in": d_in,
        "L_bits": L_bits,
        "fwht_4096_ms_by_batch": fwht_ms,
        "results": rows,
    }


if __name__ == "__main__":
    out = run_pathway_c()
    print(f"{'Regime':<28} | {'K':>2} | {'Method':<28} | {'Rot?':>4} | {'Rel H-MSE':>10}")
    print("-" * 82)
    for r in out["results"]:
        print(
            f"{r['regime']:<28} | {r['K']:>2} | {r['method']:<28} | "
            f"{'Yes' if r['runtime_rotation'] else 'No':>4} | {r['rel_hessian_mse']:>10.5f}"
        )
    print("\nFWHT (d=4096) latency (ms) by batch size:", out["fwht_4096_ms_by_batch"])
