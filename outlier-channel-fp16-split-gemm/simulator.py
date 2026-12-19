"""Simulator for Wave 62 Lab 4: Mixed-Precision Outlier-Channel Decomposition
(99% INT4/FP4 + 1% FP16 Sparse-Column GEMM) with Fused Warp-Level Epilogue Merge.

Compares:
  - Novel Algorithm 1 (`Split99-INT4-1-FP16-FusedEpilogue`): Offline contiguous column permutation
    (99% INT4 inliers + 1% FP16 outliers) with fused warp-level register epilogue merge.
  - Novel Algorithm 2 (`Dynamic-Knee-FP4-FP16-FusedMerge`): Adaptive outlier knee-point detector
    (0.5%-2.5% FP16 columns) + FP4-E2M1 inliers with 16-col alignment and fused epilogue merge.
  - Dead End D1 (`Uniform-INT4-NoSplit`): 100% INT4 quantization without outlier split.
  - Dead End D2 (`Unfused-TwoKernel-HBM-Merge`): Two separate GEMMs paying 3x output HBM traffic.
  - Dead End D3 (`Unaligned-ScatterGather-Outliers`): Non-permuted random-column scatter/gather
    causing uncoalesced 32-byte HBM sector amplification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

FP4_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
FP4_E2M1_GRID = np.concatenate((-FP4_E2M1_POS[:0:-1], FP4_E2M1_POS))
FP4_MAX = 6.0


@dataclass(frozen=True)
class SplitGemmResult:
    method: str
    outlier_frac: float
    eff_bpw: float
    sqnr_db: float
    mse: float
    exact_split_err: float
    hbm_bytes_total: int
    est_latency_us: float
    speedup_vs_fp16: float


def quantize_int4(arr: np.ndarray, axis: int = 1) -> np.ndarray:
    qmax = 7.0
    amax = np.max(np.abs(arr), axis=axis, keepdims=True)
    scale = np.where(amax > 1e-12, amax / qmax, 1.0)
    return np.clip(np.round(arr / scale), -qmax, qmax) * scale


def quantize_fp4(arr: np.ndarray, axis: int = 1) -> np.ndarray:
    amax = np.max(np.abs(arr), axis=axis, keepdims=True)
    scale = np.where(amax > 1e-12, amax / FP4_MAX, 1.0)
    normed = np.clip(arr / scale, -FP4_MAX, FP4_MAX)
    idx = np.abs(normed[..., None] - FP4_E2M1_GRID).argmin(axis=-1)
    return FP4_E2M1_GRID[idx] * scale


def quantize_fp16(arr: np.ndarray) -> np.ndarray:
    return arr.astype(np.float16).astype(np.float64)


def model_b200_gemm_latency_us(
    m_tokens: int,
    k_in: int,
    n_out: int,
    k_out_cols: int,
    fused_epilogue: bool,
    permuted_contiguous: bool,
    fp16_ref: bool = False,
) -> Tuple[int, float]:
    """Analytical B200 (8000 GB/s HBM3e, 3.5 us kernel launch overhead) HBM bytes & latency model.

    Models a full LLM projection layer (scaled to realistic hidden size K_hw=4096, N_hw=14336,
    M_hw=m_tokens) using the measured outlier fraction k_out_cols / k_in.
    """
    hbm_bw_b_per_us = 8000.0 * 1e3  # 8.0e9 bytes / ms = 8.0e6 bytes / us
    launch_us = 3.5

    # Project simulated proportions onto realistic B200 LLM projection dimensions
    K_hw = 4096
    N_hw = 14336
    M_hw = m_tokens
    out_frac = k_out_cols / max(k_in, 1)
    K_out_hw = int(np.ceil((K_hw * out_frac) / 16.0) * 16)
    K_in_hw = K_hw - K_out_hw

    if fp16_ref:
        w_bytes = N_hw * K_hw * 2
        x_bytes = M_hw * K_hw * 2
        y_bytes = M_hw * N_hw * 2
        total_b = w_bytes + x_bytes + y_bytes
        return total_b, (total_b / hbm_bw_b_per_us) + launch_us

    # Weight HBM bytes: 4-bit (0.5 B) for inliers + 16-bit (2 B) for outliers
    w_in_bytes = (N_hw * K_in_hw) // 2
    if permuted_contiguous:
        w_out_bytes = N_hw * K_out_hw * 2
        x_bytes = M_hw * K_hw * 2
    else:
        # Unaligned scatter-gather: each 2-byte outlier element fetches a 32-byte HBM sector (16x amp)
        w_out_bytes = N_hw * K_out_hw * 32
        x_bytes = M_hw * K_in_hw * 2 + M_hw * K_out_hw * 32

    if fused_epilogue:
        # Single fused write of FP16 Y from warp accumulator registers
        y_bytes = M_hw * N_hw * 2
        launches = 1
    else:
        # Unfused 2-kernel: Kernel 1 writes Y_in (2B), Kernel 2 reads Y_in (2B) + writes Y (2B) = 3x Y traffic
        y_bytes = 3 * M_hw * N_hw * 2
        launches = 2

    total_b = w_in_bytes + w_out_bytes + x_bytes + y_bytes
    lat_us = (total_b / hbm_bw_b_per_us) + launches * launch_us
    return total_b, lat_us


def run_split_gemm(
    method: str,
    X: np.ndarray,
    W: np.ndarray,
    out_idx: np.ndarray,
    inlier_fmt: str,
    fused_epilogue: bool,
    permuted_contiguous: bool,
    m_hw: int = 128,
) -> SplitGemmResult:
    """Execute mixed-precision split GEMM and verify exact algebraic decomposition."""
    k_in = X.shape[1]
    n_out = W.shape[0]
    Y_ref = X @ W.T

    mask_out = np.zeros(k_in, dtype=bool)
    if len(out_idx) > 0:
        mask_out[out_idx] = True
    mask_in = ~mask_out

    # Exact algebraic split check in FP64
    X_in, W_in = X[:, mask_in], W[:, mask_in]
    X_out, W_out = X[:, mask_out], W[:, mask_out]
    Y_split_exact = (X_in @ W_in.T if X_in.shape[1] > 0 else 0.0) + (
        X_out @ W_out.T if X_out.shape[1] > 0 else 0.0
    )
    exact_err = float(np.max(np.abs(Y_ref - Y_split_exact)))

    # Quantized inlier GEMM + FP16 outlier GEMM
    if X_in.shape[1] > 0:
        if inlier_fmt == "INT4":
            Y_in_q = quantize_int4(X_in, axis=1) @ quantize_int4(W_in, axis=1).T
        elif inlier_fmt == "FP4":
            Y_in_q = quantize_fp4(X_in, axis=1) @ quantize_fp4(W_in, axis=1).T
        else:
            raise ValueError(f"Unsupported format: {inlier_fmt}")
    else:
        Y_in_q = np.zeros_like(Y_ref)

    if X_out.shape[1] > 0:
        Y_out_q = quantize_fp16(X_out) @ quantize_fp16(W_out).T
    else:
        Y_out_q = np.zeros_like(Y_ref)

    Y_hat = Y_in_q + Y_out_q
    diff = Y_ref - Y_hat
    mse = float(np.mean(diff ** 2))
    sig_pow = float(np.mean(Y_ref ** 2))
    sqnr_db = float(10.0 * np.log10(max(sig_pow, 1e-30) / max(mse, 1e-30)))

    out_frac = len(out_idx) / float(k_in)
    eff_bpw = (1.0 - out_frac) * 4.0 + out_frac * 16.0

    _, fp16_lat = model_b200_gemm_latency_us(m_hw, k_in, n_out, 0, True, True, fp16_ref=True)
    hbm_b, lat_us = model_b200_gemm_latency_us(
        m_hw, k_in, n_out, len(out_idx), fused_epilogue, permuted_contiguous, fp16_ref=False
    )

    return SplitGemmResult(
        method=method,
        outlier_frac=out_frac,
        eff_bpw=eff_bpw,
        sqnr_db=sqnr_db,
        mse=mse,
        exact_split_err=exact_err,
        hbm_bytes_total=hbm_b,
        est_latency_us=lat_us,
        speedup_vs_fp16=fp16_lat / max(lat_us, 1e-9),
    )


def select_fixed_1pct_outliers(X: np.ndarray) -> np.ndarray:
    """Novel Algorithm 1 selector: top 1% activation channels by column max magnitude."""
    k_in = X.shape[1]
    k_out = max(1, int(round(0.01 * k_in)))
    col_max = np.max(np.abs(X), axis=0)
    return np.argsort(-col_max)[:k_out]


def select_dynamic_knee_outliers(X: np.ndarray, max_frac: float = 0.025) -> np.ndarray:
    """Novel Algorithm 2 selector: adaptive MAD knee-point outlier detector capped at 2.5%."""
    k_in = X.shape[1]
    col_max = np.max(np.abs(X), axis=0)
    med = float(np.median(col_max)) + 1e-12
    mad = float(np.median(np.abs(col_max - med))) + 1e-12
    # Detect all channels exceeding median + 8*MAD (or > 4.5x median)
    thresh = max(med * 4.5, med + 8.0 * mad)
    idx = np.where(col_max > thresh)[0]
    k_cap = max(1, int(round(max_frac * k_in)))
    if len(idx) > k_cap:
        idx = idx[np.argsort(-col_max[idx])[:k_cap]]
    elif len(idx) == 0:
        idx = np.argsort(-col_max)[: max(1, int(round(0.005 * k_in)))]
    return idx


def generate_split_workload(
    seed: int,
    n_tokens: int = 64,
    k_in: int = 512,
    n_out: int = 128,
    true_outlier_pct: float = 0.01,
    outlier_scale: float = 55.0,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_tokens, k_in)) * 0.5
    W = rng.standard_normal((n_out, k_in)) * 0.08
    n_out_ch = max(1, int(round(true_outlier_pct * k_in)))
    out_ch = rng.choice(k_in, size=n_out_ch, replace=False)
    for idx, ch in enumerate(out_ch):
        X[:, ch] *= outlier_scale * (0.8 + 0.4 * (idx / max(n_out_ch - 1, 1)))
        W[:, ch] *= 0.12
    return X, W


def run_all_benchmarks() -> List[Dict[str, object]]:
    configs = [
        ("Llama-1pct-Outlier-55x", 101, 0.010, 55.0, 256),
        ("MoE-1.5pct-Outlier-65x", 202, 0.015, 65.0, 256),
        ("LongCtx-2pct-Outlier-75x", 303, 0.020, 75.0, 512),
    ]
    rows: List[Dict[str, object]] = []
    for name, seed, pct, scale, m_hw in configs:
        X, W = generate_split_workload(seed=seed, true_outlier_pct=pct, outlier_scale=scale)
        idx_1pct = select_fixed_1pct_outliers(X)
        idx_dyn = select_dynamic_knee_outliers(X)

        a1 = run_split_gemm("Split99-INT4-1-FP16-FusedEpilogue", X, W, idx_1pct, "INT4", True, True, m_hw)
        a2 = run_split_gemm("Dynamic-Knee-FP4-FP16-FusedMerge", X, W, idx_dyn, "FP4", True, True, m_hw)
        d1 = run_split_gemm("Uniform-INT4-NoSplit", X, W, np.array([], dtype=np.int64), "INT4", True, True, m_hw)
        d2 = run_split_gemm("Unfused-TwoKernel-HBM-Merge", X, W, idx_dyn, "INT4", False, True, m_hw)
        d3 = run_split_gemm("Unaligned-ScatterGather-Outliers", X, W, idx_dyn, "INT4", True, False, m_hw)

        rows.append({"workload": name, "alg1": a1, "alg2": a2, "d1": d1, "d2": d2, "d3": d3})
    return rows


if __name__ == "__main__":
    for r in run_all_benchmarks():
        a1, a2, d1, d2, d3 = r["alg1"], r["alg2"], r["d1"], r["d2"], r["d3"]
        print(
            f"{r['workload']:24s} | SQNR: A1={a1.sqnr_db:5.2f} A2={a2.sqnr_db:5.2f} D1={d1.sqnr_db:5.2f} "
            f"| Spd(vsFP16): A1={a1.speedup_vs_fp16:.2f}x A2={a2.speedup_vs_fp16:.2f}x "
            f"D2={d2.speedup_vs_fp16:.2f}x D3={d3.speedup_vs_fp16:.2f}x | bpw_A2={a2.eff_bpw:.2f}"
        )
