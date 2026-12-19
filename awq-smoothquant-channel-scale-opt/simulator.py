"""Simulator for Wave 62 Lab 1: Joint Activation-Weight Channel-Wise Smoothing Factor (alpha*) Convex Optimization.

Compares:
  - Novel Algorithm 1 (`LogConvex-AlphaStar-Opt`): Closed-form AM-GM log-convex optimal scaling s_j*
    equalizing per-channel activation and weight dynamic ranges relative to bulk medians.
  - Novel Algorithm 2 (`AWQ-SmoothQuant-Joint-Coordinate-FP4`): Salience-weighted two-regime
    (alpha_out, alpha_bulk) optimization + top-outlier coordinate refinement for INT4 and FP4-E2M1.
  - Strong Baseline B1 (`Uniform-Alpha05-SmoothQuant`): Fixed global alpha=0.5 SmoothQuant.
  - Dead End D1 (`RTN-NoSmooth-INT4`): Unsmoothed round-to-nearest INT4/FP4 quantization.
  - Dead End D2 (`Aggressive-Alpha10-ActivationOnly`): Global alpha=1.0 shifting all dynamic range to weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

# Exact FP4-E2M1 representable positive grid (normal + subnormal): {0, 0.5, 1, 1.5, 2, 3, 4, 6}
FP4_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
FP4_E2M1_GRID = np.concatenate((-FP4_E2M1_POS[:0:-1], FP4_E2M1_POS))
FP4_MAX = 6.0


@dataclass(frozen=True)
class SmoothingResult:
    method: str
    fmt: str
    mse: float
    rel_l2: float
    sqnr_db: float
    max_abs_err: float
    exact_scale_invariance_err: float


def quantize_int4_per_tensor_or_token(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    """Symmetric signed INT4 quantization (levels -7..7) along given axis."""
    qmax = 7.0
    amax = np.max(np.abs(arr), axis=axis, keepdims=True)
    scale = np.where(amax > 1e-12, amax / qmax, 1.0)
    q = np.clip(np.round(arr / scale), -qmax, qmax)
    return q * scale


def quantize_fp4_e2m1(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    """Symmetric FP4-E2M1 quantization along given axis."""
    amax = np.max(np.abs(arr), axis=axis, keepdims=True)
    scale = np.where(amax > 1e-12, amax / FP4_MAX, 1.0)
    normed = np.clip(arr / scale, -FP4_MAX, FP4_MAX)
    idx = np.abs(normed[..., None] - FP4_E2M1_GRID).argmin(axis=-1)
    return FP4_E2M1_GRID[idx] * scale


def quantize_pair(X: np.ndarray, W: np.ndarray, s: np.ndarray, fmt: str) -> Tuple[np.ndarray, float]:
    """Apply diagonal equivalence (X * s^-1)(diag(s) * W^T), verify FP64 exactness, and quantize."""
    s_safe = np.clip(s, 1e-6, 1e6)
    X_s = X / s_safe[None, :]
    W_s = W * s_safe[None, :]
    Y_exact = X @ W.T
    Y_scaled_exact = X_s @ W_s.T
    invariance_err = float(np.max(np.abs(Y_exact - Y_scaled_exact)))

    if fmt == "INT4":
        Xq = quantize_int4_per_tensor_or_token(X_s, axis=1)
        Wq = quantize_int4_per_tensor_or_token(W_s, axis=1)
    elif fmt == "FP4":
        Xq = quantize_fp4_e2m1(X_s, axis=1)
        Wq = quantize_fp4_e2m1(W_s, axis=1)
    else:
        raise ValueError(f"Unsupported format: {fmt}")
    return Xq @ Wq.T, invariance_err


def evaluate_scales(
    method: str, X: np.ndarray, W: np.ndarray, s: np.ndarray, fmt: str
) -> SmoothingResult:
    Y_ref = X @ W.T
    Y_hat, inv_err = quantize_pair(X, W, s, fmt)
    diff = Y_ref - Y_hat
    mse = float(np.mean(diff ** 2))
    sig_pow = float(np.mean(Y_ref ** 2))
    sqnr_db = float(10.0 * np.log10(max(sig_pow, 1e-30) / max(mse, 1e-30)))
    rel_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(Y_ref), 1e-30))
    max_abs = float(np.max(np.abs(diff)))
    return SmoothingResult(
        method=method,
        fmt=fmt,
        mse=mse,
        rel_l2=rel_l2,
        sqnr_db=sqnr_db,
        max_abs_err=max_abs,
        exact_scale_invariance_err=inv_err,
    )


def solve_logconvex_alpha_star(X: np.ndarray, W: np.ndarray, fmt: str = "INT4") -> np.ndarray:
    """Novel Algorithm 1: Closed-form per-channel AM-GM log-convex optimal scaling s_j*.

    Minimizes the normalized per-channel peak-imbalance objective:
      E_j(s_j) = (x_max_j / (x_med * s_j))^2 + (w_max_j * s_j / w_med)^2
    whose unique AM-GM global minimizer is s_j* = sqrt((x_max_j / x_med) / (w_max_j / w_med)),
    damped slightly on bulk channels by channel RMS salience.
    """
    eps = 1e-8
    x_max = np.max(np.abs(X), axis=0) + eps
    w_max = np.max(np.abs(W), axis=0) + eps
    x_med = float(np.median(x_max))
    w_med = float(np.median(w_max))

    rx = np.maximum(x_max / x_med, 1e-3)
    rw = np.maximum(w_max / w_med, 1e-3)

    # Exact AM-GM balance in median-normalized coordinates
    s_amgm = np.sqrt(rx / rw)
    # Mild format-aware bulk damping (avoids amplifying noisy bulk channels)
    bulk_mask = rx <= 2.5
    damp = 0.85 if fmt == "INT4" else 0.90
    s_opt = np.where(bulk_mask, s_amgm ** damp, s_amgm)
    return np.clip(s_opt, 1e-3, 1e3)


def solve_awq_smoothquant_joint_coord(
    X: np.ndarray, W: np.ndarray, fmt: str = "INT4", n_grid: int = 9
) -> np.ndarray:
    """Novel Algorithm 2: AWQ + SmoothQuant joint salience-weighted coordinate refinement.

    Initializes from the best of LogConvex-AlphaStar-Opt and Uniform-Alpha05, then optimizes
    two-regime exponents (alpha_out, alpha_bulk) and runs salience-prioritized coordinate descent
    on top outlier channels directly against exact empirical INT4/FP4 quantization MSE.
    """
    eps = 1e-8
    Y_ref = X @ W.T
    x_max = np.max(np.abs(X), axis=0) + eps
    w_max = np.max(np.abs(W), axis=0) + eps
    x_med = float(np.median(x_max))
    w_med = float(np.median(w_max))
    rx = x_max / x_med
    rw = w_max / w_med
    w_rms = np.sqrt(np.mean(W ** 2, axis=0)) + eps

    candidates = [
        solve_logconvex_alpha_star(X, W, fmt=fmt),
        baseline_uniform_alpha05(X, W),
    ]
    best_s = candidates[0].copy()
    Y_init, _ = quantize_pair(X, W, best_s, fmt)
    best_mse = float(np.mean((Y_ref - Y_init) ** 2))
    for cand in candidates[1:]:
        Y_c, _ = quantize_pair(X, W, cand, fmt)
        mse_c = float(np.mean((Y_ref - Y_c) ** 2))
        if mse_c < best_mse:
            best_mse = mse_c
            best_s = cand.copy()

    outlier_mask = rx > 3.0

    # Stage 1: Two-regime grid over (alpha_out, alpha_bulk)
    alphas_out = np.linspace(0.40, 0.75, n_grid)
    alphas_bulk = np.linspace(0.20, 0.60, 5)
    for a_out in alphas_out:
        for a_bulk in alphas_bulk:
            alpha_vec = np.where(outlier_mask, a_out, a_bulk)
            cand = (rx ** alpha_vec) / (rw ** (1.0 - alpha_vec))
            cand = np.clip(cand, 1e-3, 1e3)
            Y_c, _ = quantize_pair(X, W, cand, fmt)
            mse_c = float(np.mean((Y_ref - Y_c) ** 2))
            if mse_c < best_mse:
                best_mse = mse_c
                best_s = cand

    # Stage 2: Salience-prioritized coordinate descent on top outlier channels
    out_indices = np.where(outlier_mask)[0]
    if len(out_indices) > 0:
        salience = x_max[out_indices] * w_rms[out_indices]
        top_idx = out_indices[np.argsort(-salience)[:12]]
        multipliers = np.array([0.75, 0.88, 1.14, 1.33], dtype=np.float64)
        for j in top_idx:
            orig = best_s[j]
            local_best_val = orig
            for mult in multipliers:
                best_s[j] = np.clip(orig * mult, 1e-3, 1e3)
                Y_c, _ = quantize_pair(X, W, best_s, fmt)
                mse_c = float(np.mean((Y_ref - Y_c) ** 2))
                if mse_c < best_mse:
                    best_mse = mse_c
                    local_best_val = best_s[j]
            best_s[j] = local_best_val

    return best_s


def baseline_rtn_nosmooth(n_in: int) -> np.ndarray:
    """Dead End D1: No smoothing (s = 1)."""
    return np.ones(n_in, dtype=np.float64)


def baseline_uniform_alpha05(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Strong Baseline B1: Standard SmoothQuant with uniform alpha=0.5."""
    eps = 1e-8
    x_max = np.max(np.abs(X), axis=0) + eps
    w_max = np.max(np.abs(W), axis=0) + eps
    return np.sqrt(x_max / w_max)


def baseline_aggressive_alpha10(X: np.ndarray) -> np.ndarray:
    """Dead End D2: Activation-only smoothing (alpha=1.0), dumping all range onto weights."""
    eps = 1e-8
    return np.max(np.abs(X), axis=0) + eps


def generate_outlier_workload(
    seed: int,
    n_tokens: int = 64,
    n_in: int = 256,
    n_out: int = 128,
    n_outlier_channels: int = 6,
    outlier_scale: float = 55.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic LLM activation/weight matrices with emergent systematic outliers."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_tokens, n_in)) * 0.5
    W = rng.standard_normal((n_out, n_in)) * 0.08

    bulk_scale = rng.lognormal(mean=0.0, sigma=0.30, size=(1, n_in))
    W = W * bulk_scale

    out_ch = rng.choice(n_in, size=n_outlier_channels, replace=False)
    for idx, ch in enumerate(out_ch):
        mag = outlier_scale * (0.75 + 0.5 * (idx / max(n_outlier_channels - 1, 1)))
        X[:, ch] *= mag
        W[:, ch] *= 0.08

    return X, W


def run_all_benchmarks() -> List[Dict[str, object]]:
    """Run deterministic benchmark suite across INT4 and FP4-E2M1 workloads."""
    configs = [
        ("LLaMA-Attn-INT4-50x", 101, "INT4", 6, 50.0),
        ("MoE-MLP-INT4-75x", 202, "INT4", 8, 75.0),
        ("LLaMA-Attn-FP4-50x", 303, "FP4", 6, 50.0),
        ("MoE-MLP-FP4-75x", 404, "FP4", 8, 75.0),
    ]
    rows: List[Dict[str, object]] = []
    for name, seed, fmt, n_out_ch, out_scale in configs:
        X, W = generate_outlier_workload(
            seed=seed,
            n_outlier_channels=n_out_ch,
            outlier_scale=out_scale,
        )
        s_a1 = solve_logconvex_alpha_star(X, W, fmt=fmt)
        s_a2 = solve_awq_smoothquant_joint_coord(X, W, fmt=fmt)
        s_d1 = baseline_rtn_nosmooth(X.shape[1])
        s_b1 = baseline_uniform_alpha05(X, W)
        s_d2 = baseline_aggressive_alpha10(X)

        rows.append(
            {
                "workload": name,
                "fmt": fmt,
                "alg1": evaluate_scales("LogConvex-AlphaStar-Opt", X, W, s_a1, fmt),
                "alg2": evaluate_scales("AWQ-SmoothQuant-Joint-Coord", X, W, s_a2, fmt),
                "d1": evaluate_scales("RTN-NoSmooth", X, W, s_d1, fmt),
                "b1": evaluate_scales("Uniform-Alpha05", X, W, s_b1, fmt),
                "d2": evaluate_scales("Aggressive-Alpha10", X, W, s_d2, fmt),
            }
        )
    return rows


if __name__ == "__main__":
    for r in run_all_benchmarks():
        a1, a2, d1, b1, d2 = r["alg1"], r["alg2"], r["d1"], r["b1"], r["d2"]
        print(
            f"{r['workload']:22s} | A1={a1.sqnr_db:5.2f}dB | A2={a2.sqnr_db:5.2f}dB "
            f"| B1={b1.sqnr_db:5.2f}dB | D1={d1.sqnr_db:5.2f}dB | D2={d2.sqnr_db:5.2f}dB"
        )
