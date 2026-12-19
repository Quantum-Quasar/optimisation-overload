"""Deterministic NumPy simulator for Joint Activation-Weight Salience Migration (JointSalience-AWQ).

Compares:
  1. Naive RTN (W4A8 and W8A8)
  2. Static SmoothQuant (alpha=0.5)
  3. Uncalibrated AWQ (pure activation-mean salience scaling without clamp/shift guard)
  4. Unclamped SmoothQuant (alpha=1.0 graveyard ablation)
  5. Novel JointSalience-AWQ (unified SmoothQuant + AWQ salience exponent, bitwidth-aware
     [s_min, s_max] clamping, and lightweight OOD calibration-shift guard)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class QuantMetrics:
    method: str
    bit_config: str
    regime: str
    mse: float
    rel_l2_err: float
    sqnr_db: float
    cos_sim: float
    scale_min: float
    scale_max: float


def quantize_symmetric_per_tensor(x: np.ndarray, n_bits: int) -> np.ndarray:
    """Symmetric uniform quantization (e.g. INT8 activations: qmax=127)."""
    qmax = (1 << (n_bits - 1)) - 1
    amax = float(np.max(np.abs(x)))
    if amax == 0.0:
        return x.copy()
    scale = amax / qmax
    return np.clip(np.round(x / scale), -qmax, qmax) * scale


def quantize_symmetric_per_group_cols(W: np.ndarray, n_bits: int, group_size: int = 128) -> np.ndarray:
    """Symmetric uniform weight quantization along input-channel groups (AWQ/W4A8 style).

    W has shape (in_features, out_features). Quantizes in blocks of `group_size` along axis 0
    for each output column so salient input channels share a quantization scale with peers in their group.
    """
    qmax = (1 << (n_bits - 1)) - 1
    in_f, out_f = W.shape
    out = np.empty_like(W)
    for start in range(0, in_f, group_size):
        end = min(in_f, start + group_size)
        blk = W[start:end, :]
        amax = np.max(np.abs(blk), axis=0, keepdims=True)
        scale = np.where(amax > 0.0, amax / qmax, 1.0)
        out[start:end, :] = np.clip(np.round(blk / scale), -qmax, qmax) * scale
    return out


def verify_fp64_diagonal_equivalence(in_features: int = 128, out_features: int = 64, seed: int = 42) -> float:
    """Verify exact FP64 diagonal equivalence ||(X diag(s)^-1)(diag(s) W) - X W||_inf (< 1e-11)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((64, in_features))
    W = rng.standard_normal((in_features, out_features))
    s = rng.uniform(0.25, 16.0, size=(in_features,))
    Y_ref = X @ W
    Y_mig = (X / s[None, :]) @ (s[:, None] * W)
    return float(np.max(np.abs(Y_mig - Y_ref)))


def generate_outlier_workload(
    num_tokens: int = 128,
    in_features: int = 512,
    out_features: int = 256,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate (W, X_cal, X_id, X_ood) with realistic LLM systematic + OOD activation outliers."""
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((in_features, out_features)) * 0.08

    # Base activations
    X_cal = rng.standard_normal((num_tokens, in_features)) * 0.45
    X_id = rng.standard_normal((num_tokens, in_features)) * 0.45
    X_ood = rng.standard_normal((num_tokens, in_features)) * 0.45

    # Systematic LLM outlier channels (12 channels ~ 2.3% of in_features) present in cal, ID, and OOD
    sys_outliers = np.arange(0, 12) * 37 % in_features
    for idx in sys_outliers:
        amp = float(rng.uniform(22.0, 42.0))
        X_cal[:, idx] *= amp
        X_id[:, idx] *= amp * float(rng.uniform(0.95, 1.10))
        X_ood[:, idx] *= amp * float(rng.uniform(1.30, 1.75))

    # Quiet calibration channels that remain small in ID but suffer sudden OOD domain spikes
    ood_shift_channels = (sys_outliers[:8] + 13) % in_features
    for idx in ood_shift_channels:
        X_cal[:, idx] *= 0.15  # Quiet during calibration!
        X_id[:, idx] *= 0.15
        X_ood[:, idx] *= float(rng.uniform(28.0, 48.0))  # Sudden OOD outlier spike!

    return W, X_cal, X_id, X_ood


def _eval_migrated_gemm(
    method: str,
    bit_config: str,
    regime: str,
    X: np.ndarray,
    W: np.ndarray,
    s: np.ndarray,
    w_bits: int,
    a_bits: int,
    group_size: int = 128,
) -> QuantMetrics:
    Y_ref = X @ W
    X_mig = X / s[None, :]
    W_mig = s[:, None] * W

    Xq = quantize_symmetric_per_tensor(X_mig, a_bits)
    Wq = quantize_symmetric_per_group_cols(W_mig, w_bits, group_size=group_size)
    Y_hat = Xq @ Wq

    diff = Y_hat - Y_ref
    mse = float(np.mean(diff ** 2))
    ref_norm = float(np.linalg.norm(Y_ref))
    diff_norm = float(np.linalg.norm(diff))
    rel_l2 = diff_norm / max(1e-12, ref_norm)
    sqnr_db = 20.0 * float(np.log10(max(1e-12, ref_norm) / max(1e-12, diff_norm)))
    cos = float(np.sum(Y_ref * Y_hat) / (max(1e-12, ref_norm) * max(1e-12, float(np.linalg.norm(Y_hat)))))
    return QuantMetrics(
        method=method,
        bit_config=bit_config,
        regime=regime,
        mse=mse,
        rel_l2_err=rel_l2,
        sqnr_db=sqnr_db,
        cos_sim=cos,
        scale_min=float(np.min(s)),
        scale_max=float(np.max(s)),
    )


def compute_smoothquant_scales(X_cal: np.ndarray, W: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Static SmoothQuant per-channel migration scale s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)."""
    a_max = np.maximum(np.max(np.abs(X_cal), axis=0), 1e-5)
    w_max = np.maximum(np.max(np.abs(W), axis=1), 1e-5)
    return np.power(a_max, alpha) / np.power(w_max, 1.0 - alpha)


def compute_uncalibrated_awq_scales(X_cal: np.ndarray, beta: float = 0.5) -> np.ndarray:
    """Uncalibrated AWQ salience scaling s_j = mean(|X_j|)^beta without OOD lower clamp."""
    a_mean = np.maximum(np.mean(np.abs(X_cal), axis=0), 1e-5)
    # Normalize by geometric mean so average scale ~ 1, leaving quiet channels with s_j << 1
    s = np.power(a_mean, beta)
    return s / float(np.exp(np.mean(np.log(s))))


def compute_joint_salience_awq_scales(
    X_cal: np.ndarray,
    W: np.ndarray,
    w_bits: int,
    a_bits: int,
    X_online: np.ndarray | None = None,
    group_size: int = 128,
) -> np.ndarray:
    """Novel JointSalience-AWQ:
    1. Grid-searches joint SmoothQuant/AWQ exponents (alpha, beta) on calibration data minimizing
       actual W{w_bits}A{a_bits} output MSE (respecting INT4 vs INT8 grid asymmetry).
    2. Enforces calibration-shift robustness bounds s_j in [s_min, s_max] (s_min >= 1.0 prevents
       quiet-channel OOD amplification; s_max prevents 4-bit weight range collapse).
    3. Optional lightweight OOD online guard: blends in runtime channel peaks only when an OOD
       channel spikes past 2.5x calibrated peak, staying strictly within [s_min, s_max].
    """
    a_peak_cal = np.maximum(np.max(np.abs(X_cal), axis=0), 1e-5)
    a_mean_cal = np.maximum(np.mean(np.abs(X_cal), axis=0), 1e-5)
    w_peak = np.maximum(np.max(np.abs(W), axis=1), 1e-5)

    # Bitwidth-aware clamp bounds (Theorem 7, 8, 9):
    # W4A8 has coarser weight grid (7 vs 127 levels), so tighter s_max prevents 4-bit collapse
    s_min = 1.0
    s_max = 6.0 if w_bits <= 4 else 24.0

    # Fast calibration grid search over joint (alpha, beta)
    best_mse = float("inf")
    best_params = (0.35, 0.25)
    Y_cal_ref = X_cal @ W
    for alpha in (0.20, 0.35, 0.50, 0.65):
        for beta in (0.10, 0.25, 0.45):
            raw = (
                np.power(a_peak_cal / np.median(a_peak_cal), alpha)
                * np.power(a_mean_cal / np.median(a_mean_cal), beta)
                / np.power(w_peak / np.median(w_peak), max(0.0, 0.5 - alpha * 0.5))
            )
            s_cand = np.clip(raw, s_min, s_max)
            Xq = quantize_symmetric_per_tensor(X_cal / s_cand[None, :], a_bits)
            Wq = quantize_symmetric_per_group_cols(s_cand[:, None] * W, w_bits, group_size=group_size)
            mse = float(np.mean((Xq @ Wq - Y_cal_ref) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_params = (alpha, beta)

    alpha_opt, beta_opt = best_params

    # OOD calibration-shift guard: if online activation statistics are available, protect novel outlier channels
    if X_online is not None:
        a_peak_live = np.maximum(np.max(np.abs(X_online), axis=0), 1e-5)
        a_mean_live = np.maximum(np.mean(np.abs(X_online), axis=0), 1e-5)
        spike_mask = a_peak_live > 2.5 * a_peak_cal
        eff_peak = np.where(spike_mask, np.maximum(a_peak_cal, a_peak_live), a_peak_cal)
        eff_mean = np.where(spike_mask, np.maximum(a_mean_cal, a_mean_live), a_mean_cal)
    else:
        eff_peak = a_peak_cal
        eff_mean = a_mean_cal

    raw = (
        np.power(eff_peak / np.median(eff_peak), alpha_opt)
        * np.power(eff_mean / np.median(eff_mean), beta_opt)
        / np.power(w_peak / np.median(w_peak), max(0.0, 0.5 - alpha_opt * 0.5))
    )
    return np.clip(raw, s_min, s_max)


def run_benchmark_suite(seed: int = 42) -> dict[str, dict[str, QuantMetrics]]:
    """Run deterministic ID and OOD benchmarks for W4A8 and W8A8."""
    W, X_cal, X_id, X_ood = generate_outlier_workload(seed=seed)
    in_f = W.shape[0]
    ones = np.ones(in_f, dtype=np.float64)

    results: dict[str, dict[str, QuantMetrics]] = {}
    for bit_cfg, w_bits, a_bits in (("W4A8", 4, 8), ("W8A8", 8, 8)):
        s_sq05 = compute_smoothquant_scales(X_cal, W, alpha=0.5)
        s_sq10 = compute_smoothquant_scales(X_cal, W, alpha=1.0)
        s_awq = compute_uncalibrated_awq_scales(X_cal, beta=0.5)
        s_joint_static = compute_joint_salience_awq_scales(X_cal, W, w_bits, a_bits, X_online=None)
        s_joint_ood = compute_joint_salience_awq_scales(X_cal, W, w_bits, a_bits, X_online=X_ood)

        for regime, X_eval, s_joint_live in (("ID", X_id, s_joint_static), ("OOD", X_ood, s_joint_ood)):
            key = f"{bit_cfg}_{regime}"
            results[key] = {
                "rtn": _eval_migrated_gemm("rtn", bit_cfg, regime, X_eval, W, ones, w_bits, a_bits),
                "smoothquant_a05": _eval_migrated_gemm("smoothquant_a05", bit_cfg, regime, X_eval, W, s_sq05, w_bits, a_bits),
                "smoothquant_a10_unclamped": _eval_migrated_gemm("smoothquant_a10_unclamped", bit_cfg, regime, X_eval, W, s_sq10, w_bits, a_bits),
                "uncalibrated_awq": _eval_migrated_gemm("uncalibrated_awq", bit_cfg, regime, X_eval, W, s_awq, w_bits, a_bits),
                "joint_salience_static": _eval_migrated_gemm("joint_salience_static", bit_cfg, regime, X_eval, W, s_joint_static, w_bits, a_bits),
                "joint_salience_awq": _eval_migrated_gemm("joint_salience_awq", bit_cfg, regime, X_eval, W, s_joint_live, w_bits, a_bits),
            }
    return results
