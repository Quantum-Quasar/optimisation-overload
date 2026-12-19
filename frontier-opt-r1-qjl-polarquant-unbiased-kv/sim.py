"""Deterministic NumPy implementation of QJL & PolarQuant / Two-Stage TurboQuant.

Compares exact FP64 inner products & scaled dot-product attention against:
  1. naive_1bit_uniform   : Unrotated per-key 1-bit uniform (heavily biased on outliers)
  2. naive_2bit_uniform   : Unrotated per-key 2-bit uniform (biased + scale overhead)
  3. polar_lm_2bit_only   : Hadamard + 2-bit Lloyd-Max WITHOUT QJL residual (MSE-opt, biased)
  4. qjl_1bit             : 1-bit QJL unbiased estimator (14.22x compression at d=128, 0 bias)
  5. turboquant_2bit      : Hadamard + 1-bit Lloyd-Max + 1-bit QJL residual (7.11x, 0 bias)
  6. turboquant_3bit      : Hadamard + 2-bit Lloyd-Max + 1-bit QJL residual (4.92x, 0 bias)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


# Exact 2-bit (4-level) Lloyd-Max quantizer for N(0, 1) (Max 1960)
LM2_THRESHOLDS = np.array([-0.98159883, 0.0, 0.98159883], dtype=np.float64)
LM2_CENTROIDS = np.array([-1.51041761, -0.45278004, 0.45278004, 1.51041761], dtype=np.float64)

# Exact 1-bit (2-level) Lloyd-Max quantizer for N(0, 1): +/- sqrt(2 / pi)
LM1_CENTROID = math.sqrt(2.0 / math.pi)


def fwht_normalized(x: np.ndarray) -> np.ndarray:
    """Fast orthonormal Walsh-Hadamard Transform along the last axis (d must be power of 2)."""
    d = x.shape[-1]
    if d == 0 or (d & (d - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dim, got {d}")
    out = x.astype(np.float64, copy=True)
    h = 1
    while h < d:
        out = out.reshape(*out.shape[:-1], d // (2 * h), 2, h)
        a = out[..., 0, :].copy()
        b = out[..., 1, :].copy()
        out[..., 0, :] = a + b
        out[..., 1, :] = a - b
        out = out.reshape(*x.shape)
        h *= 2
    out /= math.sqrt(float(d))
    return out


def randomized_hadamard(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Apply orthonormal randomized Hadamard rotation R(x) = H * (signs * x)."""
    return fwht_normalized(x * signs)


def _sign_pm1(x: np.ndarray) -> np.ndarray:
    """Strict {-1.0, +1.0} sign function (maps 0.0 -> +1.0)."""
    return np.where(x >= 0.0, 1.0, -1.0)


def quantize_naive_1bit(keys: np.ndarray) -> np.ndarray:
    """Naive unrotated 1-bit uniform quantization using per-key mean(|k|)."""
    scales = np.mean(np.abs(keys), axis=-1, keepdims=True)
    return _sign_pm1(keys) * scales


def quantize_naive_2bit(keys: np.ndarray) -> np.ndarray:
    """Naive unrotated 2-bit asymmetric uniform quantization over [min, max]."""
    k_min = np.min(keys, axis=-1, keepdims=True)
    k_max = np.max(keys, axis=-1, keepdims=True)
    step = np.maximum((k_max - k_min) / 3.0, 1e-12)
    q_idx = np.clip(np.round((keys - k_min) / step), 0.0, 3.0)
    return k_min + q_idx * step


def quantize_lloyd_max_1bit_rotated(k_rot: np.ndarray) -> np.ndarray:
    """1-bit Gaussian-optimal Lloyd-Max on Hadamard-rotated keys (single scalar norm)."""
    d = k_rot.shape[-1]
    norms = np.linalg.norm(k_rot, axis=-1, keepdims=True)
    return _sign_pm1(k_rot) * (LM1_CENTROID * norms / math.sqrt(float(d)))


def quantize_lloyd_max_2bit_rotated(k_rot: np.ndarray) -> np.ndarray:
    """2-bit Gaussian-optimal Lloyd-Max on Hadamard-rotated keys (single scalar norm)."""
    d = k_rot.shape[-1]
    norms = np.linalg.norm(k_rot, axis=-1, keepdims=True)
    scale = np.maximum(norms / math.sqrt(float(d)), 1e-12)
    k_std = k_rot / scale
    idx = np.digitize(k_std, LM2_THRESHOLDS)
    return LM2_CENTROIDS[idx] * scale


def qjl_estimate_dots(
    q: np.ndarray,
    keys: np.ndarray,
    jl_mat: np.ndarray,
    calibrated: bool = True,
    symmetric_1bit_query: bool = False,
) -> np.ndarray:
    """QJL 1-bit inner-product estimator for query q (..., d) and keys (N, d).

    Exact unbiased estimator: sqrt(pi / 2) * (||k||_2 / m) * <S q, sign(S k)>.
    """
    m = jl_mat.shape[0]
    k_norms = np.linalg.norm(keys, axis=-1)  # (N,)
    k_bits = _sign_pm1(keys @ jl_mat.T)  # (N, m) in {-1, +1}
    q_proj = q @ jl_mat.T  # (..., m)
    if symmetric_1bit_query:
        # Graveyard ablation: quantizing q too breaks linearity & creates arcsin bias
        q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
        q_proj = _sign_pm1(q_proj) * (q_norm / math.sqrt(float(m))) * math.sqrt(float(m))
    raw_dots = q_proj @ k_bits.T  # (..., N)
    factor = math.sqrt(math.pi / 2.0) if calibrated else 1.0
    return factor * (raw_dots / float(m)) * k_norms


def turboquant_estimate_dots(
    q: np.ndarray,
    keys: np.ndarray,
    rad_signs: np.ndarray,
    jl_mat: np.ndarray,
    stage1_bits: int = 1,
) -> Tuple[np.ndarray, float]:
    """Two-stage TurboQuant: Hadamard + (1 or 2)-bit Lloyd-Max + 1-bit QJL residual.

    Returns (estimated_dots, residual_energy_ratio = mean(||r||^2 / ||k||^2)).
    """
    q_rot = randomized_hadamard(q, rad_signs)
    k_rot = randomized_hadamard(keys, rad_signs)
    if stage1_bits == 1:
        k_hat = quantize_lloyd_max_1bit_rotated(k_rot)
    elif stage1_bits == 2:
        k_hat = quantize_lloyd_max_2bit_rotated(k_rot)
    else:
        raise ValueError(f"Expected stage1_bits in {{1, 2}}, got {stage1_bits}")

    residual = k_rot - k_hat
    k_e = np.sum(k_rot * k_rot, axis=-1)
    r_e = np.sum(residual * residual, axis=-1)
    res_ratio = float(np.mean(r_e / np.maximum(k_e, 1e-12)))

    stage1_dots = q_rot @ k_hat.T
    stage2_dots = qjl_estimate_dots(q_rot, residual, jl_mat, calibrated=True)
    return stage1_dots + stage2_dots, res_ratio


def _softmax(x: np.ndarray) -> np.ndarray:
    x_shift = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=-1, keepdims=True)


def compression_ratio_vs_fp16(d: int, bits_per_coord: int, metadata_bits: int) -> float:
    return (16.0 * d) / float(d * bits_per_coord + metadata_bits)


@dataclass
class BiasVarianceResult:
    """Monte Carlo verification of zero bias and O(||q||^2 ||k||^2 / d) variance."""

    method: str
    true_dot: float
    mean_est: float
    abs_bias: float
    rel_bias: float
    emp_variance: float
    theory_var_bound: float
    residual_energy_ratio: float


@dataclass
class AttentionEvalResult:
    """End-to-end KV-quantized attention accuracy & memory compression metrics."""

    method: str
    bits_per_coord_eff: float
    compression_vs_fp16: float
    logit_mae: float
    logit_rmse: float
    logit_mean_bias: float
    attn_out_rel_l2: float
    attn_out_cosine: float


def run_monte_carlo_unbiasedness(
    d: int = 128,
    num_trials: int = 1500,
    seed: int = 20261218,
) -> Dict[str, BiasVarianceResult]:
    """Verify E[<q, Q(k)>] = <q, k> and Var <= (pi / 2d) * ||q||^2 ||r||^2 on outlier keys."""
    rng = np.random.default_rng(seed)
    q = rng.normal(0.0, 1.0, size=(d,))
    k = rng.normal(0.0, 1.0, size=(d,))
    # Inject realistic LLM KV-cache channel outliers (10-sigma spikes on 2 channels)
    k[0] = 10.0
    k[1] = -9.5
    q[0] = 1.8
    q[1] = -1.6

    true_dot = float(q @ k)
    qn2 = float(q @ q)
    kn2 = float(k @ k)
    base_bound = (math.pi / (2.0 * d)) * qn2 * kn2

    # Deterministic biased baselines (constant across random projections)
    k_u1 = quantize_naive_1bit(k[None, :])[0]
    k_u2 = quantize_naive_2bit(k[None, :])[0]
    dot_u1 = float(q @ k_u1)
    dot_u2 = float(q @ k_u2)

    qjl_ests = np.zeros(num_trials, dtype=np.float64)
    qjl_uncal = np.zeros(num_trials, dtype=np.float64)
    tq2_ests = np.zeros(num_trials, dtype=np.float64)
    tq3_ests = np.zeros(num_trials, dtype=np.float64)
    lm2_only_ests = np.zeros(num_trials, dtype=np.float64)
    tq2_res_ratios = np.zeros(num_trials, dtype=np.float64)
    tq3_res_ratios = np.zeros(num_trials, dtype=np.float64)

    for t in range(num_trials):
        s_mat = rng.normal(0.0, 1.0, size=(d, d))
        rad = rng.choice([-1.0, 1.0], size=(d,))
        qjl_ests[t] = qjl_estimate_dots(q, k[None, :], s_mat, calibrated=True)[0]
        qjl_uncal[t] = qjl_estimate_dots(q, k[None, :], s_mat, calibrated=False)[0]
        e2, r2 = turboquant_estimate_dots(q, k[None, :], rad, s_mat, stage1_bits=1)
        e3, r3 = turboquant_estimate_dots(q, k[None, :], rad, s_mat, stage1_bits=2)
        tq2_ests[t] = e2[0]
        tq3_ests[t] = e3[0]
        tq2_res_ratios[t] = r2
        tq3_res_ratios[t] = r3
        # PolarQuant 2-bit Lloyd-Max only (no QJL residual)
        q_rot = randomized_hadamard(q, rad)
        k_rot = randomized_hadamard(k[None, :], rad)
        k_lm2 = quantize_lloyd_max_2bit_rotated(k_rot)
        lm2_only_ests[t] = float((q_rot @ k_lm2.T)[0])

    def _pack(name: str, arr: np.ndarray, res_ratio: float) -> BiasVarianceResult:
        mean_v = float(np.mean(arr))
        ab = abs(mean_v - true_dot)
        return BiasVarianceResult(
            method=name,
            true_dot=true_dot,
            mean_est=mean_v,
            abs_bias=ab,
            rel_bias=ab / max(abs(true_dot), 1e-12),
            emp_variance=float(np.var(arr)),
            theory_var_bound=base_bound * res_ratio,
            residual_energy_ratio=res_ratio,
        )

    return {
        "naive_1bit_uniform": _pack("naive_1bit_uniform", np.full(num_trials, dot_u1), 1.0),
        "naive_2bit_uniform": _pack("naive_2bit_uniform", np.full(num_trials, dot_u2), 1.0),
        "polar_lm_2bit_only": _pack("polar_lm_2bit_only", lm2_only_ests, float(np.mean(tq3_res_ratios))),
        "qjl_uncalibrated": _pack("qjl_uncalibrated", qjl_uncal, 1.0),
        "qjl_1bit": _pack("qjl_1bit", qjl_ests, 1.0),
        "turboquant_2bit": _pack("turboquant_2bit", tq2_ests, float(np.mean(tq2_res_ratios))),
        "turboquant_3bit": _pack("turboquant_3bit", tq3_ests, float(np.mean(tq3_res_ratios))),
    }


def run_attention_benchmark(
    seq_len: int = 512,
    num_queries: int = 32,
    d: int = 128,
    seed: int = 20261218,
) -> Dict[str, AttentionEvalResult]:
    """Evaluate attention logits & output accuracy on outlier-heavy LLM KV cache."""
    rng = np.random.default_rng(seed + 7)
    queries = rng.normal(0.0, 1.0, size=(num_queries, d))
    keys = rng.normal(0.0, 1.0, size=(seq_len, d))
    values = rng.normal(0.0, 1.0, size=(seq_len, d))

    # Realistic post-RMSNorm LLM keys with 6-sigma outlier channels (RMS = 1.0)
    keys[:, 0] += rng.normal(0.0, 6.0, size=(seq_len,))
    keys[:, 1] += rng.normal(0.0, 5.5, size=(seq_len,))
    keys = keys / (np.sqrt(np.mean(keys * keys, axis=-1, keepdims=True)) + 1e-12)
    queries[:, 0] *= 1.5
    queries[:, 1] *= 1.5
    queries = queries / (np.sqrt(np.mean(queries * queries, axis=-1, keepdims=True)) + 1e-12)

    scale = 1.0 / math.sqrt(float(d))
    logits_ref = (queries @ keys.T) * scale
    attn_ref = _softmax(logits_ref) @ values

    s_mat = rng.normal(0.0, 1.0, size=(d, d))
    rad = rng.choice([-1.0, 1.0], size=(d,))

    # Build logit estimates for each method
    k_u1 = quantize_naive_1bit(keys)
    k_u2 = quantize_naive_2bit(keys)
    q_rot = randomized_hadamard(queries, rad)
    k_rot = randomized_hadamard(keys, rad)
    k_lm2 = quantize_lloyd_max_2bit_rotated(k_rot)

    logits_map = {
        "naive_1bit_uniform": ((queries @ k_u1.T) * scale, 1, 16),
        "naive_2bit_uniform": ((queries @ k_u2.T) * scale, 2, 32),
        "polar_lm_2bit_only": ((q_rot @ k_lm2.T) * scale, 2, 16),
        "qjl_1bit": (qjl_estimate_dots(queries, keys, s_mat, calibrated=True) * scale, 1, 16),
        "turboquant_2bit": (turboquant_estimate_dots(queries, keys, rad, s_mat, stage1_bits=1)[0] * scale, 2, 32),
        "turboquant_3bit": (turboquant_estimate_dots(queries, keys, rad, s_mat, stage1_bits=2)[0] * scale, 3, 32),
    }

    out: Dict[str, AttentionEvalResult] = {}
    ref_norm = float(np.linalg.norm(attn_ref))
    for name, (logits_est, b_coord, meta_bits) in logits_map.items():
        diff = logits_est - logits_ref
        attn_est = _softmax(logits_est) @ values
        rel_l2 = float(np.linalg.norm(attn_est - attn_ref) / max(ref_norm, 1e-12))
        cos_sim = float(
            np.sum(attn_est * attn_ref)
            / (max(np.linalg.norm(attn_est) * ref_norm, 1e-12))
        )
        eff_bits = (d * b_coord + meta_bits) / float(d)
        comp = compression_ratio_vs_fp16(d, b_coord, meta_bits)
        out[name] = AttentionEvalResult(
            method=name,
            bits_per_coord_eff=eff_bits,
            compression_vs_fp16=comp,
            logit_mae=float(np.mean(np.abs(diff))),
            logit_rmse=float(np.sqrt(np.mean(diff * diff))),
            logit_mean_bias=float(np.mean(diff)),
            attn_out_rel_l2=rel_l2,
            attn_out_cosine=cos_sim,
        )
    return out


def main() -> None:
    print("=== 1. Monte Carlo Unbiasedness & Variance Bound (d=128, 1500 trials, outlier keys) ===")
    mc = run_monte_carlo_unbiasedness()
    print(f"{'Method':<20} | {'True':>7} | {'MeanEst':>7} | {'RelBias':>8} | {'EmpVar':>8} | {'ThBound':>8} | {'ResE%':>6}")
    print("-" * 84)
    for m, r in mc.items():
        print(
            f"{m:<20} | {r.true_dot:7.2f} | {r.mean_est:7.2f} | {100*r.rel_bias:7.2f}% | "
            f"{r.emp_variance:8.2f} | {r.theory_var_bound:8.2f} | {100*r.residual_energy_ratio:5.1f}%"
        )

    print("\n=== 2. KV-Cache Attention Accuracy & Compression (seq=512, d=128, FP16 baseline) ===")
    att = run_attention_benchmark()
    print(f"{'Method':<20} | {'Bits/c':>6} | {'Comp':>6} | {'LogitRMSE':>9} | {'AttnRelL2':>9} | {'AttnCos':>8}")
    print("-" * 74)
    for m, r in att.items():
        print(
            f"{m:<20} | {r.bits_per_coord_eff:6.3f} | {r.compression_vs_fp16:5.2f}x | "
            f"{r.logit_rmse:9.4f} | {r.attn_out_rel_l2:9.4f} | {r.attn_out_cosine:8.5f}"
        )


if __name__ == "__main__":
    main()
