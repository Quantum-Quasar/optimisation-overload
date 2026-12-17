"""
Pathway C: Asymmetric Sub-4-Bit KV Quantization (KIVI vs. Uniform INT2/INT4).

Implements:
1. Uniform Per-Token INT4 (strong baseline)
2. Uniform Per-Token INT2 (naive baseline — fails catastrophically on persistent Key outliers)
3. KIVI-2bit (no sink/residual ablation): per-channel K + per-token V
4. KIVI-2bit (full): per-channel K + per-token V + FP16 sink protection + FP16 residual buffer
5. KIVI-3bit (full): 3-bit asymmetric per-channel K + per-token V + sink + residual
6. KVQuant-style 2-bit: KIVI-2bit + sparse FP16 isolation of top-1% outlier entries

Measures attention logit RMSE/max error, output L2/cosine error, single-needle NIAH,
strict 8-digit sequential passkey exact-match survival, and exact HBM compression ratio.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

from .harness import StressContext, cosine_sim, exact_attention, rel_l2_error


@dataclass
class QuantResult:
    method: str
    seq_len: int
    bits: int
    group_size: int
    compression_ratio: float
    hbm_capacity_saved_pct: float
    local_logit_rmse: float
    local_rel_l2: float
    niah_logit_rmse: float
    niah_rel_l2: float
    niah_cosine: float
    passkey_digit_acc: float
    passkey_exact_match: bool


def _asymmetric_quant_dequant(x: np.ndarray, bits: int, axis: int) -> np.ndarray:
    """Exact asymmetric min-max affine quantization and dequantization along `axis`."""
    qmax = float((1 << bits) - 1)
    mn = np.min(x, axis=axis, keepdims=True)
    mx = np.max(x, axis=axis, keepdims=True)
    scale = (mx - mn) / qmax
    safe_scale = np.where(scale > 1e-12, scale, 1.0)
    q = np.round((x - mn) / safe_scale)
    q = np.clip(q, 0.0, qmax)
    return (q * safe_scale + mn).astype(np.float32)


def quantize_per_token(X: np.ndarray, bits: int, group_size: int = 64) -> np.ndarray:
    """Quantize X (N, d) per-token in groups of `group_size` along head_dim."""
    N, d = X.shape
    g = min(group_size, d)
    assert d % g == 0, f"head_dim {d} must be divisible by group_size {g}"
    reshaped = X.reshape(N, d // g, g)
    deq = _asymmetric_quant_dequant(reshaped, bits=bits, axis=-1)
    return deq.reshape(N, d)


def quantize_per_channel(X: np.ndarray, bits: int, group_size: int = 64) -> np.ndarray:
    """Quantize X (N, d) per-channel in groups of `group_size` along token axis."""
    N, d = X.shape
    out = np.empty_like(X, dtype=np.float32)
    for s in range(0, N, group_size):
        e = min(N, s + group_size)
        out[s:e] = _asymmetric_quant_dequant(X[s:e], bits=bits, axis=0)
    return out


def quantize_kv_scheme(
    K: np.ndarray,
    V: np.ndarray,
    scheme: str,
    bits: int = 2,
    group_size: int = 64,
    n_sink: int = 4,
    residual_len: int = 128,
    outlier_frac: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Apply a KV quantization scheme and return (K_hat, V_hat, compression_ratio).

    Supported schemes:
      - "uniform_per_token": per-token K & per-token V (no sink/residual)
      - "kivi_no_protect": per-channel K & per-token V (no sink/residual)
      - "kivi_full": per-channel K & per-token V + FP16 sink + FP16 residual
      - "kvquant_sparse": kivi_full + sparse FP16 isolation of top `outlier_frac` entries in K & V
    """
    N, d = K.shape
    full_bytes = 2 * N * d * 2  # FP16 K & V

    if scheme == "uniform_per_token":
        K_hat = quantize_per_token(K, bits=bits, group_size=group_size)
        V_hat = quantize_per_token(V, bits=bits, group_size=group_size)
        # Payload + FP16 (scale, min) per group along head_dim
        n_groups_d = (d + min(group_size, d) - 1) // min(group_size, d)
        payload = 2 * N * d * (bits / 8.0)
        meta = 2 * N * n_groups_d * 4.0
        total_bytes = payload + meta
        return K_hat, V_hat, full_bytes / total_bytes

    if scheme == "kivi_no_protect":
        K_hat = quantize_per_channel(K, bits=bits, group_size=group_size)
        V_hat = quantize_per_token(V, bits=bits, group_size=group_size)
        n_groups_seq = (N + group_size - 1) // group_size
        n_groups_d = (d + min(group_size, d) - 1) // min(group_size, d)
        payload = 2 * N * d * (bits / 8.0)
        meta_k = n_groups_seq * d * 4.0
        meta_v = N * n_groups_d * 4.0
        total_bytes = payload + meta_k + meta_v
        return K_hat, V_hat, full_bytes / total_bytes

    # Protected middle range: [n_sink, N - residual_len)
    mid_start = min(n_sink, N)
    mid_end = max(mid_start, N - residual_len)
    n_mid = mid_end - mid_start
    n_fp16 = N - n_mid

    K_hat = K.copy()
    V_hat = V.copy()

    if n_mid > 0:
        K_mid = K[mid_start:mid_end]
        V_mid = V[mid_start:mid_end]

        if scheme == "kivi_full":
            K_hat[mid_start:mid_end] = quantize_per_channel(K_mid, bits=bits, group_size=group_size)
            V_hat[mid_start:mid_end] = quantize_per_token(V_mid, bits=bits, group_size=group_size)
            sparse_bytes = 0.0
        elif scheme == "kvquant_sparse":
            # Dense-and-sparse: isolate top `outlier_frac` magnitude entries per tensor in FP16
            # and quantize the remaining dense entries via KIVI
            def _dense_sparse(X: np.ndarray, per_channel: bool) -> np.ndarray:
                # Center per-channel for K to isolate true token-level outlier spikes
                center = np.median(X, axis=0, keepdims=True) if per_channel else 0.0
                dev = np.abs(X - center)
                thresh = np.quantile(dev, 1.0 - outlier_frac)
                mask = dev >= thresh
                # Replace masked entries with median/0 before quantizing so they don't blow up scale
                X_clean = np.where(mask, center, X)
                X_q = (
                    quantize_per_channel(X_clean, bits=bits, group_size=group_size)
                    if per_channel
                    else quantize_per_token(X_clean, bits=bits, group_size=group_size)
                )
                return np.where(mask, X, X_q)

            K_hat[mid_start:mid_end] = _dense_sparse(K_mid, per_channel=True)
            V_hat[mid_start:mid_end] = _dense_sparse(V_mid, per_channel=False)
            # Sparse CSR/COO storage: ~4 bytes per isolated element (2B FP16 value + 2B col/idx)
            sparse_bytes = 2 * (n_mid * d * outlier_frac) * 4.0
        else:
            raise ValueError(f"Unknown quantization scheme: {scheme}")

        n_groups_seq = (n_mid + group_size - 1) // group_size
        n_groups_d = (d + min(group_size, d) - 1) // min(group_size, d)
        payload = 2 * n_mid * d * (bits / 8.0)
        meta_k = n_groups_seq * d * 4.0
        meta_v = n_mid * n_groups_d * 4.0
        fp16_bytes = 2 * n_fp16 * d * 2.0
        total_bytes = payload + meta_k + meta_v + fp16_bytes + sparse_bytes
    else:
        total_bytes = float(full_bytes)

    return K_hat, V_hat, full_bytes / total_bytes


def evaluate_passkey_accuracy(
    ctx: StressContext,
    K_hat: np.ndarray,
    V_hat: np.ndarray,
) -> Tuple[float, bool]:
    """
    Evaluate multi-digit exact passkey copying:
    For each passkey digit query, decode nearest digit prototype in `digit_codebook`.
    Returns (per_digit_accuracy, all_digits_exact_match).
    """
    correct = 0
    total = len(ctx.passkey_true_digits)
    for i in range(total):
        q = ctx.passkey_queries[i]
        out, _, _ = exact_attention(q, K_hat, V_hat)
        # Cosine similarity against 10 orthogonal digit value prototypes
        sims = ctx.digit_codebook @ out
        pred_digit = int(np.argmax(sims))
        if pred_digit == int(ctx.passkey_true_digits[i]):
            correct += 1
    acc = correct / max(total, 1)
    return acc, (correct == total)


def evaluate_quantization_suite(
    ctx: StressContext,
    group_size: int = 64,
    residual_len: int = 128,
) -> Dict[str, QuantResult]:
    """Benchmark Uniform INT4, Uniform INT2, KIVI-2bit (ablation & full), KIVI-3bit, and KVQuant-2bit."""
    N = ctx.K.shape[0]
    exact_local_out, _, exact_local_logits = exact_attention(ctx.q_local, ctx.K, ctx.V)
    exact_niah_out, _, exact_niah_logits = exact_attention(ctx.q_niah, ctx.K, ctx.V)

    configs = [
        ("Uniform-INT4 (per-token)", "uniform_per_token", 4),
        ("Uniform-INT2 (per-token)", "uniform_per_token", 2),
        ("KIVI-2bit (no sink/res)", "kivi_no_protect", 2),
        ("KIVI-2bit (full)", "kivi_full", 2),
        ("KIVI-3bit (full)", "kivi_full", 3),
        ("KVQuant-2bit (1% sparse)", "kvquant_sparse", 2),
    ]

    results: Dict[str, QuantResult] = {}
    for label, scheme, bits in configs:
        K_hat, V_hat, comp_ratio = quantize_kv_scheme(
            ctx.K,
            ctx.V,
            scheme=scheme,
            bits=bits,
            group_size=group_size,
            n_sink=ctx.config.n_sink,
            residual_len=residual_len,
        )
        loc_out, _, loc_logits = exact_attention(ctx.q_local, K_hat, V_hat)
        niah_out, _, niah_logits = exact_attention(ctx.q_niah, K_hat, V_hat)

        loc_rmse = float(np.sqrt(np.mean((loc_logits - exact_local_logits) ** 2)))
        niah_rmse = float(np.sqrt(np.mean((niah_logits - exact_niah_logits) ** 2)))
        digit_acc, exact_match = evaluate_passkey_accuracy(ctx, K_hat, V_hat)

        results[label] = QuantResult(
            method=label,
            seq_len=N,
            bits=bits,
            group_size=group_size,
            compression_ratio=comp_ratio,
            hbm_capacity_saved_pct=100.0 * (1.0 - 1.0 / comp_ratio),
            local_logit_rmse=loc_rmse,
            local_rel_l2=rel_l2_error(loc_out, exact_local_out),
            niah_logit_rmse=niah_rmse,
            niah_rel_l2=rel_l2_error(niah_out, exact_niah_out),
            niah_cosine=cosine_sim(niah_out, exact_niah_out),
            passkey_digit_acc=digit_acc,
            passkey_exact_match=exact_match,
        )

    return results
