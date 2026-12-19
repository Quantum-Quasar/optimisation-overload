"""Deterministic NumPy simulator for `AsymKIVI-INT2` vs Per-Token INT2, Sym INT2, Sym INT4, and FP16 KV.

Models realistic Transformer KV-cache distributions (matching KIVI / Llama-3 empirical findings):
  - Keys (`K`): Persistent channel-wise outliers (~6% of head channels carry large nonzero bias
    mu in [+/-6, +/-12] and scale ~1.8, while normal channels have zero-mean std ~0.6).
  - Values (`V`): Smooth per-token distributions (no persistent channel outliers, mild token-wise
    magnitude variation).
  - Queries (`Q`): Realistic query vectors attending across the full context plus elevated
    attention mass on the recent residual window (`R = 128` tokens).

Evaluates:
  1. Exact memory footprint & compression ratio across `4K, 16K, 32K, 64K, 128K` contexts.
  2. Numerical attention fidelity (logit MAE, logit max error, output cosine similarity,
     output relative L2 error, attention-weight TVD) on concrete `softmax(Q K^T / sqrt(d)) V`.
  3. Graveyard ablations: Per-Token Key INT2, Symmetric INT2, Zero Residual Buffer (`R = 0`),
     and Tiny Group Size (`g = 4`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import numpy as np


@dataclass(frozen=True)
class MethodMetrics:
    """Quantitative accuracy and compression metrics for one KV quantization scheme."""

    method_name: str
    bits_per_elem_eff_4k: float
    bits_per_elem_eff_128k: float
    compression_ratio_4k: float
    compression_ratio_128k: float
    logit_mae: float
    logit_max_err: float
    attn_output_cos_sim: float
    attn_output_rel_l2: float
    attn_weight_tvd: float


def compute_effective_bits_and_compression(
    seq_len: int,
    payload_bits: int,
    meta_bits_per_group: int,
    group_size: int,
    residual_len: int,
) -> tuple[float, float]:
    """Exact effective bits/element and compression ratio vs FP16 (16.0 bits/elem)."""
    if seq_len <= 0:
        raise ValueError("seq_len must be > 0")
    res = min(residual_len, seq_len)
    quant_len = seq_len - res
    quant_bits_per_elem = float(payload_bits) + (float(meta_bits_per_group) / float(group_size))
    eff_bits = (quant_len * quant_bits_per_elem + res * 16.0) / float(seq_len)
    return eff_bits, 16.0 / eff_bits


def _quantize_asymmetric_grouped(x: np.ndarray, bits: int, group_size: int, axis: int) -> np.ndarray:
    """Asymmetric min-max grouped quantization + dequantization along `axis`."""
    qmax = float((1 << bits) - 1)
    arr = np.moveaxis(x, axis, -1)
    orig_shape = arr.shape
    dim = orig_shape[-1]
    assert dim % group_size == 0, f"Dimension {dim} must be divisible by group_size {group_size}"
    grouped = arr.reshape(*orig_shape[:-1], dim // group_size, group_size)

    x_min = np.min(grouped, axis=-1, keepdims=True)
    x_max = np.max(grouped, axis=-1, keepdims=True)
    scale = np.maximum((x_max - x_min) / qmax, 1e-8)
    q = np.clip(np.round((grouped - x_min) / scale), 0.0, qmax)
    deq = q * scale + x_min
    return np.moveaxis(deq.reshape(orig_shape), -1, axis)


def _quantize_symmetric_grouped(x: np.ndarray, bits: int, group_size: int, axis: int) -> np.ndarray:
    """Symmetric absmax grouped quantization + dequantization along `axis`."""
    # For b-bit symmetric quantization over [-a, +a] with 2^b levels (qmax_half = (2^b - 1)/2)
    q_levels = float((1 << bits) - 1)
    half_q = q_levels / 2.0  # e.g., 1.5 for INT2 ({-1.5, -0.5, +0.5, +1.5}), 7.5 for INT4
    arr = np.moveaxis(x, axis, -1)
    orig_shape = arr.shape
    dim = orig_shape[-1]
    assert dim % group_size == 0, f"Dimension {dim} must be divisible by group_size {group_size}"
    grouped = arr.reshape(*orig_shape[:-1], dim // group_size, group_size)

    absmax = np.maximum(np.max(np.abs(grouped), axis=-1, keepdims=True), 1e-8)
    scale = absmax / half_q
    # Map to symmetric grid {-half_q, ..., +half_q}
    q_shifted = np.clip(np.round((grouped + absmax) / scale), 0.0, q_levels)
    deq = q_shifted * scale - absmax
    return np.moveaxis(deq.reshape(orig_shape), -1, axis)


def generate_realistic_kv_head(
    seq_len: int = 4096,
    head_dim: int = 128,
    num_queries: int = 32,
    outlier_fraction: float = 0.0625,  # 8 outlier channels out of 128
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic (Q, K, V) tensors with persistent Key channel outliers."""
    rng = np.random.default_rng(seed)

    # Keys: normal channels ~ N(0, 0.55), persistent outlier channels have large nonzero bias
    K = rng.normal(0.0, 0.55, size=(seq_len, head_dim)).astype(np.float64)
    n_out = max(1, int(round(head_dim * outlier_fraction)))
    outlier_ch = rng.choice(head_dim, size=n_out, replace=False)
    for ch in outlier_ch:
        sign = 1.0 if rng.random() < 0.5 else -1.0
        bias = sign * float(rng.uniform(7.0, 12.0))
        K[:, ch] = bias + rng.normal(0.0, 0.9, size=seq_len)

    # Values: smooth per-token distributions with mild token-level scale variation
    tok_scales = rng.uniform(0.7, 1.3, size=(seq_len, 1))
    V = (rng.normal(0.0, 0.65, size=(seq_len, head_dim)) * tok_scales).astype(np.float64)

    # Queries: moderate correlation with recent tokens & outlier channels (realistic decoding)
    Q = rng.normal(0.0, 0.6, size=(num_queries, head_dim)).astype(np.float64)
    # Mix a small component of recent keys so attention focuses naturally on sinks + recent window
    recent_anchor = np.mean(K[-128:], axis=0, keepdims=True)
    Q = 0.85 * Q + 0.15 * (recent_anchor / (np.linalg.norm(recent_anchor) + 1e-8) * math.sqrt(head_dim))

    return Q, K, V


def _softmax(x: np.ndarray) -> np.ndarray:
    x_shift = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=-1, keepdims=True)


def _eval_attention_fidelity(
    Q: np.ndarray,
    K_ref: np.ndarray,
    V_ref: np.ndarray,
    K_hat: np.ndarray,
    V_hat: np.ndarray,
) -> dict[str, float]:
    inv_sqrt_d = 1.0 / math.sqrt(float(Q.shape[-1]))
    logits_ref = (Q @ K_ref.T) * inv_sqrt_d
    logits_hat = (Q @ K_hat.T) * inv_sqrt_d

    w_ref = _softmax(logits_ref)
    w_hat = _softmax(logits_hat)

    out_ref = w_ref @ V_ref
    out_hat = w_hat @ V_hat

    logit_diff = np.abs(logits_ref - logits_hat)
    logit_mae = float(np.mean(logit_diff))
    logit_max = float(np.max(logit_diff))

    # Mean cosine similarity across queries
    dot = np.sum(out_ref * out_hat, axis=-1)
    norms = np.linalg.norm(out_ref, axis=-1) * np.linalg.norm(out_hat, axis=-1) + 1e-12
    cos_sim = float(np.mean(dot / norms))

    rel_l2 = float(
        np.linalg.norm(out_ref - out_hat) / (np.linalg.norm(out_ref) + 1e-12)
    )
    tvd = float(0.5 * np.mean(np.sum(np.abs(w_ref - w_hat), axis=-1)))
    return {
        "logit_mae": logit_mae,
        "logit_max_err": logit_max,
        "attn_output_cos_sim": cos_sim,
        "attn_output_rel_l2": rel_l2,
        "attn_weight_tvd": tvd,
    }


def apply_kv_quant(
    K: np.ndarray,
    V: np.ndarray,
    scheme: str,
    group_size: int = 64,
    residual_len: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply specified KV quantization scheme, preserving the last `residual_len` tokens in FP16."""
    seq_len = K.shape[0]
    res = min(residual_len, seq_len)
    q_len = seq_len - res

    if scheme == "fp16" or q_len == 0:
        return K.copy(), V.copy()

    K_pre, K_res = K[:q_len], K[q_len:]
    V_pre, V_res = V[:q_len], V[q_len:]

    if scheme == "asym_kivi_int2":
        # Per-channel (along sequence axis=0) asymmetric INT2 Keys + per-token (axis=1) asymmetric INT2 Values
        K_q = _quantize_asymmetric_grouped(K_pre, bits=2, group_size=group_size, axis=0)
        V_q = _quantize_asymmetric_grouped(V_pre, bits=2, group_size=group_size, axis=1)
    elif scheme == "pertoken_key_int2":
        # Naive per-token (axis=1) asymmetric INT2 Keys + per-token INT2 Values (Graveyard G1)
        K_q = _quantize_asymmetric_grouped(K_pre, bits=2, group_size=group_size, axis=1)
        V_q = _quantize_asymmetric_grouped(V_pre, bits=2, group_size=group_size, axis=1)
    elif scheme == "sym_int2":
        # Symmetric per-channel INT2 Keys + symmetric per-token INT2 Values (Graveyard G2)
        K_q = _quantize_symmetric_grouped(K_pre, bits=2, group_size=group_size, axis=0)
        V_q = _quantize_symmetric_grouped(V_pre, bits=2, group_size=group_size, axis=1)
    elif scheme == "sym_int4":
        # Symmetric per-token INT4 baseline
        K_q = _quantize_symmetric_grouped(K_pre, bits=4, group_size=group_size, axis=1)
        V_q = _quantize_symmetric_grouped(V_pre, bits=4, group_size=group_size, axis=1)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    if res > 0:
        return np.vstack([K_q, K_res]), np.vstack([V_q, V_res])
    return K_q, V_q


def run_simulation(seed: int = 42) -> dict:
    """Run complete deterministic comparison across 4K-128K contexts and graveyard ablations."""
    Q, K, V = generate_realistic_kv_head(seq_len=4096, head_dim=128, num_queries=32, seed=seed)

    # 1. Context-length compression table (4K .. 128K)
    context_lengths = [4096, 16384, 32768, 65536, 131072]
    compression_table: dict[str, dict[str, float]] = {}
    for L in context_lengths:
        b_kivi, r_kivi = compute_effective_bits_and_compression(L, 2, 32, 64, 128)
        b_int4, r_int4 = compute_effective_bits_and_compression(L, 4, 16, 64, 128)
        b_g4, r_g4 = compute_effective_bits_and_compression(L, 2, 32, 4, 128)
        compression_table[f"{L // 1024}K"] = {
            "asym_kivi_int2_bits": round(b_kivi, 4),
            "asym_kivi_int2_ratio": round(r_kivi, 4),
            "sym_int4_bits": round(b_int4, 4),
            "sym_int4_ratio": round(r_int4, 4),
            "tiny_group_g4_bits": round(b_g4, 4),
            "tiny_group_g4_ratio": round(r_g4, 4),
        }

    # 2. Core method comparison (evaluated on 4K concrete attention tensors + 4K/128K compression)
    configs = [
        ("FP16-KV", "fp16", 16, 0, 64, 128),
        ("Sym-INT4-KV", "sym_int4", 4, 16, 64, 128),
        ("PerToken-Key-INT2", "pertoken_key_int2", 2, 32, 64, 128),
        ("Sym-INT2-KV", "sym_int2", 2, 16, 64, 128),
        ("AsymKIVI-INT2", "asym_kivi_int2", 2, 32, 64, 128),
    ]
    methods: list[dict] = []
    for name, scheme, pbits, mbits, g, r in configs:
        K_hat, V_hat = apply_kv_quant(K, V, scheme=scheme, group_size=g, residual_len=r)
        fid = _eval_attention_fidelity(Q, K, V, K_hat, V_hat)
        b4, r4 = compute_effective_bits_and_compression(4096, pbits, mbits, g, r)
        b128, r128 = compute_effective_bits_and_compression(131072, pbits, mbits, g, r)
        methods.append(
            asdict(
                MethodMetrics(
                    method_name=name,
                    bits_per_elem_eff_4k=round(b4, 4),
                    bits_per_elem_eff_128k=round(b128, 4),
                    compression_ratio_4k=round(r4, 4),
                    compression_ratio_128k=round(r128, 4),
                    logit_mae=fid["logit_mae"],
                    logit_max_err=fid["logit_max_err"],
                    attn_output_cos_sim=fid["attn_output_cos_sim"],
                    attn_output_rel_l2=fid["attn_output_rel_l2"],
                    attn_weight_tvd=fid["attn_weight_tvd"],
                )
            )
        )

    # 3. Graveyard ablation G3: Zero residual buffer (R = 0) vs R = 128
    K_r0, V_r0 = apply_kv_quant(K, V, scheme="asym_kivi_int2", group_size=64, residual_len=0)
    fid_r0 = _eval_attention_fidelity(Q, K, V, K_r0, V_r0)
    kivi_row = next(m for m in methods if m["method_name"] == "AsymKIVI-INT2")
    pt_row = next(m for m in methods if m["method_name"] == "PerToken-Key-INT2")
    sym2_row = next(m for m in methods if m["method_name"] == "Sym-INT2-KV")

    # 4. Graveyard ablation G4: Tiny group size g = 4 metadata bloat
    b_g4_128k, r_g4_128k = compute_effective_bits_and_compression(131072, 2, 32, 4, 128)

    return {
        "compression_scaling": compression_table,
        "methods": methods,
        "graveyard_probes": {
            "G1_pertoken_key_int2": {
                "pertoken_logit_mae": pt_row["logit_mae"],
                "kivi_logit_mae": kivi_row["logit_mae"],
                "mae_inflation_vs_kivi": pt_row["logit_mae"] / max(kivi_row["logit_mae"], 1e-12),
                "pertoken_cos_sim": pt_row["attn_output_cos_sim"],
                "kivi_cos_sim": kivi_row["attn_output_cos_sim"],
                "pertoken_tvd": pt_row["attn_weight_tvd"],
                "kivi_tvd": kivi_row["attn_weight_tvd"],
            },
            "G2_symmetric_int2": {
                "sym2_logit_mae": sym2_row["logit_mae"],
                "kivi_logit_mae": kivi_row["logit_mae"],
                "mae_inflation_vs_kivi": sym2_row["logit_mae"] / max(kivi_row["logit_mae"], 1e-12),
                "sym2_cos_sim": sym2_row["attn_output_cos_sim"],
                "kivi_cos_sim": kivi_row["attn_output_cos_sim"],
            },
            "G3_zero_residual_buffer": {
                "r0_logit_mae": fid_r0["logit_mae"],
                "r128_logit_mae": kivi_row["logit_mae"],
                "r0_rel_l2": fid_r0["attn_output_rel_l2"],
                "r128_rel_l2": kivi_row["attn_output_rel_l2"],
                "r0_tvd": fid_r0["attn_weight_tvd"],
                "r128_tvd": kivi_row["attn_weight_tvd"],
            },
            "G4_tiny_group_g4_bloat": {
                "g4_bits_128k": round(b_g4_128k, 4),
                "g4_compression_128k": round(r_g4_128k, 4),
                "g64_bits_128k": kivi_row["bits_per_elem_eff_128k"],
                "g64_compression_128k": kivi_row["compression_ratio_128k"],
                "memory_bloat_vs_g64": b_g4_128k / kivi_row["bits_per_elem_eff_128k"],
            },
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_simulation(seed=42), indent=2))
