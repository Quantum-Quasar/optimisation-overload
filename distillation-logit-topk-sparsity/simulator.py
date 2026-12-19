"""Simulator for Top-k + Tail-Bucket Sparse Teacher-Logit Distillation at V=128,256.

Compares:
- Novel Algorithm 1 (`Adaptive-TopK-TailBucket-KL`): Per-token entropy-adaptive k_t in
  [k_min, k_max] hitting tail mass <= tau_tail with exact uniform tail-bucket mass
  conservation, cutting teacher-student HBM/NVLink bandwidth >100x with bounded KL.
- Novel Algorithm 2 (`Dual-Tail-Packed-INT8-Logits`): Two-bucket near/far tail partition
  + 4-byte packed (24-bit vocab ID + 8-bit logit) encoding tightening tail KL error while
  delivering >500x bandwidth compression vs dense BF16.
- Falsified Baseline F1: Dense full-vocabulary BF16/FP16 logit transfer (2*V bytes/token).
- Falsified Baseline F2: Renormalized top-k without tail bucket (zero-tail truncation -> KL = +inf).
- Falsified Baseline F3: Fixed static tiny k=8 truncation on high-entropy tokens.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


VOCAB_SIZE_DEFAULT = 128_256  # Llama-3 / frontier LLM vocabulary


def zipf_teacher_probs(vocab_size: int, alpha: float) -> np.ndarray:
    """Sorted Zipfian teacher distribution p_r proportional to r^(-alpha) over V tokens."""
    if vocab_size < 16:
        raise ValueError("vocab_size must be >= 16")
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    weights = np.power(ranks, -alpha)
    return weights / np.sum(weights)


def topk_tail_bucket_kl(probs_sorted: np.ndarray, k: int) -> Dict[str, float]:
    """Exact D_KL(p || p_tilde) for top-k + single uniform tail bucket over V - k tokens."""
    v = len(probs_sorted)
    if not (1 <= k < v):
        raise ValueError(f"k={k} must satisfy 1 <= k < V={v}")
    p_top = probs_sorted[:k]
    p_tail_vec = probs_sorted[k:]
    p_tail = float(np.sum(p_tail_vec))
    mass_sum = float(np.sum(p_top)) + p_tail

    if p_tail <= 0.0:
        return {
            "p_tail": 0.0,
            "mass_err": abs(mass_sum - 1.0),
            "kl_exact": 0.0,
            "kl_tight_bound": 0.0,
            "kl_loose_bound": 0.0,
        }

    u_tail = p_tail / float(v - k)
    # Exact KL on tail (top-k entries match exactly -> 0 contribution)
    nz = p_tail_vec > 0.0
    kl_exact = float(np.sum(p_tail_vec[nz] * np.log(p_tail_vec[nz] / u_tail)))
    p_k = float(probs_sorted[k - 1])
    kl_tight_bound = p_tail * math.log(max(1.0, float(v - k) * p_k / p_tail))
    kl_loose_bound = p_tail * math.log(float(v - k))

    return {
        "p_tail": p_tail,
        "mass_err": abs(mass_sum - 1.0),
        "kl_exact": kl_exact,
        "kl_tight_bound": kl_tight_bound,
        "kl_loose_bound": kl_loose_bound,
    }


def dual_tail_bucket_kl(probs_sorted: np.ndarray, k: int, k2: int) -> Dict[str, float]:
    """Novel Algorithm 2a: Exact D_KL(p || p_dual) for top-k + near-tail (k..k2) + far-tail (k2..V)."""
    v = len(probs_sorted)
    if not (1 <= k < k2 < v):
        raise ValueError(f"Require 1 <= k < k2 < V, got k={k}, k2={k2}, V={v}")
    p_near = probs_sorted[k:k2]
    p_far = probs_sorted[k2:]
    m_near = float(np.sum(p_near))
    m_far = float(np.sum(p_far))

    kl = 0.0
    if m_near > 0.0:
        u_near = m_near / float(k2 - k)
        nz = p_near > 0.0
        kl += float(np.sum(p_near[nz] * np.log(p_near[nz] / u_near)))
    if m_far > 0.0:
        u_far = m_far / float(v - k2)
        nz = p_far > 0.0
        kl += float(np.sum(p_far[nz] * np.log(p_far[nz] / u_far)))

    mass_err = abs(float(np.sum(probs_sorted[:k])) + m_near + m_far - 1.0)
    return {
        "p_near": m_near,
        "p_far": m_far,
        "mass_err": mass_err,
        "kl_dual_exact": kl,
    }


def renormalized_zero_tail_eval(probs_sorted: np.ndarray, k: int) -> Dict[str, float]:
    """Falsified Baseline F2: Renormalized top-k with zero tail (KL(p || p_renorm) = +inf)."""
    p_top = probs_sorted[:k]
    s_top = float(np.sum(p_top))
    p_tail = 1.0 - s_top
    p_renorm_top = p_top / s_top
    # L1 / TVD error vs true teacher p
    tvd = 0.5 * (float(np.sum(np.abs(p_renorm_top - p_top))) + p_tail)
    top_inflation_factor = 1.0 / s_top
    return {
        "p_tail_dropped": p_tail,
        "kl_is_infinite": float(p_tail > 0.0),
        "tvd_vs_teacher": tvd,
        "top_prob_inflation_x": top_inflation_factor,
    }


def adaptive_topk_select(
    probs_sorted: np.ndarray,
    tau_tail: float = 0.05,
    k_min: int = 8,
    k_max: int = 256,
) -> int:
    """Novel Algorithm 1: Choose smallest k in [k_min, k_max] such that tail mass <= tau_tail."""
    cdf = np.cumsum(probs_sorted[:k_max])
    hits = np.where(cdf >= 1.0 - tau_tail)[0]
    if len(hits) == 0:
        return k_max
    return max(k_min, int(hits[0]) + 1)


def bytes_per_token_model(
    vocab_size: int,
    k_avg: float,
    bytes_per_entry: int = 6,
    tail_header_bytes: int = 4,
) -> Dict[str, float]:
    """Exact communication & HBM bandwidth model (bytes/token and GB per 64K-token step)."""
    dense_bf16_b = 2.0 * float(vocab_size)
    sparse_b = float(bytes_per_entry) * k_avg + float(tail_header_bytes)
    compression_x = dense_bf16_b / sparse_b
    tokens_per_step = 65_536.0
    return {
        "dense_bf16_bytes_per_tok": dense_bf16_b,
        "sparse_bytes_per_tok": sparse_b,
        "bandwidth_compression_x": compression_x,
        "dense_gb_per_64k_step": dense_bf16_b * tokens_per_step / 1e9,
        "sparse_gb_per_64k_step": sparse_b * tokens_per_step / 1e9,
    }


def run_full_benchmark() -> Dict[str, object]:
    """Run deterministic end-to-end benchmark for Lab 4 at V = 128,256."""
    v = VOCAB_SIZE_DEFAULT

    # Realistic mixed-entropy token stream:
    # 70% peaked factual/syntax tokens (Zipf alpha = 2.2)
    # 20% medium-entropy reasoning tokens (Zipf alpha = 1.55)
    # 10% high-entropy branching tokens (Zipf alpha = 1.25)
    regimes = [
        ("peaked", 0.70, zipf_teacher_probs(v, alpha=2.20)),
        ("medium", 0.20, zipf_teacher_probs(v, alpha=1.55)),
        ("high_entropy", 0.10, zipf_teacher_probs(v, alpha=1.25)),
    ]

    tau_tail = 0.05
    k_avg_algo1 = 0.0
    kl_avg_algo1 = 0.0
    kl_avg_f3_k8 = 0.0
    max_mass_err = 0.0
    bound_holds_all = True

    high_ent_algo1_kl = 0.0
    high_ent_f3_k8_kl = 0.0
    high_ent_dual_kl = 0.0
    high_ent_single_at_k64_kl = 0.0

    for name, weight, probs in regimes:
        k_t = adaptive_topk_select(probs, tau_tail=tau_tail, k_min=8, k_max=256)
        m1 = topk_tail_bucket_kl(probs, k_t)
        mf3 = topk_tail_bucket_kl(probs, k=8)

        max_mass_err = max(max_mass_err, m1["mass_err"])
        if not (m1["kl_exact"] <= m1["kl_tight_bound"] + 1e-12 <= m1["kl_loose_bound"] + 1e-12):
            bound_holds_all = False

        k_avg_algo1 += weight * float(k_t)
        kl_avg_algo1 += weight * m1["kl_exact"]
        kl_avg_f3_k8 += weight * mf3["kl_exact"]

        if name == "high_entropy":
            high_ent_algo1_kl = m1["kl_exact"]
            high_ent_f3_k8_kl = mf3["kl_exact"]
            m_single64 = topk_tail_bucket_kl(probs, k=64)
            m_dual64 = dual_tail_bucket_kl(probs, k=64, k2=512)
            high_ent_single_at_k64_kl = m_single64["kl_exact"]
            high_ent_dual_kl = m_dual64["kl_dual_exact"]
            max_mass_err = max(max_mass_err, m_dual64["mass_err"])

    # Bandwidth models:
    # Algo 1: 6 bytes/entry (uint32 vocab ID + FP16 logit) + 4B tail scalar
    bw_algo1 = bytes_per_token_model(v, k_avg=k_avg_algo1, bytes_per_entry=6, tail_header_bytes=4)
    # Algo 2: 4 bytes/entry (packed 24-bit vocab ID + 8-bit logit) + 8B dual-tail scalars at k=64
    bw_algo2_k64 = bytes_per_token_model(v, k_avg=64.0, bytes_per_entry=4, tail_header_bytes=8)

    # F2: Zero-tail renormalized top-64 on medium-entropy token
    f2_res = renormalized_zero_tail_eval(regimes[1][2], k=64)

    return {
        "vocab_size": v,
        "max_mass_conservation_err": max_mass_err,
        "kl_bounds_verified_all_regimes": bound_holds_all,
        "algo1_k_avg": k_avg_algo1,
        "algo1_kl_avg": kl_avg_algo1,
        "algo1_bw": bw_algo1,
        "algo2_bw_k64": bw_algo2_k64,
        "high_entropy_f3_k8_kl": high_ent_f3_k8_kl,
        "high_entropy_algo1_kl": high_ent_algo1_kl,
        "algo1_vs_f3_high_ent_kl_reduction_x": high_ent_f3_k8_kl / max(high_ent_algo1_kl, 1e-12),
        "high_entropy_single_tail_k64_kl": high_ent_single_at_k64_kl,
        "high_entropy_dual_tail_k64_kl": high_ent_dual_kl,
        "algo2_dual_vs_single_tail_kl_reduction_x": high_ent_single_at_k64_kl / max(high_ent_dual_kl, 1e-12),
        "f2_zero_tail_medium": f2_res,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_full_benchmark(), indent=2))
