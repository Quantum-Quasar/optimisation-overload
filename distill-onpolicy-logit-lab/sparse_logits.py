"""Large-Vocabulary (V=128,256) Top-K Sparse Logit Distillation & Gradient Bias Analysis.

Quantifies:
1. Teacher probability mass captured by top-K in {8, 32, 64, 128} across low, medium,
   and high-entropy LLM next-token regimes (V = 128,256).
2. Exact Top-K Tail-Mass Bucket Forward-KL Gradient Identity:
     - For every k in S_K: dL_bucket/dz_k == dL_full/dz_k = q_k - p_k (0.0 bias!)
     - Sum over tail j not in S_K: sum dL_bucket/dz_j == q_tail - p_tail (exact conservation!)
3. Naive un-normalized / renormalized Top-K truncation gradient bias:
     - Systematic top-K bias: -(p_tail / (1 - p_tail)) * p_k
     - Systematic tail bias: +p_tail total mass pushed to zero (over-sharpening).
4. Storage compression ratio vs. full V=128,256 FP16 logits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from divergences import (
    EPS,
    entropy,
    forward_kl_loss_and_grad,
    kl_divergence,
    softmax,
    topk_naive_forward_kl_loss_and_grad,
    topk_tail_bucket_forward_kl_loss_and_grad,
)


@dataclass
class SparseLogitRow:
    regime: str
    vocab_size: int
    k: int
    teacher_entropy: float
    topk_mass: float
    tail_mass: float
    naive_topk_grad_max_err: float
    naive_full_grad_l2_err: float
    naive_grad_cosine: float
    naive_tail_grad_sum_bias: float
    bucket_topk_grad_max_err: float
    bucket_full_grad_l2_err: float
    bucket_grad_cosine: float
    bucket_tail_grad_sum_bias: float
    l2_error_reduction_factor: float
    storage_bytes_per_tok: int
    compression_vs_full_fp16: float


def build_zipf_teacher_and_student(
    vocab_size: int = 128_256,
    zipf_alpha: float = 1.35,
    head_boost: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a realistic V=128,256 Zipfian teacher distribution p and student logits z."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    # Zipfian logits + small deterministic jitter
    log_p_raw = -zipf_alpha * np.log(ranks)
    if head_boost > 0.0:
        log_p_raw[:8] += head_boost
    p = softmax(log_p_raw)

    # Initial imperfectly-aligned student logits (noisy + flatter than teacher)
    z_student = 0.65 * log_p_raw + rng.normal(0.0, 0.35, size=vocab_size)
    return p, z_student


def run_sparse_logit_benchmark(
    vocab_size: int = 128_256,
    k_values: tuple[int, ...] = (8, 32, 64, 128),
) -> List[SparseLogitRow]:
    """Evaluate Naive Top-K vs. Top-K + Tail-Mass Bucket at V=128,256."""
    regimes = [
        ("low_entropy", 2.35, 2.2),     # H ~ 0.6 nats (sharp code/factual)
        ("medium_entropy", 1.48, 0.6),  # H ~ 2.3 nats (typical prose / multi-modal)
        ("high_entropy", 1.12, 0.0),    # H ~ 5.5 nats (open-ended / T=2.0 KD)
    ]

    full_fp16_bytes = vocab_size * 2  # 2 bytes per FP16 logit
    rows: List[SparseLogitRow] = []

    for r_idx, (regime_name, alpha, boost) in enumerate(regimes):
        p, z = build_zipf_teacher_and_student(
            vocab_size=vocab_size, zipf_alpha=alpha, head_boost=boost, seed=42 + r_idx
        )
        h_p = float(entropy(p))
        q = softmax(z)

        # Full exact Forward KL gradient: q - p
        g_full = q - p
        g_full_norm = float(np.linalg.norm(g_full))

        for k in k_values:
            # Since ranks are sorted descending (except tiny head boost on [:8]),
            # find exact top-K indices cleanly via argpartition
            idx = np.argpartition(p, -k)[-k:]
            mask = np.zeros(vocab_size, dtype=bool)
            mask[idx] = True

            topk_mass = float(np.sum(p[mask]))
            tail_mass = float(1.0 - topk_mass)

            # Naive renormalized top-K gradient
            p_naive = np.zeros_like(p)
            p_naive[mask] = p[mask] / max(topk_mass, EPS)
            g_naive = q - p_naive

            # Top-K + Tail-Mass Bucket gradient
            q_tail = float(max(np.sum(q[~mask]), EPS))
            g_bucket = np.where(mask, q - p, q * (1.0 - tail_mass / q_tail))

            # Errors
            naive_topk_max = float(np.max(np.abs(g_naive[mask] - g_full[mask])))
            bucket_topk_max = float(np.max(np.abs(g_bucket[mask] - g_full[mask])))

            naive_l2 = float(np.linalg.norm(g_naive - g_full))
            bucket_l2 = float(np.linalg.norm(g_bucket - g_full))

            naive_cos = float(
                np.dot(g_naive, g_full) / (np.linalg.norm(g_naive) * g_full_norm + EPS)
            )
            bucket_cos = float(
                np.dot(g_bucket, g_full) / (np.linalg.norm(g_bucket) * g_full_norm + EPS)
            )

            true_tail_sum = float(np.sum(g_full[~mask]))
            naive_tail_bias = float(np.sum(g_naive[~mask]) - true_tail_sum)
            bucket_tail_bias = float(np.sum(g_bucket[~mask]) - true_tail_sum)

            # Storage per token: K * (4B uint32 index + 2B fp16 logit) + 2B fp16 tail scalar
            bytes_per_tok = k * 6 + 2
            comp = full_fp16_bytes / bytes_per_tok

            rows.append(
                SparseLogitRow(
                    regime=regime_name,
                    vocab_size=vocab_size,
                    k=k,
                    teacher_entropy=h_p,
                    topk_mass=topk_mass,
                    tail_mass=tail_mass,
                    naive_topk_grad_max_err=naive_topk_max,
                    naive_full_grad_l2_err=naive_l2,
                    naive_grad_cosine=naive_cos,
                    naive_tail_grad_sum_bias=naive_tail_bias,
                    bucket_topk_grad_max_err=bucket_topk_max,
                    bucket_full_grad_l2_err=bucket_l2,
                    bucket_grad_cosine=bucket_cos,
                    bucket_tail_grad_sum_bias=bucket_tail_bias,
                    l2_error_reduction_factor=naive_l2 / max(bucket_l2, EPS),
                    storage_bytes_per_tok=bytes_per_tok,
                    compression_vs_full_fp16=comp,
                )
            )

    return rows


def run_topk_training_bias_experiment(
    vocab_size: int = 2048,
    k: int = 32,
    steps: int = 250,
    lr: float = 0.35,
    seed: int = 7,
) -> Dict[str, Dict[str, float]]:
    """Train a student logit vector on a heavy-tail V=2048 teacher to measure
    calibration & tail-collapse error from Naive Top-K vs. Top-K + Tail-Mass Bucket."""
    p, z0 = build_zipf_teacher_and_student(
        vocab_size=vocab_size, zipf_alpha=1.18, head_boost=0.0, seed=seed
    )
    h_teacher = float(entropy(p))
    p_b = p[None, :]

    out: Dict[str, Dict[str, float]] = {}
    for name, fn in [
        ("full_vocab_fkl", lambda z, pb: forward_kl_loss_and_grad(z, pb)),
        ("topk_naive_k32", lambda z, pb: topk_naive_forward_kl_loss_and_grad(z, pb, k=k)),
        ("topk_tail_bucket_k32", lambda z, pb: topk_tail_bucket_forward_kl_loss_and_grad(z, pb, k=k)),
    ]:
        z = z0.copy()[None, :]
        m = np.zeros_like(z)
        v = np.zeros_like(z)
        for step in range(1, steps + 1):
            _, g = fn(z, p_b)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * (g * g)
            z -= lr * (m / (1.0 - 0.9**step)) / (np.sqrt(v / (1.0 - 0.999**step)) + 1e-8)
        q = softmax(z[0])
        idx = np.argpartition(p, -k)[-k:]
        mask = np.zeros(vocab_size, dtype=bool)
        mask[idx] = True
        out[name] = {
            "true_forward_kl": float(kl_divergence(p, q)),
            "true_reverse_kl": float(kl_divergence(q, p)),
            "student_tail_mass": float(np.sum(q[~mask])),
            "teacher_tail_mass": float(np.sum(p[~mask])),
            "tail_mass_abs_err": float(abs(np.sum(q[~mask]) - np.sum(p[~mask]))),
            "student_entropy": float(entropy(q)),
            "teacher_entropy": h_teacher,
        }
    return out
