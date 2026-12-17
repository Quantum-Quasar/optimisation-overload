"""Evaluation metrics and Hopper-style hardware FLOP/efficiency model for video attention."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional

import numpy as np


@dataclass
class AttentionMetrics:
    method: str
    regime: str
    tile_size: int
    N: int
    D: int
    # Accuracy metrics
    rel_l2_error: float
    stress_rel_l2_error: float
    p99_token_rel_l2: float
    mean_cosine_sim: float
    stress_cosine_sim: float
    attn_mass_recall: float
    stress_attn_mass_recall: float
    # Hardware / efficiency metrics
    token_density: float  # fraction of N^2 token pairs unmasked
    tile_density_qk: float  # fraction of (N/B)^2 tiles executed for QK^T
    tile_density_pv: float  # fraction of (N/B)^2 tiles executed for PV
    wasted_masked_compute_pct: float  # % of MACs inside active QK tiles that are masked out
    overhead_flops_ratio: float  # online filter FLOPs / dense attention FLOPs
    effective_flop_reduction: float  # dense FLOPs / (effective sparse + overhead FLOPs)
    est_hopper_speedup: float  # accounting for tile sparsity + INT4/FP8 Tensor Core throughput

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_accuracy_metrics(
    O_approx: np.ndarray,
    O_exact: np.ndarray,
    stress_mask: np.ndarray,
    P_exact: Optional[np.ndarray] = None,
    active_token_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute global, stress-region, and p99 token errors plus attention mass recall."""
    diff = O_approx - O_exact
    exact_norm = float(np.linalg.norm(O_exact)) + 1e-12
    rel_l2 = float(np.linalg.norm(diff) / exact_norm)

    # Per-token relative L2
    tok_diff_norm = np.linalg.norm(diff, axis=1)
    tok_exact_norm = np.linalg.norm(O_exact, axis=1) + 1e-12
    tok_rel_l2 = tok_diff_norm / tok_exact_norm
    p99_tok_rel_l2 = float(np.percentile(tok_rel_l2, 99))

    # Cosine similarity per token
    dot = np.sum(O_approx * O_exact, axis=1)
    denom = (np.linalg.norm(O_approx, axis=1) * np.linalg.norm(O_exact, axis=1)) + 1e-12
    cos_sim = dot / denom
    mean_cos = float(np.mean(cos_sim))

    if stress_mask is not None and np.any(stress_mask):
        stress_rel_l2 = float(
            np.linalg.norm(diff[stress_mask])
            / (np.linalg.norm(O_exact[stress_mask]) + 1e-12)
        )
        stress_cos = float(np.mean(cos_sim[stress_mask]))
    else:
        stress_rel_l2 = rel_l2
        stress_cos = mean_cos

    if P_exact is not None and active_token_mask is not None:
        captured = np.sum(P_exact * active_token_mask, axis=1)
        attn_recall = float(np.mean(captured))
        if stress_mask is not None and np.any(stress_mask):
            stress_recall = float(np.mean(captured[stress_mask]))
        else:
            stress_recall = attn_recall
    else:
        attn_recall = 1.0
        stress_recall = 1.0

    return {
        "rel_l2_error": rel_l2,
        "stress_rel_l2_error": stress_rel_l2,
        "p99_token_rel_l2": p99_tok_rel_l2,
        "mean_cosine_sim": mean_cos,
        "stress_cosine_sim": stress_cos,
        "attn_mass_recall": attn_recall,
        "stress_attn_mass_recall": stress_recall,
    }


def estimate_hopper_speedup(
    tile_density_qk: float,
    tile_density_pv: float,
    overhead_flops_ratio: float = 0.0,
    qk_precision: str = "fp16",
    pv_precision: str = "fp16",
    non_gemm_fraction: float = 0.14,
) -> float:
    """Analytical Hopper H100 / Ada L40 FlashAttention-3 kernel speedup model.

    Dense FA-3 splits attention runtime roughly into:
      - QK^T GEMM: 0.5 * (1 - non_gemm_fraction)
      - PV GEMM:   0.5 * (1 - non_gemm_fraction)
      - Softmax / exp / register / TMA overhead: non_gemm_fraction (scales partially with QK density)

    Precision throughput multipliers vs FP16/BF16 Tensor Core baseline:
      - fp16 / bf16: 1.0x
      - fp8:         1.85x (conservative realized vs 2.0x theoretical peak)
      - int4:        3.20x (conservative realized vs 4.0x theoretical peak on Ada/Blackwell/emulated Hopper)
    """
    prec_mult = {"fp16": 1.0, "bf16": 1.0, "fp8": 1.85, "int4": 3.20}
    qk_mult = prec_mult.get(qk_precision, 1.0)
    pv_mult = prec_mult.get(pv_precision, 1.0)

    gemm_share = 0.5 * (1.0 - non_gemm_fraction)
    qk_time = gemm_share * (tile_density_qk / qk_mult)
    pv_time = gemm_share * (tile_density_pv / pv_mult)
    # Softmax runs only on active QK tiles; fixed kernel launch/epilogue floor ~3%
    softmax_time = 0.03 + (non_gemm_fraction - 0.03) * tile_density_qk
    overhead_time = overhead_flops_ratio * 1.25  # memory-bound pooling/top-k penalty

    total_time = qk_time + pv_time + softmax_time + overhead_time
    return float(1.0 / max(total_time, 1e-6))
