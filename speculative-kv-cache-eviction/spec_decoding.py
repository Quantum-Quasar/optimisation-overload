"""Exact speculative decoding rejection sampling, EAGLE-3/Sequoia tree expectation,
and HBM-bandwidth roofline latency / speedup-inversion model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np

from kv_cache import ModelHWConfig


@dataclass(frozen=True)
class TreeDraftConfig:
    """EAGLE-3 / Sequoia verification tree topology."""

    depth: int = 6
    branch_widths: Tuple[int, ...] = (4, 3, 2, 2, 1, 1)
    tree_nodes: int = 64  # Total draft nodes verified in parallel (Sequoia/EAGLE-3)
    # Diminishing-return exponent for top-b candidate mass concentration
    top_k_concentration: float = 0.52


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Exact L1/2 Total Variation Distance TVD(p, q) = 0.5 * sum(|p - q|)."""
    return 0.5 * float(np.sum(np.abs(p - q)))


def exact_speculative_marginal(p: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Compute exact marginal output distribution of speculative rejection sampling.

    Returns:
        (p_spec, alpha, tvd_vs_target)
        where:
        - p_spec[x] = min(p[x], q[x]) + (1 - alpha) * max(0, p[x] - q[x]) / Z
        - alpha = sum_x min(p[x], q[x]) = 1 - TVD(p, q)
        - tvd_vs_target = TVD(p_spec, p) == 0.0 (up to FP64 machine epsilon)
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / np.sum(p)
    q = q / np.sum(q)

    accepted_mass = np.minimum(p, q)
    alpha = float(np.sum(accepted_mass))
    residual = np.maximum(0.0, p - q)
    res_sum = float(np.sum(residual))

    if res_sum > 0.0:
        p_spec = accepted_mass + (1.0 - alpha) * (residual / res_sum)
    else:
        p_spec = accepted_mass.copy()

    tvd_err = total_variation_distance(p_spec, p)
    return p_spec, alpha, tvd_err


def expected_accepted_tokens_tree(alpha: float, tree: TreeDraftConfig) -> float:
    """Exact expected accepted tokens E[tau] for an EAGLE-3 / Sequoia tree.

    Includes the guaranteed +1 target bonus token.
    At depth d with branching width b_d, top-b tree acceptance is:
        alpha_d = 1 - (1 - alpha) ** (b_d ** eta)
    and E[tau] = 1 + sum_{d=1..gamma} prod_{j=1..d} alpha_j.
    """
    alpha_c = float(np.clip(alpha, 0.0, 1.0))
    if alpha_c <= 0.0:
        return 1.0
    if alpha_c >= 1.0:
        return 1.0 + float(tree.depth)

    exp_tokens = 1.0
    surv = 1.0
    for b in tree.branch_widths[: tree.depth]:
        eff_b = float(b) ** tree.top_k_concentration
        alpha_level = 1.0 - (1.0 - alpha_c) ** eff_b
        surv *= alpha_level
        exp_tokens += surv
    return exp_tokens


@dataclass(frozen=True)
class StepLatencyBreakdown:
    """Exact HBM + compute roofline breakdown for one speculative verification step."""

    t_ar_full_ms: float
    t_ar_same_kv_ms: float
    t_draft_ms: float
    t_verify_ms: float
    t_sync_ms: float
    t_step_ms: float
    expected_tokens: float
    tok_per_s: float
    speedup_vs_same_kv_ar: float
    speedup_vs_full_ar: float
    alpha_star_same_kv: float


def compute_step_latency(
    hw: ModelHWConfig,
    tree: TreeDraftConfig,
    context_len: int,
    target_kv_gb: float,
    draft_kv_gb: float,
    alpha: float,
    has_eviction_sync: bool = False,
) -> StepLatencyBreakdown:
    """Compute exact roofline latencies, throughput, and speedup crossover alpha*."""
    full_kv_gb = hw.kv_memory_gb(context_len, 0)

    # Autoregressive decoding (1 token/step)
    t_ar_full_ms = (
        hw.base_verify_compute_ms
        + (hw.target_weights_gb + full_kv_gb) / hw.hbm_bw_gb_s * 1000.0
    )
    t_ar_same_kv_ms = (
        hw.base_verify_compute_ms
        + (hw.target_weights_gb + target_kv_gb) / hw.hbm_bw_gb_s * 1000.0
    )

    # EAGLE-3 draft passes (gamma sequential lightweight steps)
    t_draft_per_step_ms = (
        hw.base_draft_step_ms
        + (hw.draft_weights_gb + draft_kv_gb * hw.draft_kv_layer_ratio)
        / hw.hbm_bw_gb_s
        * 1000.0
    )
    t_draft_ms = tree.depth * t_draft_per_step_ms

    # Target parallel tree verification (single KV read for all K tree nodes)
    t_verify_ms = (
        hw.base_verify_compute_ms
        + tree.tree_nodes * hw.per_tree_token_compute_ms
        + (hw.target_weights_gb + target_kv_gb) / hw.hbm_bw_gb_s * 1000.0
    )
    t_sync_ms = hw.eviction_log_sync_ms if has_eviction_sync else 0.0
    t_step_ms = t_draft_ms + t_verify_ms + t_sync_ms

    exp_tokens = expected_accepted_tokens_tree(alpha, tree)
    tok_per_s = 1000.0 * exp_tokens / t_step_ms
    speedup_vs_same_kv_ar = (exp_tokens * t_ar_same_kv_ms) / t_step_ms
    speedup_vs_full_ar = (exp_tokens * t_ar_full_ms) / t_step_ms

    # Solve exact crossover alpha* where speedup_vs_same_kv_ar == 1.0
    required_tau = t_step_ms / t_ar_same_kv_ms
    if required_tau <= 1.0:
        alpha_star = 0.0
    elif required_tau >= 1.0 + tree.depth:
        alpha_star = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if expected_accepted_tokens_tree(mid, tree) < required_tau:
                lo = mid
            else:
                hi = mid
        alpha_star = 0.5 * (lo + hi)

    return StepLatencyBreakdown(
        t_ar_full_ms=t_ar_full_ms,
        t_ar_same_kv_ms=t_ar_same_kv_ms,
        t_draft_ms=t_draft_ms,
        t_verify_ms=t_verify_ms,
        t_sync_ms=t_sync_ms,
        t_step_ms=t_step_ms,
        expected_tokens=exp_tokens,
        tok_per_s=tok_per_s,
        speedup_vs_same_kv_ar=speedup_vs_same_kv_ar,
        speedup_vs_full_ar=speedup_vs_full_ar,
        alpha_star_same_kv=alpha_star,
    )
