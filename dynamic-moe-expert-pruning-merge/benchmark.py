"""Deterministic evaluation and sweeps for `dynamic-moe-expert-pruning-merge` (Wave 20).

Evaluates:
1. Main 4-way comparison on 64- and 128-expert MoE models at 25%, 37.5%, and 50% pruning.
2. Prune-ratio sweep (`0%..70%`) pinpointing all 3 graveyard `breaks_at` thresholds:
   - Naive frequency pruning destroying rare-domain accuracy past 20% prune ratio.
   - Unaligned unweighted average merging causing output norm collapse and functional error.
   - Pruning past 60% causing general-domain perplexity blowup (cross-cluster collision wall).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from compression import (
    compress_full_unpruned,
    compress_naive_avg_merge,
    compress_naive_freq_prune,
    compress_tailsafe_perm_merge,
)
from moe_model import (
    DEFAULT_HW,
    MoEHardwareSpec,
    MoELayer,
    MultiDomainDataset,
    build_structured_moe_and_data,
)

PRUNE_RATIOS: Tuple[float, ...] = (0.0, 0.10, 0.20, 0.25, 0.375, 0.50, 0.60, 0.70)


@dataclass
class CompressionMetrics:
    method: str
    num_experts: int
    active_experts: int
    prune_ratio: float
    hbm_gb: float
    hbm_reduction_pct: float
    active_ffn_gflops: float
    router_gflops: float
    rare_retention_pct: float
    gen_cosine: float
    gen_rel_mse: float
    gen_norm_ratio: float
    gen_ppl: float
    rare_cosine: float
    rare_rel_mse: float
    rare_norm_ratio: float
    rare_ppl: float


def _eval_split(
    y_ref: np.ndarray, y_comp: np.ndarray, base_ppl: float
) -> Tuple[float, float, float, float]:
    """Compute (mean_cosine, rel_mse, norm_ratio, calibrated_ppl)."""
    ref_norms = np.linalg.norm(y_ref, axis=1) + 1e-12
    comp_norms = np.linalg.norm(y_comp, axis=1) + 1e-12
    cosines = np.sum(y_ref * y_comp, axis=1) / (ref_norms * comp_norms)
    mean_cos = float(np.mean(cosines))

    rel_mse = float(np.mean(np.sum((y_ref - y_comp) ** 2, axis=1) / (ref_norms**2)))
    norm_ratio = float(np.mean(comp_norms / ref_norms))
    # Calibrated next-token perplexity sensitivity to FFN output relative MSE
    ppl = float(base_ppl * np.exp(2.2 * min(rel_mse, 4.0)))
    return mean_cos, rel_mse, norm_ratio, ppl


def evaluate_compressed_moe(
    method: str,
    moe_full: MoELayer,
    moe_comp: MoELayer,
    dataset: MultiDomainDataset,
    prune_ratio: float,
    hw: MoEHardwareSpec = DEFAULT_HW,
) -> CompressionMetrics:
    """Evaluate a compressed MoE against the exact unpruned reference."""
    y_gen_ref, _, _ = moe_full.forward(dataset.x_eval_general)
    y_gen_comp, _, _ = moe_comp.forward(dataset.x_eval_general)
    gen_cos, gen_mse, gen_norm, gen_ppl = _eval_split(y_gen_ref, y_gen_comp, base_ppl=6.50)

    # Evaluate across all 3 rare domains (code, math, multilingual)
    rare_cos_list = []
    rare_mse_list = []
    rare_norm_list = []
    rare_ppl_list = []
    for dom_id in sorted(dataset.x_eval_rare.keys()):
        xr = dataset.x_eval_rare[dom_id]
        yr_ref, _, _ = moe_full.forward(xr)
        yr_comp, _, _ = moe_comp.forward(xr)
        c, m, nr, p = _eval_split(yr_ref, yr_comp, base_ppl=7.20)
        rare_cos_list.append(c)
        rare_mse_list.append(m)
        rare_norm_list.append(nr)
        rare_ppl_list.append(p)

    rare_total = int(np.sum(moe_full.is_rare_specialist))
    rare_alive = int(np.sum(moe_full.is_rare_specialist & moe_comp.active_mask))
    rare_ret_pct = 100.0 * rare_alive / max(1, rare_total)

    hbm_full = hw.expert_hbm_gb(moe_full.num_experts)
    hbm_comp = hw.expert_hbm_gb(moe_comp.active_count)
    hbm_red_pct = 100.0 * (hbm_full - hbm_comp) / max(1e-9, hbm_full)

    return CompressionMetrics(
        method=method,
        num_experts=moe_full.num_experts,
        active_experts=moe_comp.active_count,
        prune_ratio=prune_ratio,
        hbm_gb=hbm_comp,
        hbm_reduction_pct=hbm_red_pct,
        active_ffn_gflops=hw.active_ffn_gflops_per_token(),
        router_gflops=hw.router_gflops_per_token(moe_comp.active_count),
        rare_retention_pct=rare_ret_pct,
        gen_cosine=gen_cos,
        gen_rel_mse=gen_mse,
        gen_norm_ratio=gen_norm,
        gen_ppl=gen_ppl,
        rare_cosine=float(np.mean(rare_cos_list)),
        rare_rel_mse=float(np.mean(rare_mse_list)),
        rare_norm_ratio=float(np.mean(rare_norm_list)),
        rare_ppl=float(np.mean(rare_ppl_list)),
    )


def run_4way_comparison(
    num_experts: int = 64,
    prune_ratio: float = 0.50,
    seed: int = 42,
) -> Dict[str, CompressionMetrics]:
    """Compare all 4 methods on an `E`-expert MoE at `prune_ratio`."""
    moe_full, dataset = build_structured_moe_and_data(num_experts=num_experts, seed=seed)
    builders = {
        "full_unpruned": compress_full_unpruned,
        "naive_freq_prune": compress_naive_freq_prune,
        "naive_avg_merge": compress_naive_avg_merge,
        "tailsafe_perm_merge": compress_tailsafe_perm_merge,
    }
    results: Dict[str, CompressionMetrics] = {}
    for name, fn in builders.items():
        comp = fn(moe_full, dataset, prune_ratio)
        results[name] = evaluate_compressed_moe(name, moe_full, comp, dataset, prune_ratio)
    return results


def run_prune_ratio_sweep(
    num_experts: int = 64,
    prune_ratios: Tuple[float, ...] = PRUNE_RATIOS,
    seed: int = 42,
) -> Dict[float, Dict[str, CompressionMetrics]]:
    """Sweep prune ratio from 0% to 70% across all compression methods."""
    moe_full, dataset = build_structured_moe_and_data(num_experts=num_experts, seed=seed)
    builders = {
        "naive_freq_prune": compress_naive_freq_prune,
        "naive_avg_merge": compress_naive_avg_merge,
        "tailsafe_perm_merge": compress_tailsafe_perm_merge,
    }
    out: Dict[float, Dict[str, CompressionMetrics]] = {}
    for pr in prune_ratios:
        out[pr] = {}
        for name, fn in builders.items():
            comp = fn(moe_full, dataset, pr)
            out[pr][name] = evaluate_compressed_moe(name, moe_full, comp, dataset, pr)
    return out
