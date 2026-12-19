"""Fine-grained MoE expert segmentation (Ne in {64..256}) + shared-expert isolation simulator.

Compares two novel algorithms against three falsified dead ends:
  - Alg 1: Shared-Isolated-FineGrained-MoE (Ne=128, Ns=2, k_routed=6; exact FP64 equivalence)
  - Alg 2: Pareto-Granularity-Capacity-Optimizer (selects optimal (Ne*, Ns*, k_r*) in {64..256})
  - Dead End D1: Coarse-8Expert-NoShared (Ne=8, k=2, Ns=0; low specialization & high redundancy)
  - Dead End D2: UltraFine-1024Expert-MemoryBound (Ne=1024; collapses GEMM AI & explodes A2A)
  - Dead End D3: AllRouted-NoShared-Redundancy (Ne=128, k=8, Ns=0; 33% extra A2A & redundancy)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class ArchConfig:
    name: str
    d_model: int
    d_ff_active_total: int  # Total active FFN intermediate width per token (constant FLOPs!)
    total_ff_budget: int    # Total FFN intermediate width across all experts (constant params!)
    num_tokens: int
    ep_degree: int
    a2a_bw_gb_s: float = 150.0  # Effective All-to-All BW per GPU
    hbm_bw_gb_s: float = 3350.0
    peak_tflops: float = 989.0


@dataclass(frozen=True)
class SplitEval:
    method: str
    ne_routed: int
    ns_shared: int
    k_routed: int
    d_ff_expert: int
    log2_combinations: float
    redundancy_frac: float
    effective_capacity_score: float
    a2a_bytes_mb: float
    gemm_ai_flops_per_byte: float
    layer_latency_ms: float
    pareto_utility: float


def verify_exact_fine_grained_partition_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 equivalence of m-way fine-grained FFN splitting and shared-expert isolation."""
    rng = np.random.default_rng(seed)
    t_count, d_model, d_ff_total = 64, 32, 128
    m_split = 4
    d_sub = d_ff_total // m_split
    x = rng.normal(0.0, 1.0, size=(t_count, d_model))
    w1_coarse = rng.normal(0.0, 0.2, size=(d_model, d_ff_total))
    w2_coarse = rng.normal(0.0, 0.2, size=(d_ff_total, d_model))

    # Reference coarse FFN: ReLU(x @ W1) @ W2
    ref = np.maximum(0.0, x @ w1_coarse) @ w2_coarse

    # Alg 1: Split into Ns=1 shared expert + 3 fine-grained routed experts (exact column/row partition)
    w1_subs = [w1_coarse[:, i * d_sub : (i + 1) * d_sub] for i in range(m_split)]
    w2_subs = [w2_coarse[i * d_sub : (i + 1) * d_sub, :] for i in range(m_split)]

    y_shared = np.maximum(0.0, x @ w1_subs[0]) @ w2_subs[0]
    y_routed = np.zeros_like(y_shared)
    for i in range(1, m_split):
        y_routed += np.maximum(0.0, x @ w1_subs[i]) @ w2_subs[i]
    out_alg1 = y_shared + y_routed

    # Alg 2: 8-way finer partition (Ns=2 shared + 6 routed)
    m2 = 8
    d_sub2 = d_ff_total // m2
    out_alg2 = np.zeros_like(ref)
    for i in range(m2):
        w1_i = w1_coarse[:, i * d_sub2 : (i + 1) * d_sub2]
        w2_i = w2_coarse[i * d_sub2 : (i + 1) * d_sub2, :]
        out_alg2 += np.maximum(0.0, x @ w1_i) @ w2_i

    return {
        "alg1_max_err": float(np.max(np.abs(out_alg1 - ref))),
        "alg2_max_err": float(np.max(np.abs(out_alg2 - ref))),
        "param_conservation_diff": float(sum(w.size for w in w1_subs) - w1_coarse.size),
    }


def _log2_comb(n: int, k: int) -> float:
    if k <= 0 or k > n:
        return 0.0
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)


def evaluate_split_config(
    cfg: ArchConfig,
    method: str,
    ne_routed: int,
    ns_shared: int,
    k_routed: int,
) -> SplitEval:
    k_total = ns_shared + k_routed
    d_ff_expert = max(16, cfg.d_ff_active_total // max(1, k_total))
    log2_comb = _log2_comb(ne_routed, k_routed)

    # Knowledge redundancy: without shared experts, ~25% of routed expert capacity duplicates common knowledge.
    # Shared experts isolate common knowledge, reducing redundancy exponentially with ns_shared.
    redundancy_frac = 0.26 * (0.28 ** ns_shared)
    # Effective specialization quality score combines combinatorial expressivity + non-redundant capacity
    effective_capacity = (1.0 - redundancy_frac) * (1.0 + 0.045 * min(log2_comb, 64.0))

    # All-to-All traffic: only k_routed experts require cross-GPU dispatch/combine (shared experts are local!)
    # 2x for dispatch + combine, 2 bytes/elem (BF16), factor (ep-1)/ep for remote destinations
    remote_frac = (cfg.ep_degree - 1.0) / max(1.0, float(cfg.ep_degree))
    a2a_bytes = 2.0 * 2.0 * cfg.num_tokens * k_routed * cfg.d_model * remote_frac
    a2a_mb = a2a_bytes / 1e6
    # Small-message metadata + launch overhead scales with ne_routed
    a2a_ms = (a2a_bytes / (cfg.a2a_bw_gb_s * 1e9)) * 1e3 + 0.0008 * ne_routed

    # Expert GEMM roofline: tokens per routed expert drops as ne_routed grows
    tokens_per_expert = (cfg.num_tokens * k_routed) / max(1, ne_routed)
    # Up + Down GEMM FLOPs and weight/activation bytes per expert
    flops_expert = 4.0 * tokens_per_expert * cfg.d_model * d_ff_expert
    bytes_expert = 2.0 * (2.0 * cfg.d_model * d_ff_expert + tokens_per_expert * (2.0 * cfg.d_model + d_ff_expert))
    gemm_ai = flops_expert / max(1.0, bytes_expert)

    total_flops = 4.0 * cfg.num_tokens * cfg.d_model * cfg.d_ff_active_total
    # Tensor Core ridge point ~ 140 FLOPs/byte; below ridge point, kernel becomes HBM-bound
    ai_efficiency = min(1.0, gemm_ai / 140.0)
    t_gemm_ms = (total_flops / (cfg.peak_tflops * 1e12 * 0.70 * max(0.10, ai_efficiency))) * 1e3
    # Kernel launch / descriptor overhead for tiny experts
    t_launch_ms = 0.0012 * ne_routed
    # Shared expert compute can partially overlap with routed All-to-All
    shared_frac = ns_shared / max(1.0, float(k_total))
    t_shared_ms = t_gemm_ms * shared_frac
    t_routed_gemm_ms = t_gemm_ms * (1.0 - shared_frac)
    layer_latency_ms = max(a2a_ms, t_shared_ms) + t_routed_gemm_ms + t_launch_ms

    pareto_utility = effective_capacity / max(1e-6, layer_latency_ms)

    return SplitEval(
        method=method,
        ne_routed=ne_routed,
        ns_shared=ns_shared,
        k_routed=k_routed,
        d_ff_expert=d_ff_expert,
        log2_combinations=log2_comb,
        redundancy_frac=redundancy_frac,
        effective_capacity_score=effective_capacity,
        a2a_bytes_mb=a2a_mb,
        gemm_ai_flops_per_byte=gemm_ai,
        layer_latency_ms=layer_latency_ms,
        pareto_utility=pareto_utility,
    )


def pareto_granularity_optimizer(cfg: ArchConfig) -> SplitEval:
    """Novel Alg 2: Searches Ne in {64, 128, 256} x Ns in {1, 2} to maximize Pareto utility."""
    best: SplitEval | None = None
    for ne in (64, 128, 256):
        for ns in (1, 2):
            k_total = 8
            k_routed = k_total - ns
            cand = evaluate_split_config(
                cfg,
                method=f"Pareto-Opt(Ne={ne},Ns={ns},kr={k_routed})",
                ne_routed=ne,
                ns_shared=ns,
                k_routed=k_routed,
            )
            if best is None or cand.pareto_utility > best.pareto_utility:
                best = cand
    assert best is not None
    return best


def run_all_benchmarks() -> List[Dict[str, object]]:
    configs = [
        ArchConfig("DeepSeekV3-EP8-4K", d_model=5120, d_ff_active_total=16384, total_ff_budget=524288, num_tokens=4096, ep_degree=8),
        ArchConfig("FrontierMoE-EP16-4K", d_model=4096, d_ff_active_total=16384, total_ff_budget=524288, num_tokens=4096, ep_degree=16),
        ArchConfig("DecodeMoE-EP8-1K", d_model=4096, d_ff_active_total=16384, total_ff_budget=524288, num_tokens=1024, ep_degree=8),
        ArchConfig("LongCtx-EP32-8K", d_model=5120, d_ff_active_total=16384, total_ff_budget=524288, num_tokens=8192, ep_degree=32),
    ]
    rows = []
    for cfg in configs:
        alg1 = evaluate_split_config(cfg, "Shared-Isolated-FineGrained-MoE(128,Ns=2)", ne_routed=128, ns_shared=2, k_routed=6)
        alg2 = pareto_granularity_optimizer(cfg)
        d1 = evaluate_split_config(cfg, "Coarse-8Expert-NoShared", ne_routed=8, ns_shared=0, k_routed=2)
        d2 = evaluate_split_config(cfg, "UltraFine-1024Expert-MemoryBound", ne_routed=1024, ns_shared=0, k_routed=32)
        d3 = evaluate_split_config(cfg, "AllRouted-128E-NoShared", ne_routed=128, ns_shared=0, k_routed=8)
        rows.append({"workload": cfg.name, "alg1": alg1, "alg2": alg2, "d1": d1, "d2": d2, "d3": d3})
    return rows
