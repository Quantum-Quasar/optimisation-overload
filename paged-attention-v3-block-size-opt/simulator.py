"""PagedAttention v3 Block Size Optimization Simulator & Exact Parity Engine.

Compares analytical and dual-tier adaptive block sizing (B in {8, 16, 32, 64})
against static micro-block (B=8), static jumbo-block (B=64), and unaligned (B=24)
dead ends across realistic LLM serving length distributions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import math
import numpy as np


CANDIDATE_BLOCKS: Tuple[int, ...] = (8, 16, 32, 64)

# Hopper/Blackwell TMA async bulk-load bandwidth efficiency vs block size B
# (calibrated for head_dim=128, FP16/BF16 = 256B/token/head, 128B L2/HBM sectors).
TMA_EFFICIENCY: Dict[int, float] = {
    8: 0.56,
    16: 0.88,
    24: 0.68,   # Unaligned non-power-of-two breaks 256B swizzle + bit-shift indexing
    32: 0.95,
    64: 0.97,
}

# Page-table indirection + address-translation overhead factor relative to ideal
PAGE_TABLE_OVERHEAD: Dict[int, float] = {
    8: 0.14,    # 4x more page-table entries per sequence vs B=32
    16: 0.05,
    24: 0.11,   # Integer div/mod instead of bit-shift
    32: 0.020,
    64: 0.015,
}

# Unaligned HBM sector amplification (1.0 for power-of-two aligned tiles)
SECTOR_AMPLIFICATION: Dict[int, float] = {
    8: 1.00,
    16: 1.00,
    24: 1.28,   # Non-power-of-two tile straddles 128B/256B TMA box boundaries
    32: 1.00,
    64: 1.00,
}


@dataclass(frozen=True)
class WorkloadProfile:
    name: str
    lengths: Tuple[int, ...]
    hbm_kv_budget_tokens: int = 262_144
    hbm_bw_tb_s: float = 3.35  # H100 SXM HBM3 peak bandwidth
    bytes_per_token_kv: int = 262_144  # 64 layers * 8 KV heads * 128 dim * 2 (K+V) * 2B


@dataclass(frozen=True)
class PagingMetrics:
    strategy: str
    block_size_desc: str
    frag_waste_pct: float
    effective_tma_eff: float
    effective_bw_tb_s: float
    allocated_tokens: int
    actual_tokens: int
    max_batch_scale: float
    step_latency_ms: float
    throughput_tok_s: float


def internal_fragmentation_tokens(length: int, block_size: int) -> int:
    """Exact wasted slots in the final partially-filled block."""
    if length <= 0:
        return 0
    rem = length % block_size
    return 0 if rem == 0 else block_size - rem


def allocated_slots_single(length: int, block_size: int) -> int:
    """Exact KV slots allocated for a sequence of length `length` under block size `block_size`."""
    return length + internal_fragmentation_tokens(length, block_size)


def analytical_objective(mean_len: float, block_size: int) -> float:
    """Coupled analytical inverse-throughput cost J(B) balancing fragmentation vs TMA + page-table cost.

    Fragmentation enters quadratically: once via wasted HBM read bandwidth and once via
    reduced concurrent batch capacity under a fixed HBM KV budget:
      J(B) = ((1 + (B - 1) / (2 * L_bar))^2 * sector_amp(B) * (1 + pt_overhead(B))) / tma_eff(B)
    """
    frag_factor = 1.0 + (block_size - 1.0) / (2.0 * max(mean_len, 1.0))
    eta = TMA_EFFICIENCY[block_size]
    amp = SECTOR_AMPLIFICATION[block_size]
    pt = PAGE_TABLE_OVERHEAD[block_size]
    return ((frag_factor ** 2) * amp * (1.0 + pt)) / eta


def select_analytical_optimal_b(lengths: Sequence[int]) -> int:
    """Novel Algorithm 1: Closed-form analytical optimizer over B in {8, 16, 32, 64}."""
    mean_len = float(np.mean(lengths))
    return min(CANDIDATE_BLOCKS, key=lambda b: analytical_objective(mean_len, b))


def evaluate_static_block(
    workload: WorkloadProfile,
    block_size: int,
    strategy_name: str,
) -> PagingMetrics:
    """Evaluate a static single block size across the workload."""
    actual_tokens = sum(workload.lengths)
    alloc_tokens = sum(allocated_slots_single(L, block_size) for L in workload.lengths)
    frag_waste_pct = 100.0 * (alloc_tokens - actual_tokens) / max(alloc_tokens, 1)

    eta = TMA_EFFICIENCY[block_size]
    amp = SECTOR_AMPLIFICATION[block_size]
    pt = PAGE_TABLE_OVERHEAD[block_size]

    # Effective HBM bandwidth after TMA efficiency, sector amplification, and page-table overhead
    eff_bw = workload.hbm_bw_tb_s * (eta / (amp * (1.0 + pt)))

    # Capacity-limited batch scaling relative to zero-fragmentation ideal
    max_batch_scale = actual_tokens / max(alloc_tokens, 1)

    # Decode step reads all allocated KV bytes
    total_bytes = alloc_tokens * workload.bytes_per_token_kv
    step_latency_ms = (total_bytes / (eff_bw * 1e12)) * 1e3

    # Effective throughput (active sequences decoded per second, scaled by HBM capacity fit)
    n_seqs = len(workload.lengths)
    throughput_tok_s = (n_seqs * max_batch_scale) / (step_latency_ms * 1e-3)

    return PagingMetrics(
        strategy=strategy_name,
        block_size_desc=f"B={block_size}",
        frag_waste_pct=frag_waste_pct,
        effective_tma_eff=eta / amp,
        effective_bw_tb_s=eff_bw,
        allocated_tokens=alloc_tokens,
        actual_tokens=actual_tokens,
        max_batch_scale=max_batch_scale,
        step_latency_ms=step_latency_ms,
        throughput_tok_s=throughput_tok_s,
    )


def eval_analytical_pareto_bopt(workload: WorkloadProfile) -> PagingMetrics:
    """Novel Algorithm 1: Analytical-TMA-Frag-Pareto-BOpt."""
    b_star = select_analytical_optimal_b(workload.lengths)
    return evaluate_static_block(workload, b_star, "Analytical-TMA-Frag-Pareto-BOpt")


def eval_dual_tier_adaptive_pool(workload: WorkloadProfile) -> PagingMetrics:
    """Novel Algorithm 2: Dual-Tier-Adaptive-PagePool.

    Allocates full bulk prefix pages at B_bulk=64 (for sequences >= 1024) or B_mid=32
    (for sequences >= 256) and packs the final remainder tail into B_tail=8/16 micro-pages,
    preserving high TMA burst efficiency on bulk reads while eliminating tail fragmentation.
    """
    actual_tokens = sum(workload.lengths)
    alloc_tokens = 0
    weighted_time_s = 0.0
    weighted_eta_num = 0.0

    tier_dispatch_overhead = 0.012

    for L in workload.lengths:
        if L >= 1024:
            b_bulk = 64
        elif L >= 256:
            b_bulk = 32
        else:
            b_bulk = 16

        n_bulk = L // b_bulk
        bulk_toks = n_bulk * b_bulk
        rem = L - bulk_toks

        if rem == 0:
            tail_alloc = 0
            b_tail = 16
        elif rem <= 8:
            tail_alloc = 8
            b_tail = 8
        elif rem <= 16:
            tail_alloc = 16
            b_tail = 16
        else:
            n16 = rem // 16
            r16 = rem % 16
            tail_alloc = n16 * 16 + (0 if r16 == 0 else (8 if r16 <= 8 else 16))
            b_tail = 16

        alloc_tokens += bulk_toks + tail_alloc

        if bulk_toks > 0:
            eta_b = TMA_EFFICIENCY[b_bulk]
            pt_b = PAGE_TABLE_OVERHEAD[b_bulk] + tier_dispatch_overhead
            bw_b = workload.hbm_bw_tb_s * (eta_b / (1.0 + pt_b))
            weighted_time_s += (bulk_toks * workload.bytes_per_token_kv) / (bw_b * 1e12)
            weighted_eta_num += bulk_toks * eta_b

        if tail_alloc > 0:
            eta_t = TMA_EFFICIENCY[b_tail]
            pt_t = PAGE_TABLE_OVERHEAD[b_tail] + tier_dispatch_overhead
            bw_t = workload.hbm_bw_tb_s * (eta_t / (1.0 + pt_t))
            weighted_time_s += (tail_alloc * workload.bytes_per_token_kv) / (bw_t * 1e12)
            weighted_eta_num += tail_alloc * eta_t

    frag_waste_pct = 100.0 * (alloc_tokens - actual_tokens) / max(alloc_tokens, 1)
    eff_tma = weighted_eta_num / max(alloc_tokens, 1)
    step_latency_ms = weighted_time_s * 1e3
    eff_bw = (alloc_tokens * workload.bytes_per_token_kv) / (weighted_time_s * 1e12)
    max_batch_scale = actual_tokens / max(alloc_tokens, 1)
    throughput_tok_s = (len(workload.lengths) * max_batch_scale) / weighted_time_s

    return PagingMetrics(
        strategy="Dual-Tier-Adaptive-PagePool",
        block_size_desc="B={64/32}+tail{16/8}",
        frag_waste_pct=frag_waste_pct,
        effective_tma_eff=eff_tma,
        effective_bw_tb_s=eff_bw,
        allocated_tokens=alloc_tokens,
        actual_tokens=actual_tokens,
        max_batch_scale=max_batch_scale,
        step_latency_ms=step_latency_ms,
        throughput_tok_s=throughput_tok_s,
    )


def dense_attention_reference(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact FP64 single-query attention reference."""
    d = q.shape[-1]
    scores = (k @ q) / math.sqrt(d)
    scores = scores - np.max(scores)
    probs = np.exp(scores)
    probs = probs / np.sum(probs)
    return probs @ v


def paged_attention_online_softmax(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    block_sizes: Sequence[int],
) -> np.ndarray:
    """Exact FP64 PagedAttention with arbitrary per-page block sizes (online softmax)."""
    L, d = k.shape
    scale = 1.0 / math.sqrt(d)
    m = -np.inf
    l_denom = 0.0
    acc = np.zeros(d, dtype=np.float64)

    offset = 0
    for bs in block_sizes:
        if offset >= L:
            break
        end = min(offset + bs, L)
        k_blk = k[offset:end]
        v_blk = v[offset:end]
        scores = (k_blk @ q) * scale
        blk_max = float(np.max(scores))
        m_new = max(m, blk_max)
        alpha = math.exp(m - m_new) if m != -np.inf else 0.0
        exp_scores = np.exp(scores - m_new)
        l_denom = l_denom * alpha + float(np.sum(exp_scores))
        acc = acc * alpha + exp_scores @ v_blk
        m = m_new
        offset = end

    assert offset == L, f"Pages did not cover full sequence: {offset} != {L}"
    return acc / l_denom


def verify_exact_paged_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 attention parity across static B in {8,16,32,64} and Dual-Tier paging."""
    rng = np.random.default_rng(seed)
    L, d = 173, 64
    q = rng.standard_normal(d, dtype=np.float64)
    k = rng.standard_normal((L, d), dtype=np.float64)
    v = rng.standard_normal((L, d), dtype=np.float64)

    ref = dense_attention_reference(q, k, v)
    errs: Dict[str, float] = {}
    for b in CANDIDATE_BLOCKS:
        n_pages = (L + b - 1) // b
        out = paged_attention_online_softmax(q, k, v, [b] * n_pages)
        errs[f"B={b}"] = float(np.max(np.abs(out - ref)))

    dual_out = paged_attention_online_softmax(q, k, v, [64, 64, 32, 16])
    errs["dual_tier"] = float(np.max(np.abs(dual_out - ref)))
    return errs


def build_workloads(seed: int = 42) -> List[WorkloadProfile]:
    """Build deterministic short, mixed-Zipfian, and long-context serving workloads."""
    rng = np.random.default_rng(seed)
    short_lens = tuple(int(x) for x in rng.integers(65, 220, size=128))
    mixed_list: List[int] = []
    for _ in range(84):
        mixed_list.append(int(rng.integers(70, 260)))
    for _ in range(32):
        mixed_list.append(int(rng.integers(400, 1400)))
    for _ in range(12):
        mixed_list.append(int(rng.integers(2500, 6000)))
    long_lens = tuple(int(x) for x in rng.integers(2048, 8192, size=64))
    return [
        WorkloadProfile("short_chat_turn", short_lens),
        WorkloadProfile("mixed_zipfian_prod", tuple(mixed_list)),
        WorkloadProfile("long_rag_context", long_lens),
    ]


def run_all_benchmarks(seed: int = 42) -> List[Dict[str, object]]:
    """Run all 2 novel algorithms and 3 falsified baselines across workloads."""
    results: List[Dict[str, object]] = []
    for wl in build_workloads(seed=seed):
        results.append(
            {
                "workload": wl.name,
                "mean_len": float(np.mean(wl.lengths)),
                "alg1": eval_analytical_pareto_bopt(wl),
                "alg2": eval_dual_tier_adaptive_pool(wl),
                "d1_b8": evaluate_static_block(wl, 8, "DeadEnd-D1-Static-B8"),
                "d2_b64": evaluate_static_block(wl, 64, "DeadEnd-D2-Static-B64"),
                "d3_b24": evaluate_static_block(wl, 24, "DeadEnd-D3-Unaligned-B24"),
            }
        )
    return results
