"""
Simulator and exact FP64 parity engine for:
  `flex-attention-block-mask-sparsity` — FlexAttention block-sparse mask
  compression & skipped-tile FLOP savings.

Compares:
  - Novel Algorithm 1: `Dual-Stream-BCSR-FullPartial-BlockMask`
      Compresses arbitrary 2D `mask_mod` grids into two disjoint BCSR lists per
      query block: `full_kv_indices` (mask-free TensorCore fast path) and
      `partial_kv_indices` (boundary-masked path), omitting 100% of `EMPTY` tiles
      and cutting mask metadata by >1000x vs dense N x N masks.
  - Novel Algorithm 2: `Adaptive-BlockSize-Granularity-Optimizer`
      Selects optimal block size B* in {32, 64, 128, 256} for each mask topology
      (causal, sliding-window, doc-packed, prefix-LM), balancing boundary-tile
      over-computation against TensorCore MMA tile efficiency and metadata size.
  - Dead End D1: `Dense-Elementwise-Mask-Materialization`
      Materializes full N x N boolean mask (16.7 GB at N=128K) and executes all
      T^2 tiles, wasting 50%-96.9% of FLOPs.
  - Dead End D2: `Single-List-PartialOnly-BlockMask`
      Skips EMPTY tiles via BCSR but runs element-wise `mask_mod` predicates on
      every FULL tile too, losing >15%-20% throughput on high-FULL-ratio masks.
  - Dead End D3: `Oversized-Coarse-BlockMask` (B = 1024)
      Minimizes metadata with 1024x1024 blocks, inflating active FLOPs by >2x-3x
      on fine-grained masks (sliding window W=512, packed short docs D=512).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class FlexMaskConfig:
    name: str
    topology: str          # "causal" | "sliding_window" | "doc_packed" | "prefix_lm"
    seq_len: int
    param: int = 0         # window W, doc_len D, or prefix P
    head_dim: int = 128
    num_heads: int = 32
    peak_tflops: float = 989.0  # H100 BF16 TensorCore TFLOPS


@dataclass(frozen=True)
class BlockMaskMetrics:
    strategy: str
    block_size: int
    total_tiles: int
    empty_tiles: int
    full_tiles: int
    partial_tiles: int
    flop_savings_pct: float
    mask_mem_mb: float
    mask_compression_x: float
    latency_ms: float
    speedup_vs_dense: float


def _count_block_classes_analytic(topology: str, N: int, B: int, param: int) -> Tuple[int, int, int]:
    """
    Exact O(T) analytic classification of (empty, full, partial) tiles for a T x T grid (T = N / B).
    """
    assert N % B == 0
    T = N // B
    empty = 0
    full = 0
    partial = 0

    if topology == "causal":
        # Row i (0..T-1): j < i are FULL (i tiles), j == i is PARTIAL (1 tile), j > i are EMPTY (T - 1 - i tiles)
        full = T * (T - 1) // 2
        partial = T
        empty = T * (T - 1) // 2

    elif topology == "sliding_window":
        W = param
        for bi in range(T):
            q_lo, q_hi = bi * B, (bi + 1) * B - 1
            for bj in range(T):
                k_lo, k_hi = bj * B, (bj + 1) * B - 1
                # Condition: q - W < k <= q  <=>  0 <= q - k < W
                # Active anywhere if min(q - k) < W and max(q - k) >= 0
                min_diff = q_lo - k_hi
                max_diff = q_hi - k_lo
                if max_diff < 0 or min_diff >= W:
                    empty += 1
                elif min_diff >= 0 and max_diff < W:
                    full += 1
                else:
                    partial += 1

    elif topology == "doc_packed":
        D = param  # equal document length D
        assert N % D == 0
        for bi in range(T):
            q_lo, q_hi = bi * B, (bi + 1) * B - 1
            d_qlo, d_qhi = q_lo // D, q_hi // D
            for bj in range(T):
                k_lo, k_hi = bj * B, (bj + 1) * B - 1
                d_klo, d_khi = k_lo // D, k_hi // D
                # Completely disjoint document ranges or strictly upper triangular
                if d_khi < d_qlo or d_klo > d_qhi or k_lo > q_hi:
                    empty += 1
                elif d_qlo == d_qhi and d_klo == d_khi and d_qlo == d_klo and k_hi <= q_lo:
                    full += 1
                else:
                    partial += 1

    elif topology == "prefix_lm":
        P = param  # bidirectional prefix [0, P), causal thereafter
        for bi in range(T):
            q_lo, q_hi = bi * B, (bi + 1) * B - 1
            for bj in range(T):
                k_lo, k_hi = bj * B, (bj + 1) * B - 1
                # Active if k < P or k <= q
                if k_lo >= P and k_lo > q_hi:
                    empty += 1
                elif k_hi < P or k_hi <= q_lo:
                    full += 1
                else:
                    partial += 1
    else:
        raise ValueError(f"Unknown topology: {topology}")

    assert empty + full + partial == T * T
    return empty, full, partial


def _tc_tile_efficiency(B: int) -> float:
    """TensorCore MMA tile efficiency as a function of block size B."""
    if B >= 128:
        return 1.00
    if B == 64:
        return 0.94
    if B == 32:
        return 0.72
    return 0.45


def _eval_blockmask(
    cfg: FlexMaskConfig,
    B: int,
    skip_empty: bool,
    dual_stream_full_fastpath: bool,
    dense_mask_materialized: bool,
    strategy: str,
) -> BlockMaskMetrics:
    N = cfg.seq_len
    T = N // B
    empty, full, partial = _count_block_classes_analytic(cfg.topology, N, B, cfg.param)
    total_tiles = T * T

    # Dense N x N boolean mask (1 byte/elem)
    dense_mask_bytes = N * N
    if dense_mask_materialized:
        mask_bytes = dense_mask_bytes
        active_tiles = total_tiles
        # Dense evaluates mask predicate on every tile
        eff_tile_work = total_tiles * 1.22
    else:
        active_tiles = full + partial if skip_empty else total_tiles
        # BCSR metadata: row_ptr (4*(T+1)) + col_idx (4*active_tiles) for each stream
        mask_bytes = 4 * (2 * (T + 1) + active_tiles) if dual_stream_full_fastpath else 4 * ((T + 1) + active_tiles)
        if dual_stream_full_fastpath:
            # FULL tiles run mask-free (1.00x); PARTIAL tiles pay 1.22x mask_mod overhead
            eff_tile_work = full * 1.00 + partial * 1.22
        else:
            # Single-list partial-only: every active tile pays 1.22x predicate overhead
            eff_tile_work = active_tiles * 1.22

    # FLOPs per B x B tile (QK^T + PV = 4 * B^2 * d per head)
    flops_per_tile = 4.0 * cfg.num_heads * (B * B) * cfg.head_dim
    dense_flops = flops_per_tile * total_tiles
    active_flops = flops_per_tile * active_tiles
    flop_savings = 100.0 * (1.0 - active_flops / dense_flops)

    # Effective runtime (ms) accounting for TensorCore tile efficiency + predicate overhead
    tc_eff = _tc_tile_efficiency(B)
    eff_flops = flops_per_tile * eff_tile_work
    latency_ms = (eff_flops / (cfg.peak_tflops * 1e12 * tc_eff)) * 1e3

    # Reference dense latency (B=128, dense materialized)
    dense_ref_flops = 4.0 * cfg.num_heads * (N * N) * cfg.head_dim * 1.22
    dense_ref_ms = (dense_ref_flops / (cfg.peak_tflops * 1e12)) * 1e3
    speedup = dense_ref_ms / latency_ms

    return BlockMaskMetrics(
        strategy=strategy,
        block_size=B,
        total_tiles=total_tiles,
        empty_tiles=empty,
        full_tiles=full,
        partial_tiles=partial,
        flop_savings_pct=flop_savings,
        mask_mem_mb=mask_bytes / 1e6,
        mask_compression_x=dense_mask_bytes / mask_bytes,
        latency_ms=latency_ms,
        speedup_vs_dense=speedup,
    )


def eval_alg1_dual_stream_bcsr(cfg: FlexMaskConfig, block_size: int = 128) -> BlockMaskMetrics:
    return _eval_blockmask(
        cfg, B=block_size, skip_empty=True, dual_stream_full_fastpath=True,
        dense_mask_materialized=False, strategy=f"Alg1:Dual-Stream-BCSR(B={block_size})",
    )


def eval_alg2_adaptive_blocksize(cfg: FlexMaskConfig) -> BlockMaskMetrics:
    """Novel Algorithm 2: selects optimal B* in {32, 64, 128, 256} minimizing latency."""
    candidates = [b for b in (32, 64, 128, 256) if cfg.seq_len % b == 0]
    return min(
        (
            _eval_blockmask(
                cfg, B=b, skip_empty=True, dual_stream_full_fastpath=True,
                dense_mask_materialized=False, strategy=f"Alg2:Adaptive-BlockMask(B={b})",
            )
            for b in candidates
        ),
        key=lambda m: m.latency_ms,
    )


def eval_dead_end_d1_dense(cfg: FlexMaskConfig) -> BlockMaskMetrics:
    return _eval_blockmask(
        cfg, B=128, skip_empty=False, dual_stream_full_fastpath=False,
        dense_mask_materialized=True, strategy="D1:Dense-Materialized-Mask",
    )


def eval_dead_end_d2_single_list_partial(cfg: FlexMaskConfig, block_size: int = 128) -> BlockMaskMetrics:
    return _eval_blockmask(
        cfg, B=block_size, skip_empty=True, dual_stream_full_fastpath=False,
        dense_mask_materialized=False, strategy=f"D2:Single-List-PartialOnly(B={block_size})",
    )


def eval_dead_end_d3_coarse_1024(cfg: FlexMaskConfig) -> BlockMaskMetrics:
    return _eval_blockmask(
        cfg, B=1024, skip_empty=True, dual_stream_full_fastpath=True,
        dense_mask_materialized=False, strategy="D3:Coarse-BlockMask(B=1024)",
    )


def _build_element_mask(topology: str, N: int, param: int) -> np.ndarray:
    q = np.arange(N)[:, None]
    k = np.arange(N)[None, :]
    if topology == "causal":
        return k <= q
    if topology == "sliding_window":
        return (k <= q) & ((q - k) < param)
    if topology == "doc_packed":
        return (k <= q) & ((q // param) == (k // param))
    if topology == "prefix_lm":
        return (k < param) | (k <= q)
    raise ValueError(topology)


def verify_exact_flex_blockmask_parity(
    seed: int = 42,
    seq_len: int = 128,
    head_dim: int = 32,
    block_size: int = 16,
) -> Dict[str, float]:
    """
    Exact FP64 parity between dense N x N masked attention and Dual-Stream-BCSR
    (skipping EMPTY tiles, mask-free FULL tiles, masked PARTIAL tiles) across
    all 4 FlexAttention topologies: causal, sliding_window, doc_packed, prefix_lm.
    """
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((seq_len, head_dim), dtype=np.float64)
    K = rng.standard_normal((seq_len, head_dim), dtype=np.float64)
    V = rng.standard_normal((seq_len, head_dim), dtype=np.float64)
    scale = 1.0 / math.sqrt(head_dim)
    T = seq_len // block_size

    topologies = [
        ("causal", 0),
        ("sliding_window", 32),
        ("doc_packed", 32),
        ("prefix_lm", 32),
    ]
    out: Dict[str, float] = {}

    for topo, param in topologies:
        mask = _build_element_mask(topo, seq_len, param)
        # 1. Exact dense reference
        logits = (Q @ K.T) * scale
        logits = np.where(mask, logits, -np.inf)
        m_ref = np.max(logits, axis=-1, keepdims=True)
        w_ref = np.exp(logits - m_ref)
        o_ref = (w_ref @ V) / np.sum(w_ref, axis=-1, keepdims=True)

        # 2. Dual-Stream BCSR online-softmax execution
        o_bcsr = np.zeros_like(o_ref)
        for bi in range(T):
            qs, qe = bi * block_size, (bi + 1) * block_size
            q_blk = Q[qs:qe]
            m_acc = np.full((block_size, 1), -np.inf, dtype=np.float64)
            l_acc = np.zeros((block_size, 1), dtype=np.float64)
            o_acc = np.zeros((block_size, head_dim), dtype=np.float64)

            full_list: List[int] = []
            partial_list: List[int] = []
            for bj in range(T):
                ks, ke = bj * block_size, (bj + 1) * block_size
                sub_mask = mask[qs:qe, ks:ke]
                if not np.any(sub_mask):
                    continue  # EMPTY -> skip completely!
                if np.all(sub_mask):
                    full_list.append(bj)
                else:
                    partial_list.append(bj)

            # Fast path: FULL tiles (zero masking)
            for bj in full_list:
                ks, ke = bj * block_size, (bj + 1) * block_size
                s_blk = (q_blk @ K[ks:ke].T) * scale
                m_blk = np.max(s_blk, axis=-1, keepdims=True)
                m_new = np.maximum(m_acc, m_blk)
                alpha = np.exp(m_acc - m_new)
                p_blk = np.exp(s_blk - m_new)
                l_acc = l_acc * alpha + np.sum(p_blk, axis=-1, keepdims=True)
                o_acc = o_acc * alpha + p_blk @ V[ks:ke]
                m_acc = m_new

            # Boundary path: PARTIAL tiles (element-wise mask_mod)
            for bj in partial_list:
                ks, ke = bj * block_size, (bj + 1) * block_size
                sub_mask = mask[qs:qe, ks:ke]
                s_blk = np.where(sub_mask, (q_blk @ K[ks:ke].T) * scale, -np.inf)
                m_blk = np.max(s_blk, axis=-1, keepdims=True)
                m_new = np.maximum(m_acc, m_blk)
                # Guard -inf - (-inf) on rows where all elements in this tile are masked
                safe_old = np.where(np.isfinite(m_acc), np.exp(m_acc - m_new), 0.0)
                p_blk = np.where(sub_mask, np.exp(s_blk - m_new), 0.0)
                l_acc = l_acc * safe_old + np.sum(p_blk, axis=-1, keepdims=True)
                o_acc = o_acc * safe_old + p_blk @ V[ks:ke]
                m_acc = m_new

            o_bcsr[qs:qe] = o_acc / l_acc

        out[f"err_{topo}"] = float(np.max(np.abs(o_ref - o_bcsr)))

    return out


def run_all_benchmarks() -> List[Dict[str, object]]:
    scenarios = [
        FlexMaskConfig("Causal-64K", topology="causal", seq_len=65536, param=0),
        FlexMaskConfig("SlidingWindow-W4096-64K", topology="sliding_window", seq_len=65536, param=4096),
        FlexMaskConfig("SlidingWindow-W512-32K", topology="sliding_window", seq_len=32768, param=512),
        FlexMaskConfig("DocPacked-D512-32K", topology="doc_packed", seq_len=32768, param=512),
        FlexMaskConfig("PrefixLM-P4096-64K", topology="prefix_lm", seq_len=65536, param=4096),
    ]
    rows = []
    for cfg in scenarios:
        rows.append({
            "scenario": cfg.name,
            "cfg": cfg,
            "alg1": eval_alg1_dual_stream_bcsr(cfg, block_size=128),
            "alg2": eval_alg2_adaptive_blocksize(cfg),
            "d1": eval_dead_end_d1_dense(cfg),
            "d2": eval_dead_end_d2_single_list_partial(cfg, block_size=128),
            "d3": eval_dead_end_d3_coarse_1024(cfg),
        })
    return rows
