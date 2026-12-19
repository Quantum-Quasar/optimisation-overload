"""Deterministic microarchitectural & workload simulator for `ZigZag-RingCausal`.

Compares three causal Ring-Attention partitioning & scheduling strategies across
N in {8, 16, 32, 64, 128} GPUs and L in {32K, 64K, 128K, 256K, 512K, 1M}:
  1. `naive_contiguous`: Contiguous token sharding [r*L/N, (r+1)*L/N) -> ~2x imbalance.
  2. `unpacked_striped`: Global static S-stripe sharding (ignores packed doc boundaries).
  3. `zigzag_ring_causal`: Per-document exact ZigZag (for long docs >= 2*N*B_min) +
     LPT quadratic-FLOP bin-balancing (for heterogeneous short/medium packed docs) +
     async double-buffered KV ring P2P overlap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np


@dataclass(frozen=True)
class ClusterSpec:
    """GPU & interconnect parameters (H100-SXM5 NVLink intra-node / 400G IB inter-node)."""

    name: str = "H100-SXM5-Cluster"
    bf16_eff_tflops: float = 750.0  # Sustained FlashAttention-3 causal BF16 TFLOPS/GPU
    nvlink_bw_gbps: float = 450.0  # Unidirectional P2P ring BW for N <= 8 (intra-node)
    ib_bw_gbps: float = 50.0  # Unidirectional 400Gb/s InfiniBand ring BW for N > 8 (inter-node)
    p2p_lat_us: float = 4.0  # Per-hop P2P ring sync latency (us)
    num_q_heads: int = 64
    num_kv_heads: int = 8  # GQA-8 (Llama-3 70B/405B class)
    head_dim: int = 128
    elem_bytes: int = 2  # BF16

    def ring_bw_gbps(self, n_gpus: int) -> float:
        return self.nvlink_bw_gbps if n_gpus <= 8 else self.ib_bw_gbps


DEFAULT_CLUSTER = ClusterSpec()


@dataclass(frozen=True)
class RingResult:
    strategy: str
    n_gpus: int
    seq_len: int
    workload_kind: str
    per_gpu_flops: Tuple[float, ...]
    max_gpu_flops: float
    mean_gpu_flops: float
    imbalance_ratio: float  # max / mean (1.000 = perfect balance)
    compute_bottleneck_ms: float
    comm_per_step_ms: float
    comm_hidden_pct: float
    overhead_ms: float
    total_step_ms: float
    effective_tflops_per_gpu: float


def generate_packed_doc_lengths(
    total_len: int,
    n_gpus: int,
    kind: Literal["single_doc", "heterogeneous_packed", "heavy_tail_packed"] = "heterogeneous_packed",
    seed: int = 2026,
) -> List[int]:
    """Deterministically generate packed document lengths summing exactly to `total_len`."""
    if kind == "single_doc":
        return [total_len]

    rng = np.random.default_rng(seed + total_len + n_gpus * 17)
    docs: List[int] = []
    remaining = total_len

    if kind == "heterogeneous_packed":
        # Realistic LLM pretraining/post-training packed batch:
        # 1 dominant long document (~45% of L) + 2 medium docs (~15% each) + many short docs (512..4096)
        long_doc = (int(total_len * 0.45) // (2 * n_gpus)) * (2 * n_gpus)
        long_doc = max(2 * n_gpus * 64, long_doc)
        if long_doc < remaining:
            docs.append(long_doc)
            remaining -= long_doc

        for frac in (0.16, 0.14):
            med = max(512, (int(total_len * frac) // 256) * 256)
            if med < remaining - 1024:
                docs.append(med)
                remaining -= med

        while remaining > 4096:
            d_len = int(rng.integers(2, 17)) * 256  # 512..4096
            d_len = min(d_len, remaining)
            docs.append(d_len)
            remaining -= d_len
        if remaining > 0:
            docs.append(remaining)
    elif kind == "heavy_tail_packed":
        # Adversarial Zipfian/Pareto packed batch: 1 massive 60% doc + dozens of 256..2048 short docs
        long_doc = (int(total_len * 0.60) // (2 * n_gpus)) * (2 * n_gpus)
        long_doc = max(2 * n_gpus * 64, long_doc)
        if long_doc < remaining:
            docs.append(long_doc)
            remaining -= long_doc
        while remaining > 2048:
            d_len = int(rng.integers(1, 9)) * 256  # 256..2048
            d_len = min(d_len, remaining)
            docs.append(d_len)
            remaining -= d_len
        if remaining > 0:
            docs.append(remaining)
    else:
        raise ValueError(f"Unknown workload kind: {kind}")

    assert sum(docs) == total_len
    return docs


def _causal_block_flops(num_pairs: float, cluster: ClusterSpec) -> float:
    """Convert causal token-pair count to exact forward attention FLOPs (4 * H_q * D per pair)."""
    return num_pairs * 4.0 * cluster.num_q_heads * cluster.head_dim


def _eval_packed_contiguous(docs: List[int], n_gpus: int) -> np.ndarray:
    """Exact causal token-pairs per GPU under naive contiguous sharding of packed stream."""
    total_len = sum(docs)
    shard = total_len / n_gpus
    pairs = np.zeros(n_gpus, dtype=np.float64)

    # Walk each document's interval [doc_start, doc_end) in the packed stream
    pos = 0
    for d_len in docs:
        d_start = pos
        d_end = pos + d_len
        pos = d_end
        # Intersect [d_start, d_end) with each GPU's contiguous interval [r*shard, (r+1)*shard)
        r_start = int(d_start // shard)
        r_end = min(n_gpus - 1, int((d_end - 1) // shard))
        for r in range(r_start, r_end + 1):
            g_start = max(float(d_start), r * shard)
            g_end = min(float(d_end), (r + 1) * shard)
            if g_end <= g_start:
                continue
            # Local offsets within document d: [a, b)
            a = g_start - d_start
            b = g_end - d_start
            # Exact integral of causal pairs for queries in [a, b): int_a^b t dt = (b^2 - a^2) / 2
            pairs[r] += 0.5 * (b * b - a * a)
    return pairs


def _eval_unpacked_striped(docs: List[int], n_gpus: int, stripes_per_gpu: int = 4) -> np.ndarray:
    """Exact causal token-pairs per GPU under global static striped sharding (unaware of doc boundaries)."""
    total_len = sum(docs)
    num_stripes = n_gpus * stripes_per_gpu
    stripe_len = total_len / num_stripes
    pairs = np.zeros(n_gpus, dtype=np.float64)

    pos = 0
    for d_len in docs:
        d_start = pos
        d_end = pos + d_len
        pos = d_end
        s_start = int(d_start // stripe_len)
        s_end = min(num_stripes - 1, int((d_end - 1) // stripe_len))
        for s in range(s_start, s_end + 1):
            r = s % n_gpus
            g_start = max(float(d_start), s * stripe_len)
            g_end = min(float(d_end), (s + 1) * stripe_len)
            if g_end <= g_start:
                continue
            a = g_start - d_start
            b = g_end - d_start
            pairs[r] += 0.5 * (b * b - a * a)
    return pairs


def _eval_zigzag_ring_causal(
    docs: List[int],
    n_gpus: int,
    min_chunk_tokens: int = 128,
) -> Tuple[np.ndarray, int]:
    """Exact causal token-pairs per GPU under `ZigZag-RingCausal`:
      - Long docs (L_d >= 2*N*min_chunk_tokens): exact per-document ZigZag across all N GPUs
        (each GPU gets symmetric pair (r, 2N-1-r) => exact L_d^2 / (2N) pairs per GPU).
      - Short/medium docs: LPT quadratic-FLOP bin-balancing onto local GPUs (0 cross-GPU ring traffic).

    Returns (per_gpu_pairs, num_ring_docs).
    """
    pairs = np.zeros(n_gpus, dtype=np.float64)
    split_threshold = 2 * n_gpus * min_chunk_tokens
    short_docs: List[int] = []
    ring_doc_tokens = 0

    for d_len in docs:
        if d_len >= split_threshold:
            ring_doc_tokens += d_len
            # Exact per-document ZigZag: chunk size B = d_len / (2N)
            # GPU r gets chunk r and chunk (2N-1-r):
            # Integral: 0.5 * ((r+1)^2 - r^2 + (2N-r)^2 - (2N-1-r)^2) * B^2 = 2N * B^2 = d_len^2 / (2N)
            pairs += (d_len * d_len) / (2.0 * n_gpus)
        else:
            short_docs.append(d_len)

    # LPT bin-balancing on quadratic causal work (d_len^2 / 2) for local short/medium docs
    for d_len in sorted(short_docs, reverse=True):
        min_r = int(np.argmin(pairs))
        pairs[min_r] += 0.5 * (d_len * d_len)

    return pairs, ring_doc_tokens


def simulate_ring_attention(
    n_gpus: int,
    seq_len: int,
    strategy: Literal["naive_contiguous", "unpacked_striped", "zigzag_ring_causal"],
    workload_kind: Literal["single_doc", "heterogeneous_packed", "heavy_tail_packed"] = "heterogeneous_packed",
    cluster: ClusterSpec = DEFAULT_CLUSTER,
    stripes_per_gpu: int = 4,
    overlap_enabled: bool = True,
    seed: int = 2026,
) -> RingResult:
    """Simulate one causal Ring-Attention forward pass across N GPUs."""
    docs = generate_packed_doc_lengths(seq_len, n_gpus, kind=workload_kind, seed=seed)

    if strategy == "naive_contiguous":
        pairs = _eval_packed_contiguous(docs, n_gpus)
        tile_oh_factor = 1.0
        extra_overhead_ms = 0.0
    elif strategy == "unpacked_striped":
        pairs = _eval_unpacked_striped(docs, n_gpus, stripes_per_gpu=stripes_per_gpu)
        # Fine striping fragments KV blocks, reducing FlashAttention tile utilization and adding launch/mask overhead
        stripe_tokens = seq_len / (n_gpus * stripes_per_gpu)
        tile_underfill = 1.0 + (0.18 if stripe_tokens < 256 else 0.04 * (stripes_per_gpu / 4.0))
        tile_oh_factor = tile_underfill
        extra_overhead_ms = (stripes_per_gpu * n_gpus * 0.0012)  # Mask/metadata dispatch overhead
    elif strategy == "zigzag_ring_causal":
        pairs, ring_doc_tokens = _eval_zigzag_ring_causal(docs, n_gpus)
        tile_oh_factor = 1.0
        # Tiny 2-chunk permutation metadata cost (~15 us)
        extra_overhead_ms = 0.015
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    per_gpu_flops = _causal_block_flops(pairs, cluster)
    max_flops = float(np.max(per_gpu_flops))
    mean_flops = float(np.mean(per_gpu_flops))
    imbalance = max_flops / mean_flops if mean_flops > 0 else 1.0

    # Compute time on bottleneck GPU across N ring steps (in ms)
    compute_bottleneck_ms = (max_flops / (cluster.bf16_eff_tflops * 1e12)) * 1e3 * tile_oh_factor
    comp_per_step_ms = compute_bottleneck_ms / n_gpus

    # Ring P2P KV transfer per step:
    # ZigZag-RingCausal only circulates ring-split long docs (short packed docs stay 100% local!);
    # naive_contiguous and unpacked_striped must circulate the entire L/N KV shard.
    ring_tokens = ring_doc_tokens if strategy == "zigzag_ring_causal" else seq_len
    kv_shard_bytes = 2.0 * (ring_tokens / n_gpus) * cluster.num_kv_heads * cluster.head_dim * cluster.elem_bytes
    bw_gbps = cluster.ring_bw_gbps(n_gpus)
    comm_per_step_ms = (kv_shard_bytes / (bw_gbps * 1e9)) * 1e3 + (cluster.p2p_lat_us * 1e-3)

    if overlap_enabled:
        # N compute steps overlapped with (N - 1) P2P transfers:
        # Step 0..N-2 take max(comp_per_step_ms, comm_per_step_ms), final step takes comp_per_step_ms
        ring_body_ms = (n_gpus - 1) * max(comp_per_step_ms, comm_per_step_ms) + comp_per_step_ms
        total_comm_ms = (n_gpus - 1) * comm_per_step_ms
        exposed_comm_ms = (n_gpus - 1) * max(0.0, comm_per_step_ms - comp_per_step_ms)
        comm_hidden_pct = 100.0 * (1.0 - exposed_comm_ms / total_comm_ms) if total_comm_ms > 0 else 100.0
    else:
        total_comm_ms = (n_gpus - 1) * comm_per_step_ms
        ring_body_ms = compute_bottleneck_ms + total_comm_ms
        comm_hidden_pct = 0.0

    total_step_ms = ring_body_ms + extra_overhead_ms
    eff_tflops = (mean_flops / (total_step_ms * 1e-3)) / 1e12 if total_step_ms > 0 else 0.0

    return RingResult(
        strategy=strategy,
        n_gpus=n_gpus,
        seq_len=seq_len,
        workload_kind=workload_kind,
        per_gpu_flops=tuple(float(x) for x in per_gpu_flops),
        max_gpu_flops=max_flops,
        mean_gpu_flops=mean_flops,
        imbalance_ratio=imbalance,
        compute_bottleneck_ms=compute_bottleneck_ms,
        comm_per_step_ms=comm_per_step_ms,
        comm_hidden_pct=comm_hidden_pct,
        overhead_ms=extra_overhead_ms,
        total_step_ms=total_step_ms,
        effective_tflops_per_gpu=eff_tflops,
    )


def run_sweep() -> Dict[str, List[Dict[str, object]]]:
    """Run deterministic sweep across N=8..128 GPUs and L=32K..1M for single-doc and packed regimes."""
    configs = [
        (8, 32768),
        (8, 131072),
        (16, 131072),
        (32, 262144),
        (64, 524288),
        (128, 1048576),
    ]
    single_rows: List[Dict[str, object]] = []
    packed_rows: List[Dict[str, object]] = []

    for n, L in configs:
        for target_list, wkind in ((single_rows, "single_doc"), (packed_rows, "heterogeneous_packed")):
            naive = simulate_ring_attention(n, L, "naive_contiguous", wkind)
            strip = simulate_ring_attention(n, L, "unpacked_striped", wkind, stripes_per_gpu=4)
            zz = simulate_ring_attention(n, L, "zigzag_ring_causal", wkind)
            target_list.append(
                {
                    "n_gpus": n,
                    "seq_len": L,
                    "naive_imb": naive.imbalance_ratio,
                    "strip_imb": strip.imbalance_ratio,
                    "zz_imb": zz.imbalance_ratio,
                    "naive_ms": naive.total_step_ms,
                    "strip_ms": strip.total_step_ms,
                    "zz_ms": zz.total_step_ms,
                    "zz_vs_naive_speedup": naive.total_step_ms / zz.total_step_ms,
                    "zz_vs_strip_speedup": strip.total_step_ms / zz.total_step_ms,
                    "zz_comm_hidden_pct": zz.comm_hidden_pct,
                    "zz_eff_tflops": zz.effective_tflops_per_gpu,
                }
            )

    return {"single_doc": single_rows, "heterogeneous_packed": packed_rows}


def format_sweep(sweep: Dict[str, List[Dict[str, object]]]) -> str:
    lines: List[str] = []
    for title, key in (
        ("Single-Document Causal Ring-Attention (N=8..128, L=32K..1M)", "single_doc"),
        ("Heterogeneous Packed-Sequence Causal Ring-Attention (N=8..128, L=32K..1M)", "heterogeneous_packed"),
    ):
        lines.append(f"=== {title} ===")
        lines.append(
            f"{'N':>4} | {'L':>8} | {'Naive Imb':>9} | {'Strip Imb':>9} | {'ZZ Imb':>7} | "
            f"{'Naive ms':>9} | {'Strip ms':>9} | {'ZZ ms':>9} | {'vs Naive':>8} | {'vs Strip':>8} | {'CommHid':>7}"
        )
        for r in sweep[key]:
            lines.append(
                f"{r['n_gpus']:>4} | {r['seq_len']:>8} | {r['naive_imb']:>8.4f}x | {r['strip_imb']:>8.4f}x | "
                f"{r['zz_imb']:>6.4f}x | {r['naive_ms']:>8.3f} | {r['strip_ms']:>8.3f} | {r['zz_ms']:>8.3f} | "
                f"{r['zz_vs_naive_speedup']:>7.3f}x | {r['zz_vs_strip_speedup']:>7.3f}x | {r['zz_comm_hidden_pct']:>6.1f}%"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_sweep(run_sweep()))
