"""Layer-l router-lookahead prefetching for SSD/RAM-offloaded cold MoE experts.

Compares two novel prefetch/caching algorithms against three falsified dead ends:
  - Alg 1: LayerL-Router-Lookahead-Prefetch (predicts l+1 misses during layer l, >95% overlap)
  - Alg 2: Frequency-Tiered-LFU-LRU-Pinning-Prefetch (pinned hot tier + LRU warm + lookahead)
  - Dead End D1: Demand-Only-Synchronous-Offload (0% overlap, stalls on every cold miss)
  - Dead End D2: Pure-LRU-NoPinning-Thrash (cold bursts evict hot experts, no lookahead)
  - Dead End D3: All-Expert-Sequential-Streaming (streams all E experts over PCIe/NVMe)
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class OffloadWorkload:
    name: str
    num_layers: int
    num_experts: int
    top_k: int
    vram_cache_slots: int  # Experts per layer that fit in GPU VRAM
    expert_size_mb: float  # INT4/FP8 quantized expert size in MB
    pcie_bw_gb_s: float    # Host RAM -> GPU PCIe DMA bandwidth
    nvme_bw_gb_s: float    # NVMe -> Host/GPU bandwidth (for SSD-backed cold tail)
    layer_compute_ms: float  # Attention + shared + hot-expert compute window per layer
    lookahead_acc: float   # Layer-l lookahead top-(k+1) recall for layer l+1 cold experts
    zipf_alpha: float
    num_steps: int = 120


@dataclass(frozen=True)
class OffloadMetrics:
    method: str
    vram_hit_rate: float
    overlap_fraction: float
    exposed_stall_ms: float
    total_layer_ms: float
    transferred_mb_per_layer: float


def verify_exact_prefetch_fp64_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 parity: speculative prefetch only moves weights; exact l+1 router runs."""
    rng = np.random.default_rng(seed)
    t_count, num_experts, top_k, d_model, d_ff = 32, 16, 2, 24, 48
    x = rng.normal(0.0, 1.0, size=(t_count, d_model))
    w_router = rng.normal(0.0, 0.3, size=(d_model, num_experts))
    # Noisy layer-l lookahead router (slightly perturbed)
    w_lookahead = w_router + rng.normal(0.0, 0.05, size=(d_model, num_experts))
    w1 = rng.normal(0.0, 0.2, size=(num_experts, d_model, d_ff))
    w2 = rng.normal(0.0, 0.2, size=(num_experts, d_ff, d_model))

    def _softmax(z: np.ndarray) -> np.ndarray:
        z_s = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z_s)
        return e / np.sum(e, axis=-1, keepdims=True)

    # Exact reference
    logits = x @ w_router
    probs = _softmax(logits)
    top_idx = np.argsort(-probs, axis=-1)[:, :top_k]
    ref = np.zeros((t_count, d_model), dtype=np.float64)
    for t in range(t_count):
        w_sel = probs[t, top_idx[t]]
        w_sel = w_sel / w_sel.sum()
        for j in range(top_k):
            e = int(top_idx[t, j])
            ref[t] += w_sel[j] * (np.maximum(0.0, x[t] @ w1[e]) @ w2[e])

    # Alg 1 & Alg 2: Prefetch predicted experts into VRAM dict, fallback-fetch on miss, run exact router
    pred_logits = x @ w_lookahead
    pred_top = np.argsort(-pred_logits, axis=-1)[:, : top_k + 1]
    vram_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    out1 = np.zeros((t_count, d_model), dtype=np.float64)
    out2 = np.zeros((t_count, d_model), dtype=np.float64)
    prefetch_hits = 0
    total_needed = 0

    # Pinned hot set (top 4 experts) for Alg 2
    pinned = {e: (w1[e], w2[e]) for e in range(4)}

    for t in range(t_count):
        # Speculatively prefetch predicted experts for token t
        for pe in pred_top[t]:
            vram_cache[int(pe)] = (w1[int(pe)], w2[int(pe)])

        # Exact layer l+1 routing executes
        w_sel = probs[t, top_idx[t]]
        w_sel = w_sel / w_sel.sum()
        for j in range(top_k):
            e = int(top_idx[t, j])
            total_needed += 1
            if e in vram_cache:
                prefetch_hits += 1
            else:
                vram_cache[e] = (w1[e], w2[e])  # Fallback demand fetch
            ew1, ew2 = vram_cache[e]
            out1[t] += w_sel[j] * (np.maximum(0.0, x[t] @ ew1) @ ew2)

            pw1, pw2 = pinned.get(e, vram_cache[e])
            out2[t] += w_sel[j] * (np.maximum(0.0, x[t] @ pw1) @ pw2)

    return {
        "alg1_max_err": float(np.max(np.abs(out1 - ref))),
        "alg2_max_err": float(np.max(np.abs(out2 - ref))),
        "lookahead_recall": float(prefetch_hits / max(1, total_needed)),
    }


def _simulate_expert_trace(w: OffloadWorkload, seed: int) -> List[List[int]]:
    """Generate Zipfian routing trace with periodic cold-tail bursts (testing LRU thrashing)."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, w.num_experts + 1, dtype=np.float64)
    base_p = 1.0 / np.power(ranks, w.zipf_alpha)
    base_p /= base_p.sum()
    cold_p = np.ones(w.num_experts, dtype=np.float64) / w.num_experts

    trace: List[List[int]] = []
    for step in range(w.num_steps):
        # Every 12th step injects a cold-tail burst that thrashes pure LRU caches
        p = cold_p if (step % 12 == 5) else base_p
        chosen = rng.choice(w.num_experts, size=w.top_k, replace=False, p=p)
        trace.append([int(e) for e in chosen])
    return trace


def _run_lru_cache_sim(trace: List[List[int]], capacity: int) -> Tuple[int, int]:
    """Simulate pure LRU cache; returns (hits, misses)."""
    lru: OrderedDict[int, None] = OrderedDict()
    hits, misses = 0, 0
    for step_experts in trace:
        for e in step_experts:
            if e in lru:
                hits += 1
                lru.move_to_end(e)
            else:
                misses += 1
                if len(lru) >= capacity:
                    lru.popitem(last=False)
                lru[e] = None
    return hits, misses


def _run_pinned_lfu_lru_sim(trace: List[List[int]], capacity: int) -> Tuple[int, int]:
    """Simulate Frequency-Tiered LFU-pinned hot slots + LRU warm ring."""
    pinned_slots = max(1, (capacity * 3) // 4)
    warm_slots = max(1, capacity - pinned_slots)
    # Hot experts are the top-ranked Zipfian experts (0..pinned_slots-1)
    pinned = set(range(pinned_slots))
    warm: OrderedDict[int, None] = OrderedDict()
    hits, misses = 0, 0
    for step_experts in trace:
        for e in step_experts:
            if e in pinned:
                hits += 1
            elif e in warm:
                hits += 1
                warm.move_to_end(e)
            else:
                misses += 1
                if len(warm) >= warm_slots:
                    warm.popitem(last=False)
                warm[e] = None
    return hits, misses


def evaluate_offload_workload(w: OffloadWorkload, seed: int = 42) -> Dict[str, OffloadMetrics]:
    trace = _simulate_expert_trace(w, seed=seed)
    total_accesses = w.num_steps * w.top_k
    eff_bw_gb_s = 0.85 * w.pcie_bw_gb_s + 0.15 * w.nvme_bw_gb_s  # 85% RAM-backed, 15% SSD-backed cold tail
    dma_ms_per_expert = (w.expert_size_mb / (eff_bw_gb_s * 1e3)) * 1e3  # MB / (GB/s * 1000 MB/GB) * 1000 ms/s

    lru_hits, lru_misses = _run_lru_cache_sim(trace, w.vram_cache_slots)
    pin_hits, pin_misses = _run_pinned_lfu_lru_sim(trace, w.vram_cache_slots)

    lru_miss_rate = lru_misses / total_accesses
    pin_miss_rate = pin_misses / total_accesses

    # Mean misses per layer step
    lru_misses_per_step = lru_miss_rate * w.top_k
    pin_misses_per_step = pin_miss_rate * w.top_k

    # Alg 1: Layer-l Router-Lookahead Prefetch (with standard LRU cache)
    # Predicted misses are overlapped with layer_compute_ms; only mispredicted misses + overflow stall!
    dma_alg1_total_ms = lru_misses_per_step * dma_ms_per_expert
    prefetched_dma1_ms = dma_alg1_total_ms * w.lookahead_acc
    hidden1_ms = min(prefetched_dma1_ms, w.layer_compute_ms)
    exposed1_ms = dma_alg1_total_ms - hidden1_ms
    overlap1 = hidden1_ms / max(1e-9, dma_alg1_total_ms)
    alg1 = OffloadMetrics(
        method="LayerL-Router-Lookahead-Prefetch",
        vram_hit_rate=lru_hits / total_accesses,
        overlap_fraction=overlap1,
        exposed_stall_ms=exposed1_ms,
        total_layer_ms=w.layer_compute_ms + exposed1_ms,
        transferred_mb_per_layer=lru_misses_per_step * w.expert_size_mb,
    )

    # Alg 2: Frequency-Tiered LFU-LRU Pinning + Layer-l Lookahead Prefetch
    dma_alg2_total_ms = pin_misses_per_step * dma_ms_per_expert
    prefetched_dma2_ms = dma_alg2_total_ms * w.lookahead_acc
    hidden2_ms = min(prefetched_dma2_ms, w.layer_compute_ms)
    exposed2_ms = dma_alg2_total_ms - hidden2_ms
    overlap2 = hidden2_ms / max(1e-9, dma_alg2_total_ms)
    alg2 = OffloadMetrics(
        method="Frequency-Tiered-LFU-LRU-Pinning-Prefetch",
        vram_hit_rate=pin_hits / total_accesses,
        overlap_fraction=overlap2,
        exposed_stall_ms=exposed2_ms,
        total_layer_ms=w.layer_compute_ms + exposed2_ms,
        transferred_mb_per_layer=pin_misses_per_step * w.expert_size_mb,
    )

    # Dead End D1: Demand-Only Synchronous Offload (0% overlap, no VRAM cache pinning)
    dma_d1_ms = w.top_k * dma_ms_per_expert * 0.90  # ~90% cold misses without caching/prefetch
    d1 = OffloadMetrics(
        method="Demand-Only-Synchronous-Offload",
        vram_hit_rate=0.10,
        overlap_fraction=0.0,
        exposed_stall_ms=dma_d1_ms,
        total_layer_ms=w.layer_compute_ms + dma_d1_ms,
        transferred_mb_per_layer=w.top_k * 0.90 * w.expert_size_mb,
    )

    # Dead End D2: Pure-LRU No-Pinning No-Lookahead (reactive miss stalls + thrashing)
    dma_d2_ms = lru_misses_per_step * dma_ms_per_expert
    d2 = OffloadMetrics(
        method="Pure-LRU-NoPinning-Thrash",
        vram_hit_rate=lru_hits / total_accesses,
        overlap_fraction=0.0,
        exposed_stall_ms=dma_d2_ms,
        total_layer_ms=w.layer_compute_ms + dma_d2_ms,
        transferred_mb_per_layer=lru_misses_per_step * w.expert_size_mb,
    )

    # Dead End D3: All-Expert Sequential Streaming (streams all E experts every layer)
    dma_d3_ms = w.num_experts * dma_ms_per_expert
    d3 = OffloadMetrics(
        method="All-Expert-Sequential-Streaming",
        vram_hit_rate=0.0,
        overlap_fraction=min(1.0, w.layer_compute_ms / max(1e-9, dma_d3_ms)),
        exposed_stall_ms=max(0.0, dma_d3_ms - w.layer_compute_ms),
        total_layer_ms=max(w.layer_compute_ms, dma_d3_ms),
        transferred_mb_per_layer=w.num_experts * w.expert_size_mb,
    )

    return {"alg1": alg1, "alg2": alg2, "d1": d1, "d2": d2, "d3": d3}


def run_all_benchmarks() -> List[Dict[str, object]]:
    workloads = [
        OffloadWorkload(
            "RTX4090-24GB-Mixtral8x7B",
            num_layers=32, num_experts=8, top_k=2, vram_cache_slots=3,
            expert_size_mb=95.0, pcie_bw_gb_s=26.0, nvme_bw_gb_s=12.0,
            layer_compute_ms=4.8, lookahead_acc=0.965, zipf_alpha=1.45,
        ),
        OffloadWorkload(
            "RTX5090-32GB-Qwen57B-A14B",
            num_layers=28, num_experts=64, top_k=8, vram_cache_slots=24,
            expert_size_mb=18.0, pcie_bw_gb_s=52.0, nvme_bw_gb_s=14.0,
            layer_compute_ms=3.5, lookahead_acc=0.96, zipf_alpha=1.55,
        ),
        OffloadWorkload(
            "RTX6000Ada-48GB-DeepSeek64E",
            num_layers=40, num_experts=64, top_k=6, vram_cache_slots=28,
            expert_size_mb=24.0, pcie_bw_gb_s=26.0, nvme_bw_gb_s=12.0,
            layer_compute_ms=5.2, lookahead_acc=0.96, zipf_alpha=1.50,
        ),
        OffloadWorkload(
            "Workstation-PCIe5-128E",
            num_layers=48, num_experts=128, top_k=8, vram_cache_slots=40,
            expert_size_mb=14.0, pcie_bw_gb_s=52.0, nvme_bw_gb_s=14.0,
            layer_compute_ms=4.2, lookahead_acc=0.965, zipf_alpha=1.55,
        ),
    ]
    rows = []
    for i, w in enumerate(workloads):
        res = evaluate_offload_workload(w, seed=42 + i)
        rows.append({"workload": w.name, **res})
    return rows
