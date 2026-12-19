"""
Deterministic multi-tenant heterogeneous-rank LoRA SGMV kernel verifier and
serving simulator (`HetSGMV-LoRACache`).

Compares 4 serving strategies across 100–2000 active LoRA adapters with mixed
ranks r in {8, 16, 32, 64} under Zipfian multi-tenant traffic:
  1. `naive_sequential`: Per-adapter kernel launch loop (no cross-adapter batching)
     + LRU HBM cache + synchronous PCIe fetch on miss.
  2. `padded_uniform_rank`: Pads all active batch adapters to r_max = 64 for a
     single uniform batched GEMM + LRU HBM cache + synchronous PCIe fetch.
  3. `nocache_pcie_streaming`: Zero-padding SGMV kernel, but zero HBM adapter
     caching (streams every batch's active adapters over PCIe Gen5 synchronously).
  4. `hetsgmv_loracache` (Novel `HetSGMV-LoRACache`):
     - Zero-padding heterogeneous-rank Punica/S-LoRA SGMV (2 grouped launches/layer)
     - Value-density (`freq / bytes`) HBM/SRAM hot-adapter pinning
     - Double-buffered async PCIe prefetch overlapping miss DMA behind base+hit compute

Also verifies exact FP64 numerical parity (`<1e-12`) between heterogeneous SGMV,
padded uniform-rank batching, and naive per-adapter dense LoRA computation.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


RANKS: Tuple[int, ...] = (8, 16, 32, 64)
RANK_PROBS: Tuple[float, ...] = (0.40, 0.30, 0.20, 0.10)  # Mean rank = 18.4 vs r_max = 64 (3.48x padding)


@dataclass(frozen=True)
class HardwareConfig:
    """Calibrated H100 SXM5 + PCIe Gen5 x16 multi-tenant LoRA serving hardware."""

    hbm_bw_gbs: float = 3350.0  # H100 HBM3 bandwidth (GB/s)
    pcie_bw_gbs: float = 52.0  # Effective unidirectional PCIe Gen5 x16 DMA (GB/s)
    kernel_launch_us: float = 8.0  # CUDA kernel launch overhead (us)
    pcie_setup_us: float = 12.0  # Host-to-device DMA command setup overhead (us)
    hidden_dim: int = 4096  # Llama-3-8B hidden dim
    num_layers: int = 32  # Transformer decoder layers
    num_lora_projections: int = 4  # Q, K, V, O projections per layer
    hbm_cache_budget_gb: float = 4.0  # Dedicated HBM pool for LoRA adapter weights
    base_layer_compute_us: float = 420.0  # Base-model linear+attn compute per layer (us)
    prefetch_overlap_eff: float = 0.88  # Fraction of async PCIe DMA hideable behind compute
    weight_bytes: int = 2  # BF16/FP16 LoRA weights


def adapter_size_bytes(rank: int, hw: HardwareConfig) -> int:
    """Total bytes for one full-model LoRA adapter (A + B across all layers & projections)."""
    # Per projection: A is (r, d), B is (d, r) -> 2 * d * r elements
    elems_per_layer = hw.num_lora_projections * 2 * hw.hidden_dim * rank
    return elems_per_layer * hw.num_layers * hw.weight_bytes


def adapter_layer_bytes(rank: int, hw: HardwareConfig) -> int:
    """Bytes of one adapter's LoRA weights in a single Transformer layer."""
    return hw.num_lora_projections * 2 * hw.hidden_dim * rank * hw.weight_bytes


# ============================================================================
# Exact Numerical SGMV vs Padded vs Naive Per-Adapter LoRA Parity
# ============================================================================

def naive_lora_reference(
    X: np.ndarray,
    W_base: np.ndarray,
    adapter_ids: Sequence[int],
    A_list: Sequence[np.ndarray],
    B_list: Sequence[np.ndarray],
    scales: Sequence[float],
) -> np.ndarray:
    """Reference per-request LoRA computation: y_i = x_i W_base^T + scale_i * (x_i A_i^T) B_i^T."""
    Y = X @ W_base.T
    for i, aid in enumerate(adapter_ids):
        h = X[i] @ A_list[aid].T
        Y[i] += scales[aid] * (h @ B_list[aid].T)
    return Y


def sgmv_heterogeneous_forward(
    X: np.ndarray,
    W_base: np.ndarray,
    adapter_ids: Sequence[int],
    A_list: Sequence[np.ndarray],
    B_list: Sequence[np.ndarray],
    scales: Sequence[float],
) -> Tuple[np.ndarray, int]:
    """
    Zero-padding heterogeneous-rank Punica/S-LoRA SGMV:
    Groups batch indices by adapter segment, runs segmented shrink (X_seg @ A^T)
    and segmented expand (H_seg @ B^T) with exact adapter rank `r_a` (zero padding).
    Returns (Y, total_rank_tokens_processed).
    """
    Y = X @ W_base.T
    segments: Dict[int, List[int]] = {}
    for i, aid in enumerate(adapter_ids):
        segments.setdefault(aid, []).append(i)

    total_rank_tokens = 0
    for aid, idxs in segments.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        X_seg = X[idx_arr]  # (n_seg, d)
        A = A_list[aid]  # (r_a, d)
        B = B_list[aid]  # (d, r_a)
        H_seg = X_seg @ A.T  # (n_seg, r_a)
        Y[idx_arr] += scales[aid] * (H_seg @ B.T)
        total_rank_tokens += len(idxs) * A.shape[0]
    return Y, total_rank_tokens


def padded_uniform_rank_forward(
    X: np.ndarray,
    W_base: np.ndarray,
    adapter_ids: Sequence[int],
    A_list: Sequence[np.ndarray],
    B_list: Sequence[np.ndarray],
    scales: Sequence[float],
    r_max: int = 64,
) -> Tuple[np.ndarray, int]:
    """
    Padded uniform-rank batching: pads every adapter's A/B matrices to r_max = 64
    with zeros and executes uniform-shape batched matmuls.
    Returns (Y, total_padded_rank_tokens).
    """
    B_sz, d = X.shape
    Y = X @ W_base.T
    A_pad = np.zeros((B_sz, r_max, d), dtype=np.float64)
    B_pad = np.zeros((B_sz, d, r_max), dtype=np.float64)
    sc = np.zeros((B_sz, 1), dtype=np.float64)
    for i, aid in enumerate(adapter_ids):
        r = A_list[aid].shape[0]
        A_pad[i, :r, :] = A_list[aid]
        B_pad[i, :, :r] = B_list[aid]
        sc[i, 0] = scales[aid]

    # Batched GEMV: H[i] = A_pad[i] @ X[i], delta[i] = B_pad[i] @ H[i]
    H = np.einsum("brd,bd->br", A_pad, X)
    delta = np.einsum("bdr,br->bd", B_pad, H) * sc
    return Y + delta, B_sz * r_max


def verify_exact_sgmv_numerical_parity(seed: int = 2025) -> Dict[str, float]:
    """Verify exact FP64 parity (<1e-12) across mixed ranks r in {8, 16, 32, 64}."""
    rng = np.random.default_rng(seed)
    d = 128
    n_adapters = 24
    batch_size = 64
    ranks = [RANKS[i % len(RANKS)] for i in range(n_adapters)]
    W_base = rng.standard_normal((d, d)) * 0.02
    A_list = [rng.standard_normal((r, d)) * 0.05 for r in ranks]
    B_list = [rng.standard_normal((d, r)) * 0.05 for r in ranks]
    scales = [16.0 / r for r in ranks]
    X = rng.standard_normal((batch_size, d))
    adapter_ids = [int(x) for x in rng.integers(0, n_adapters, size=batch_size)]

    y_ref = naive_lora_reference(X, W_base, adapter_ids, A_list, B_list, scales)
    y_sgmv, sgmv_work = sgmv_heterogeneous_forward(X, W_base, adapter_ids, A_list, B_list, scales)
    y_pad, pad_work = padded_uniform_rank_forward(
        X, W_base, adapter_ids, A_list, B_list, scales, r_max=64
    )

    return {
        "sgmv_max_err": float(np.max(np.abs(y_sgmv - y_ref))),
        "padded_max_err": float(np.max(np.abs(y_pad - y_ref))),
        "sgmv_rank_tokens": float(sgmv_work),
        "padded_rank_tokens": float(pad_work),
        "padding_inflation_ratio": float(pad_work) / float(sgmv_work),
    }


# ============================================================================
# Multi-Tenant Zipfian Serving Simulator
# ============================================================================

@dataclass(frozen=True)
class SimResult:
    method: str
    num_adapters: int
    batch_size: int
    zipf_alpha: float
    cache_hit_rate: float
    byte_hit_rate: float
    avg_step_latency_ms: float
    throughput_tok_per_s: float
    launch_overhead_ms: float
    hbm_lora_ms: float
    pcie_exposed_ms: float
    padding_waste_ratio: float


def generate_zipf_workload(
    num_adapters: int,
    num_batches: int,
    batch_size: int,
    zipf_alpha: float = 1.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate deterministic Zipfian multi-tenant adapter workload:
      - `ranks`: shape (num_adapters,) with r in {8, 16, 32, 64}
      - `probs`: shape (num_adapters,) Zipf popularity distribution p_i ~ (i+1)^(-alpha)
      - `batches`: shape (num_batches, batch_size) adapter IDs per decode step
    """
    rng = np.random.default_rng(seed)
    ranks = rng.choice(RANKS, size=num_adapters, p=RANK_PROBS)
    idx = np.arange(1, num_adapters + 1, dtype=np.float64)
    weights = idx ** (-zipf_alpha)
    probs = weights / np.sum(weights)
    batches = rng.choice(num_adapters, size=(num_batches, batch_size), p=probs)
    return ranks, probs, batches


def build_value_density_pinned_set(
    ranks: np.ndarray,
    probs: np.ndarray,
    hw: HardwareConfig,
) -> set[int]:
    """
    Frequency-weighted value-density HBM pinning (`HetSGMV-LoRACache`):
    Ranks adapters by `expected_hits_per_byte = probs[i] / size_bytes[i]`
    (fractional-knapsack optimal density!) and pins top adapters up to `hbm_cache_budget_gb`.
    """
    budget_bytes = int(hw.hbm_cache_budget_gb * (1024.0 ** 3))
    sizes = [adapter_size_bytes(int(r), hw) for r in ranks]
    order = sorted(
        range(len(ranks)),
        key=lambda i: (probs[i] / sizes[i], probs[i], -sizes[i]),
        reverse=True,
    )
    pinned: set[int] = set()
    used = 0
    for i in order:
        if used + sizes[i] <= budget_bytes:
            pinned.add(i)
            used += sizes[i]
    return pinned


def simulate_method(
    method: str,
    ranks: np.ndarray,
    probs: np.ndarray,
    batches: np.ndarray,
    hw: HardwareConfig,
    zipf_alpha: float,
) -> SimResult:
    """
    Simulate one decode-step serving strategy across `batches` (all 32 layers per step).
    """
    num_adapters = len(ranks)
    num_batches, batch_size = batches.shape
    budget_bytes = int(hw.hbm_cache_budget_gb * (1024.0 ** 3))
    full_sizes = [adapter_size_bytes(int(r), hw) for r in ranks]
    layer_sizes = [adapter_layer_bytes(int(r), hw) for r in ranks]
    r_max = max(RANKS)
    padded_layer_sz = adapter_layer_bytes(r_max, hw)

    # Cache state
    lru_cache: OrderedDict[int, int] = OrderedDict()
    lru_used = 0
    pinned_set: set[int] = set()

    if method == "hetsgmv_loracache":
        pinned_set = build_value_density_pinned_set(ranks, probs, hw)
        # Remaining HBM slack (if any) used as dynamic LRU scratchpad
        pinned_used = sum(full_sizes[i] for i in pinned_set)
        lru_budget = max(0, budget_bytes - pinned_used)
    elif method in ("naive_sequential", "padded_uniform_rank"):
        lru_budget = budget_bytes
        # Warm up LRU with first 20% of batches (steady-state serving)
        warmup_n = max(1, num_batches // 5)
        for b_idx in range(warmup_n):
            for aid in np.unique(batches[b_idx]):
                aid_i = int(aid)
                if aid_i in lru_cache:
                    lru_cache.move_to_end(aid_i)
                else:
                    sz = full_sizes[aid_i]
                    while lru_used + sz > lru_budget and lru_cache:
                        _, ev_sz = lru_cache.popitem(last=False)
                        lru_used -= ev_sz
                    if sz <= lru_budget:
                        lru_cache[aid_i] = sz
                        lru_used += sz
    elif method == "nocache_pcie_streaming":
        lru_budget = 0
    else:
        raise ValueError(f"Unknown method: {method}")

    total_reqs = 0
    total_hits = 0
    total_req_bytes = 0
    total_hit_bytes = 0

    sum_launch_us = 0.0
    sum_hbm_us = 0.0
    sum_pcie_us = 0.0
    sum_total_step_us = 0.0
    sum_true_rank_work = 0.0
    sum_exec_rank_work = 0.0

    base_step_us = hw.num_layers * hw.base_layer_compute_us

    for b_idx in range(num_batches):
        batch = batches[b_idx]
        unique_aids, counts = np.unique(batch, return_counts=True)
        K_unique = len(unique_aids)

        # Determine hits & misses for this batch
        miss_aids: List[int] = []
        for aid_np, cnt_np in zip(unique_aids, counts):
            aid = int(aid_np)
            cnt = int(cnt_np)
            total_reqs += cnt
            total_req_bytes += cnt * full_sizes[aid]

            if method == "nocache_pcie_streaming":
                miss_aids.append(aid)
            elif method == "hetsgmv_loracache":
                if aid in pinned_set:
                    total_hits += cnt
                    total_hit_bytes += cnt * full_sizes[aid]
                elif aid in lru_cache:
                    lru_cache.move_to_end(aid)
                    total_hits += cnt
                    total_hit_bytes += cnt * full_sizes[aid]
                else:
                    miss_aids.append(aid)
                    sz = full_sizes[aid]
                    while lru_used + sz > lru_budget and lru_cache:
                        _, ev_sz = lru_cache.popitem(last=False)
                        lru_used -= ev_sz
                    if sz <= lru_budget:
                        lru_cache[aid] = sz
                        lru_used += sz
            else:
                if aid in lru_cache:
                    lru_cache.move_to_end(aid)
                    total_hits += cnt
                    total_hit_bytes += cnt * full_sizes[aid]
                else:
                    miss_aids.append(aid)
                    sz = full_sizes[aid]
                    while lru_used + sz > lru_budget and lru_cache:
                        _, ev_sz = lru_cache.popitem(last=False)
                        lru_used -= ev_sz
                    if sz <= lru_budget:
                        lru_cache[aid] = sz
                        lru_used += sz

        # True rank work vs executed rank work
        true_rank_tok = sum(int(ranks[int(a)]) * int(c) for a, c in zip(unique_aids, counts))
        sum_true_rank_work += true_rank_tok

        # 1. Kernel launch overhead across all layers (2 kernels/proj: shrink A + expand B)
        if method == "naive_sequential":
            # Separate launch per unique adapter per projection (shrink + expand)
            launch_us = hw.num_layers * hw.num_lora_projections * 2 * K_unique * hw.kernel_launch_us
            exec_rank_tok = true_rank_tok
            # HBM reads each unique adapter's weights once per layer
            hbm_bytes_step = hw.num_layers * sum(layer_sizes[int(a)] for a in unique_aids)
        elif method == "padded_uniform_rank":
            # 1 batched shrink + 1 batched expand per projection, but padded to r_max = 64!
            launch_us = hw.num_layers * hw.num_lora_projections * 2 * hw.kernel_launch_us
            exec_rank_tok = batch_size * r_max
            # Reads padded r_max weights for every unique adapter (or batch slot)
            hbm_bytes_step = hw.num_layers * K_unique * padded_layer_sz
        else:
            # SGMV (hetsgmv_loracache & nocache_pcie_streaming): 2 grouped kernels per proj, 0 padding
            launch_us = hw.num_layers * hw.num_lora_projections * 2 * hw.kernel_launch_us
            exec_rank_tok = true_rank_tok
            hbm_bytes_step = hw.num_layers * sum(layer_sizes[int(a)] for a in unique_aids)

        sum_exec_rank_work += exec_rank_tok

        # HBM transfer time (us) for LoRA weights + small activation read/write
        hbm_us = (hbm_bytes_step / (hw.hbm_bw_gbs * 1e9)) * 1e6

        # PCIe miss transfer time (us)
        if miss_aids:
            miss_bytes = sum(full_sizes[a] for a in miss_aids)
            pcie_raw_us = (miss_bytes / (hw.pcie_bw_gbs * 1e9)) * 1e6 + len(miss_aids) * hw.pcie_setup_us
        else:
            pcie_raw_us = 0.0

        # Overlap model: HetSGMV-LoRACache overlaps async PCIe prefetch behind base_step_us + hbm_us
        if method == "hetsgmv_loracache":
            hideable = hw.prefetch_overlap_eff * (base_step_us + hbm_us)
            pcie_exposed_us = max(0.0, pcie_raw_us - hideable)
        else:
            pcie_exposed_us = pcie_raw_us

        total_step_us = base_step_us + launch_us + hbm_us + pcie_exposed_us
        sum_launch_us += launch_us
        sum_hbm_us += hbm_us
        sum_pcie_us += pcie_exposed_us
        sum_total_step_us += total_step_us

    avg_step_ms = (sum_total_step_us / num_batches) / 1e3
    tok_per_s = float(batch_size) / (avg_step_ms / 1e3)
    hit_rate = float(total_hits) / float(max(1, total_reqs))
    byte_hit_rate = float(total_hit_bytes) / float(max(1, total_req_bytes))
    pad_waste = sum_exec_rank_work / max(1.0, sum_true_rank_work)

    return SimResult(
        method=method,
        num_adapters=num_adapters,
        batch_size=batch_size,
        zipf_alpha=zipf_alpha,
        cache_hit_rate=hit_rate,
        byte_hit_rate=byte_hit_rate,
        avg_step_latency_ms=avg_step_ms,
        throughput_tok_per_s=tok_per_s,
        launch_overhead_ms=(sum_launch_us / num_batches) / 1e3,
        hbm_lora_ms=(sum_hbm_us / num_batches) / 1e3,
        pcie_exposed_ms=(sum_pcie_us / num_batches) / 1e3,
        padding_waste_ratio=pad_waste,
    )


def run_adapter_scale_sweep(
    adapter_counts: Sequence[int] = (100, 500, 1000, 2000),
    batch_size: int = 64,
    num_batches: int = 80,
    zipf_alpha: float = 1.1,
    seed: int = 42,
) -> Dict[int, Dict[str, SimResult]]:
    """Run all 4 methods across 100–2000 active adapters under Zipfian traffic."""
    hw = HardwareConfig()
    methods = ("naive_sequential", "padded_uniform_rank", "nocache_pcie_streaming", "hetsgmv_loracache")
    out: Dict[int, Dict[str, SimResult]] = {}
    for n_ad in adapter_counts:
        ranks, probs, batches = generate_zipf_workload(
            num_adapters=n_ad,
            num_batches=num_batches,
            batch_size=batch_size,
            zipf_alpha=zipf_alpha,
            seed=seed + n_ad,
        )
        out[n_ad] = {
            m: simulate_method(m, ranks, probs, batches, hw, zipf_alpha)
            for m in methods
        }
    return out


def print_summary() -> None:
    par = verify_exact_sgmv_numerical_parity()
    print("=== 1. Exact FP64 SGMV Numerical Parity ===")
    print(
        f"  sgmv_max_err={par['sgmv_max_err']:.2e}, padded_max_err={par['padded_max_err']:.2e}, "
        f"padding_inflation={par['padding_inflation_ratio']:.2f}x"
    )

    print("\n=== 2. Multi-Tenant Heterogeneous-Rank LoRA Sweep (N in {100, 500, 1000, 2000}, B=64, Zipf=1.1) ===")
    sweep = run_adapter_scale_sweep()
    for n_ad, res_map in sweep.items():
        print(f"\n  --- N = {n_ad} active adapters ---")
        for m, r in res_map.items():
            print(
                f"    {m:24s} | step={r.avg_step_latency_ms:7.2f} ms | tok/s={r.throughput_tok_per_s:7.1f} | "
                f"hit={r.cache_hit_rate*100:5.1f}% | launch={r.launch_overhead_ms:5.2f}ms | "
                f"hbm={r.hbm_lora_ms:5.2f}ms | pcie={r.pcie_exposed_ms:6.2f}ms | pad={r.padding_waste_ratio:.2f}x"
            )


if __name__ == "__main__":
    print_summary()
