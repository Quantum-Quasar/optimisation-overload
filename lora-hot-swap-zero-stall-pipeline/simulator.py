"""Wave 59 Lab 4: Asynchronous Double-Buffered PCIe/NVLink LoRA Adapter Hot-Swapping.

Models multi-tenant LoRA serving across 64 Zipf-distributed tenant adapters on an
active 70B decode batch. Evaluates DoubleBuffered-AsyncDMA-LoRA-Pipeline and
SLRU-Pinned-Lookahead-Prefetch against Sync-Blocking-Swap-PerStep,
ZeroCache-ColdReload-AllRequests, and SingleBuffer-Async-RaceHazard baselines.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class LoraSwapConfig:
    n_steps: int = 1200
    batch_size: int = 16
    n_tenants: int = 64
    hbm_cache_slots: int = 16          # Hot LoRA slots pinned in HBM
    adapter_size_mb: float = 48.0      # Rank-32 BF16 LoRA adapter across 80 layers
    pcie_bw_gb_s: float = 28.0         # Effective PCIe Gen5 / NVLink H2D bandwidth (GB/s)
    base_decode_ms: float = 14.0       # Base 70B decode step compute time (ms)
    sgmv_compute_ms: float = 0.85      # Batched SGMV LoRA kernel overhead (ms)
    cuda_event_sync_ms: float = 0.015  # Fine-grained CUDA event overhead (ms)
    zipf_alpha: float = 1.05


@dataclass(frozen=True)
class LoraSwapMetrics:
    policy: str
    mean_step_ms: float
    exposed_stall_ms: float
    latency_hidden_pct: float
    throughput_tok_per_s: float
    efficiency_vs_oracle_pct: float
    pcie_gb_transferred: float
    hbm_cache_hit_pct: float
    race_hazards: int


def generate_step_adapters(cfg: LoraSwapConfig, seed: int) -> List[Tuple[int, ...]]:
    """Generate active tenant adapter IDs per decode step with Zipf popularity & session persistence."""
    rng = random.Random(seed)
    weights = [1.0 / ((i + 1) ** cfg.zipf_alpha) for i in range(cfg.n_tenants)]
    w_sum = sum(weights)
    cdf: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / w_sum
        cdf.append(acc)

    def sample_tenant() -> int:
        u = rng.random()
        for idx, c in enumerate(cdf):
            if u <= c:
                return idx
        return cfg.n_tenants - 1

    active = [sample_tenant() for _ in range(cfg.batch_size)]
    trace: List[Tuple[int, ...]] = []
    for _ in range(cfg.n_steps):
        trace.append(tuple(sorted(set(active))))
        for i in range(cfg.batch_size):
            if rng.random() < 0.18:
                active[i] = sample_tenant()
    return trace


def simulate_lora_policy(
    policy: str, trace: Sequence[Tuple[int, ...]], cfg: LoraSwapConfig
) -> LoraSwapMetrics:
    t_load_one_ms = cfg.adapter_size_mb / cfg.pcie_bw_gb_s
    t_compute_ms = cfg.base_decode_ms + cfg.sgmv_compute_ms

    # Pre-warm HBM cache with initial step-0 adapters for steady-state measurement
    hbm_lru: List[int] = list(trace[0])[: cfg.hbm_cache_slots]
    # For SLRU-Pinned, keep frequency-tracked protected segment (10 slots) + 6 probationary LRU
    freq: Dict[int, int] = {a: 2 for a in trace[0]}
    protected: List[int] = list(range(min(10, cfg.hbm_cache_slots)))
    prob_cap = max(1, cfg.hbm_cache_slots - len(protected))
    prob_lru: List[int] = [a for a in trace[0] if a not in protected][:prob_cap]

    total_step_ms = 0.0
    total_stall_ms = 0.0
    total_raw_dma_ms = 0.0
    total_transfers = 0
    total_lookups = 0
    total_hits = 0
    race_hazards = 0

    for adapters in trace:
        misses = 0
        for a in adapters:
            total_lookups += 1
            if policy == "ZeroCache-ColdReload-AllRequests":
                misses += 1
            elif policy == "SLRU-Pinned-Lookahead-Prefetch":
                freq[a] = freq.get(a, 0) + 1
                if a in protected:
                    total_hits += 1
                elif a in prob_lru:
                    total_hits += 1
                    prob_lru.remove(a)
                    prob_lru.append(a)
                else:
                    misses += 1
                    prob_lru.append(a)
                    if len(prob_lru) > prob_cap:
                        prob_lru.pop(0)
            else:
                if a in hbm_lru:
                    total_hits += 1
                    hbm_lru.remove(a)
                    hbm_lru.append(a)
                else:
                    misses += 1
                    hbm_lru.append(a)
                    if len(hbm_lru) > cfg.hbm_cache_slots:
                        hbm_lru.pop(0)

        dma_ms = misses * t_load_one_ms
        total_transfers += misses
        total_raw_dma_ms += dma_ms

        if policy in ("DoubleBuffered-AsyncDMA-LoRA-Pipeline", "SLRU-Pinned-Lookahead-Prefetch"):
            # Steady-state double-buffered overlap: DMA for step t+1 overlaps behind t_compute_ms
            exposed = max(0.0, dma_ms - t_compute_ms)
            step_ms = t_compute_ms + exposed + cfg.cuda_event_sync_ms
        elif policy == "Sync-Blocking-Swap-PerStep":
            exposed = dma_ms
            step_ms = t_compute_ms + exposed
        elif policy == "ZeroCache-ColdReload-AllRequests":
            exposed = dma_ms
            step_ms = t_compute_ms + exposed
        elif policy == "SingleBuffer-Async-RaceHazard":
            exposed = dma_ms + cfg.cuda_event_sync_ms
            step_ms = t_compute_ms + exposed
            race_hazards += 1 if misses > 0 else 0
        else:
            raise ValueError(f"Unknown policy: {policy}")

        total_step_ms += step_ms
        total_stall_ms += exposed

    n = len(trace)
    mean_step = total_step_ms / n
    mean_stall = total_stall_ms / n
    hidden_pct = 100.0 * max(0.0, 1.0 - (total_stall_ms / max(1e-9, total_raw_dma_ms)))
    tps = (cfg.batch_size * 1000.0) / mean_step
    oracle_tps = (cfg.batch_size * 1000.0) / t_compute_ms
    eff_pct = 100.0 * tps / oracle_tps
    pcie_gb = (total_transfers * cfg.adapter_size_mb) / 1024.0
    hit_pct = 100.0 * total_hits / max(1, total_lookups)

    return LoraSwapMetrics(
        policy=policy,
        mean_step_ms=mean_step,
        exposed_stall_ms=mean_stall,
        latency_hidden_pct=hidden_pct,
        throughput_tok_per_s=tps,
        efficiency_vs_oracle_pct=eff_pct,
        pcie_gb_transferred=pcie_gb,
        hbm_cache_hit_pct=hit_pct,
        race_hazards=race_hazards,
    )


def run_benchmark(seed: int = 42, cfg: LoraSwapConfig | None = None) -> Dict[str, LoraSwapMetrics]:
    cfg = cfg or LoraSwapConfig()
    trace = generate_step_adapters(cfg, seed=seed)
    policies = [
        "DoubleBuffered-AsyncDMA-LoRA-Pipeline",
        "SLRU-Pinned-Lookahead-Prefetch",
        "Sync-Blocking-Swap-PerStep",
        "SingleBuffer-Async-RaceHazard",
        "ZeroCache-ColdReload-AllRequests",
    ]
    return {p: simulate_lora_policy(p, trace, cfg) for p in policies}


if __name__ == "__main__":
    res = run_benchmark(seed=42)
    for k, m in res.items():
        print(
            f"{k:38s} | step={m.mean_step_ms:5.2f}ms | stall={m.exposed_stall_ms:5.2f}ms | "
            f"hidden={m.latency_hidden_pct:5.1f}% | tps={m.throughput_tok_per_s:6.1f} | "
            f"eff={m.efficiency_vs_oracle_pct:5.1f}% | hit={m.hbm_cache_hit_pct:5.1f}% | pcie={m.pcie_gb_transferred:6.1f}GB"
        )
