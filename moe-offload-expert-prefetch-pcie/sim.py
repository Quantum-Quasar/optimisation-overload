"""Deterministic 100B+ MoE offload simulator (`SpecPrefetch-MoEOffload` vs baselines).

Models a 116B-parameter Sparse MoE (32 layers, 64 experts/layer, top-4 routing, 48 MB/expert
= 98.3 GB routed weights + 18 GB dense/KV = 116.3 GB total) served on 1x H100-80GB GPU with
host DRAM offload across PCIe Gen4 (24 GB/s), PCIe Gen5 (48 GB/s), and CXL 3.1 (96 GB/s).

Compares:
  1. Sync-OnDemand-Offload      : Synchronous DRAM fetch on every routed expert (no HBM cache).
  2. LRU-Only-Cache             : HBM expert cache (C=24/layer) with pure LRU eviction, sync fetch.
  3. Naive-FullLayer-Prefetch   : Prefetches all (E-C)=40 uncached experts of layer l+1 per step.
  4. SpecPrefetch-MoEOffload    : Layer-ahead hidden-state expert predictor (p=0.85) + decayed
                                  LFU/Recency hybrid HBM cache + overlapped async PCIe prefetch.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import json
import numpy as np


@dataclass(frozen=True)
class MoEModelConfig:
    """116B-class Sparse MoE hardware and model parameters."""

    num_layers: int = 32
    experts_per_layer: int = 64
    top_k: int = 4
    expert_size_mb: float = 48.0  # 32 * 64 * 48 MB = 98.3 GB routed + 18 GB dense/KV
    hbm_cache_per_layer: int = 24  # 32 * 24 * 48 MB = 36.9 GB HBM expert cache
    layer_compute_ms: float = 1.60  # Per-layer on-GPU compute time (ms)

    def xfer_ms_per_expert(self, bw_gbps: float) -> float:
        """Transfer time (ms) for 1 expert over interconnect bandwidth `bw_gbps` (GB/s)."""
        return self.expert_size_mb / bw_gbps


@dataclass(frozen=True)
class OffloadMetrics:
    """Aggregated throughput, latency, cache hit rate, and PCIe traffic metrics."""

    policy_name: str
    interconnect: str
    bw_gbps: float
    mean_layer_ms: float
    mean_token_ms: float
    throughput_tok_per_s: float
    hbm_hit_rate: float
    prefetch_hit_rate: float
    exposed_stall_ms_per_layer: float
    pcie_gb_per_token: float
    efficiency_vs_ideal_hbm: float


INTERCONNECTS: dict[str, float] = {
    "PCIe-Gen4": 24.0,
    "PCIe-Gen5": 48.0,
    "CXL-3.1": 96.0,
}


def generate_moe_routing_trace(
    cfg: MoEModelConfig,
    num_tokens: int = 160,
    zipf_alpha: float = 1.30,
    tail_burst_prob: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic `(routed, predicted)` expert traces of shape `(num_tokens, L, top_k)`.

    Routing follows Zipfian expert popularity (`alpha = 1.30`) with occasional one-off
    cold-tail bursts (`tail_burst_prob = 0.15`, simulating rare domain tokens that pollute
    pure LRU caches).
    """
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, cfg.experts_per_layer + 1, dtype=np.float64)
    base_probs = (1.0 / np.power(ranks, zipf_alpha))
    base_probs /= np.sum(base_probs)

    # Per-layer fixed permutation of hot experts
    layer_perms = [rng.permutation(cfg.experts_per_layer) for _ in range(cfg.num_layers)]

    routed = np.empty((num_tokens, cfg.num_layers, cfg.top_k), dtype=np.int64)
    for t in range(num_tokens):
        is_tail_burst = rng.random() < tail_burst_prob
        for l in range(cfg.num_layers):
            perm = layer_perms[l]
            if is_tail_burst:
                # 2 hot + 2 rare cold-tail experts (pollutes pure LRU!)
                hot_picks = rng.choice(perm[:16], size=2, replace=False)
                cold_picks = rng.choice(perm[24:], size=2, replace=False)
                picks = np.concatenate([hot_picks, cold_picks])
            else:
                idx = rng.choice(cfg.experts_per_layer, size=cfg.top_k, replace=False, p=base_probs)
                picks = perm[idx]
            routed[t, l] = picks

    return routed, np.array(layer_perms, dtype=np.int64)


def _generate_predictions(
    routed: np.ndarray,
    num_experts: int,
    accuracy: float,
    seed: int = 999,
) -> np.ndarray:
    """Generate layer-ahead predicted top-k experts with exact per-slot accuracy `accuracy`."""
    rng = np.random.default_rng(seed)
    num_tokens, num_layers, top_k = routed.shape
    preds = routed.copy()
    for t in range(num_tokens):
        for l in range(num_layers):
            truth = set(int(x) for x in routed[t, l])
            for k in range(top_k):
                if rng.random() >= accuracy:
                    # Misprediction: sample an expert outside ground truth
                    cand = int(rng.integers(0, num_experts))
                    while cand in truth:
                        cand = (cand + 1) % num_experts
                    preds[t, l, k] = cand
    return preds


def _simulate_policy(
    cfg: MoEModelConfig,
    routed: np.ndarray,
    preds: np.ndarray,
    interconnect: str,
    bw_gbps: float,
    policy: str,
    policy_label: str | None = None,
) -> OffloadMetrics:
    num_tokens, num_layers, top_k = routed.shape
    t_xfer = cfg.xfer_ms_per_expert(bw_gbps)
    t_comp = cfg.layer_compute_ms
    cap = cfg.hbm_cache_per_layer
    label = policy if policy_label is None else policy_label

    # Per-layer cache structures
    lru_caches: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(num_layers)]
    # Hybrid LFU/Recency cache: track frequency + last_seen per expert, plus hot-pinning
    hyb_sets: list[set[int]] = [set() for _ in range(num_layers)]
    hyb_freq: list[np.ndarray] = [
        np.zeros(cfg.experts_per_layer, dtype=np.float64) for _ in range(num_layers)
    ]
    hyb_last: list[np.ndarray] = [
        np.full(cfg.experts_per_layer, -1, dtype=np.int64) for _ in range(num_layers)
    ]

    # Warm-start caches on first 20 tokens (not counted in steady-state metrics)
    warmup_tokens = 20
    total_accesses = 0
    total_hbm_hits = 0
    total_prefetched_hits = 0
    total_misses_before_pf = 0
    total_stall_ms = 0.0
    total_layer_ms = 0.0
    total_pcie_mb = 0.0

    for t in range(num_tokens):
        measure = t >= warmup_tokens
        for l in range(num_layers):
            active = [int(x) for x in routed[t, l]]
            next_l = (l + 1) % num_layers
            next_t = t if (l + 1) < num_layers else min(t + 1, num_tokens - 1)
            next_pred = [int(x) for x in preds[next_t, next_l]]

            if policy == "Sync-OnDemand-Offload":
                hits = 0
                misses = top_k
                stall = misses * t_xfer
                pcie_mb = misses * cfg.expert_size_mb
                pf_hits = 0

            elif policy == "LRU-Only-Cache":
                cache = lru_caches[l]
                hits = 0
                misses = 0
                for e in active:
                    if e in cache:
                        hits += 1
                        cache.move_to_end(e)
                    else:
                        misses += 1
                        if len(cache) >= cap:
                            cache.popitem(last=False)
                        cache[e] = 1
                assert len(cache) <= cap
                stall = misses * t_xfer
                pcie_mb = misses * cfg.expert_size_mb
                pf_hits = 0

            elif policy == "Naive-FullLayer-Prefetch":
                # Prefetch all (E - C) uncached experts of layer l+1 every layer-step
                uncached_count = cfg.experts_per_layer - cap
                t_pf = uncached_count * t_xfer
                stall = max(0.0, t_pf - t_comp)
                pcie_mb = uncached_count * cfg.expert_size_mb
                hits = min(top_k, cap)
                misses = top_k - hits
                pf_hits = misses

            elif policy == "SpecPrefetch-MoEOffload":
                # Step 1: Check HBM cache (pinned + recently prefetched) for current layer `l`
                cset = hyb_sets[l]
                freq = hyb_freq[l]
                last = hyb_last[l]
                # Mild periodic decay so LFU adapts to domain shifts
                if t % 40 == 0 and t > 0:
                    freq *= 0.85

                # Previous layer's async prefetch for layer `l` already ran during layer `l-1`
                prev_pred = [int(x) for x in preds[t, l]]
                pf_candidates = [e for e in prev_pred if e not in cset]
                pf_set = set(pf_candidates)
                t_pf = len(pf_candidates) * t_xfer
                pf_overflow_stall = max(0.0, t_pf - t_comp)

                hits = 0
                pf_hits = 0
                sync_misses = 0
                for e in active:
                    freq[e] += 1.0
                    last[e] = t
                    if e in cset:
                        hits += 1
                    elif e in pf_set:
                        pf_hits += 1
                    else:
                        sync_misses += 1

                # Update hybrid LFU/Recency cache for layer `l` (strictly <= cap)
                # Frequency-gated admission: only evict lowest-score victim if incoming expert's
                # decayed LFU score >= victim's score (prevents one-off tail bursts from evicting hot experts!)
                for e in active:
                    if e not in cset:
                        if len(cset) < cap:
                            cset.add(e)
                        else:
                            # Hybrid score = freq + 0.05 * recency_bonus
                            victim = min(
                                cset,
                                key=lambda v: (freq[v] + 0.02 * max(0, 10 - (t - int(last[v]))), int(last[v])),
                            )
                            if freq[e] >= freq[victim]:
                                cset.remove(victim)
                                cset.add(e)
                assert len(cset) <= cap

                misses = pf_hits + sync_misses
                stall = pf_overflow_stall + sync_misses * t_xfer
                pcie_mb = (len(pf_candidates) + sync_misses) * cfg.expert_size_mb

            else:
                raise ValueError(f"Unknown policy: {policy}")

            if measure:
                total_accesses += top_k
                total_hbm_hits += hits
                total_misses_before_pf += misses
                total_prefetched_hits += pf_hits
                total_stall_ms += stall
                total_layer_ms += t_comp + stall
                total_pcie_mb += pcie_mb

    measured_tokens = num_tokens - warmup_tokens
    measured_layers = measured_tokens * num_layers
    mean_layer = total_layer_ms / float(measured_layers)
    mean_token = mean_layer * float(num_layers)
    tps = 1000.0 / mean_token
    ideal_token_ms = t_comp * float(num_layers)
    ideal_tps = 1000.0 / ideal_token_ms

    return OffloadMetrics(
        policy_name=label,
        interconnect=interconnect,
        bw_gbps=bw_gbps,
        mean_layer_ms=mean_layer,
        mean_token_ms=mean_token,
        throughput_tok_per_s=tps,
        hbm_hit_rate=total_hbm_hits / float(max(1, total_accesses)),
        prefetch_hit_rate=total_prefetched_hits / float(max(1, total_misses_before_pf)),
        exposed_stall_ms_per_layer=total_stall_ms / float(measured_layers),
        pcie_gb_per_token=(total_pcie_mb / float(measured_tokens)) / 1000.0,
        efficiency_vs_ideal_hbm=tps / ideal_tps,
    )


def run_simulation(seed: int = 42) -> dict:
    """Run full deterministic 4-way benchmark across PCIe Gen4, PCIe Gen5, and CXL 3.1."""
    cfg = MoEModelConfig()
    routed, _ = generate_moe_routing_trace(cfg, num_tokens=160, zipf_alpha=1.30, tail_burst_prob=0.15, seed=seed)
    preds_85 = _generate_predictions(routed, cfg.experts_per_layer, accuracy=0.85, seed=seed + 100)
    preds_25 = _generate_predictions(routed, cfg.experts_per_layer, accuracy=0.25, seed=seed + 200)

    by_interconnect: dict[str, list[dict]] = {}
    for ic_name, bw in INTERCONNECTS.items():
        rows = [
            _simulate_policy(cfg, routed, preds_85, ic_name, bw, "Sync-OnDemand-Offload"),
            _simulate_policy(cfg, routed, preds_85, ic_name, bw, "LRU-Only-Cache"),
            _simulate_policy(cfg, routed, preds_85, ic_name, bw, "Naive-FullLayer-Prefetch"),
            _simulate_policy(cfg, routed, preds_85, ic_name, bw, "SpecPrefetch-MoEOffload"),
        ]
        by_interconnect[ic_name] = [asdict(r) for r in rows]

    # Graveyard probes at nominal PCIe Gen5 (48 GB/s)
    gen5 = {r["policy_name"]: r for r in by_interconnect["PCIe-Gen5"]}
    gen4 = {r["policy_name"]: r for r in by_interconnect["PCIe-Gen4"]}

    low_acc = asdict(
        _simulate_policy(
            cfg,
            routed,
            preds_25,
            "PCIe-Gen5",
            INTERCONNECTS["PCIe-Gen5"],
            "SpecPrefetch-MoEOffload",
            policy_label="SpecPrefetch-LowAcc-25pct",
        )
    )

    ideal_tps = 1000.0 / (cfg.layer_compute_ms * cfg.num_layers)
    return {
        "model": {
            "num_layers": cfg.num_layers,
            "experts_per_layer": cfg.experts_per_layer,
            "top_k": cfg.top_k,
            "expert_size_mb": cfg.expert_size_mb,
            "total_routed_gb": round(cfg.num_layers * cfg.experts_per_layer * cfg.expert_size_mb / 1000.0, 2),
            "hbm_cache_per_layer": cfg.hbm_cache_per_layer,
            "ideal_all_in_hbm_tok_per_s": round(ideal_tps, 2),
        },
        "interconnect_sweep": by_interconnect,
        "graveyard_probes": {
            "G1_naive_full_layer_prefetch": {
                "naive_tps_gen5": gen5["Naive-FullLayer-Prefetch"]["throughput_tok_per_s"],
                "spec_tps_gen5": gen5["SpecPrefetch-MoEOffload"]["throughput_tok_per_s"],
                "naive_pcie_gb_per_tok": gen5["Naive-FullLayer-Prefetch"]["pcie_gb_per_token"],
                "spec_pcie_gb_per_tok": gen5["SpecPrefetch-MoEOffload"]["pcie_gb_per_token"],
                "slowdown_vs_spec": gen5["SpecPrefetch-MoEOffload"]["throughput_tok_per_s"]
                / gen5["Naive-FullLayer-Prefetch"]["throughput_tok_per_s"],
            },
            "G2_low_accuracy_predictor_25pct": {
                "low_acc_tps": low_acc["throughput_tok_per_s"],
                "high_acc_tps": gen5["SpecPrefetch-MoEOffload"]["throughput_tok_per_s"],
                "low_acc_stall_ms": low_acc["exposed_stall_ms_per_layer"],
                "high_acc_stall_ms": gen5["SpecPrefetch-MoEOffload"]["exposed_stall_ms_per_layer"],
                "low_acc_pcie_gb_per_tok": low_acc["pcie_gb_per_token"],
                "high_acc_pcie_gb_per_tok": gen5["SpecPrefetch-MoEOffload"]["pcie_gb_per_token"],
                "stall_inflation": low_acc["exposed_stall_ms_per_layer"]
                / max(gen5["SpecPrefetch-MoEOffload"]["exposed_stall_ms_per_layer"], 1e-9),
            },
            "G3_lru_only_cache_pollution": {
                "lru_hit_rate": gen5["LRU-Only-Cache"]["hbm_hit_rate"],
                "hyb_hit_rate": gen5["SpecPrefetch-MoEOffload"]["hbm_hit_rate"],
                "lru_tps_gen5": gen5["LRU-Only-Cache"]["throughput_tok_per_s"],
                "spec_tps_gen5": gen5["SpecPrefetch-MoEOffload"]["throughput_tok_per_s"],
                "hit_rate_gap_pp": (
                    gen5["SpecPrefetch-MoEOffload"]["hbm_hit_rate"] - gen5["LRU-Only-Cache"]["hbm_hit_rate"]
                )
                * 100.0,
            },
            "G4_pcie_gen4_hiding_wall": {
                "gen4_xfer_ms": cfg.xfer_ms_per_expert(INTERCONNECTS["PCIe-Gen4"]),
                "layer_compute_ms": cfg.layer_compute_ms,
                "gen4_spec_tps": gen4["SpecPrefetch-MoEOffload"]["throughput_tok_per_s"],
                "gen5_spec_tps": gen5["SpecPrefetch-MoEOffload"]["throughput_tok_per_s"],
                "gen4_efficiency_vs_ideal": gen4["SpecPrefetch-MoEOffload"]["efficiency_vs_ideal_hbm"],
                "gen5_efficiency_vs_ideal": gen5["SpecPrefetch-MoEOffload"]["efficiency_vs_ideal_hbm"],
            },
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_simulation(seed=42), indent=2))
