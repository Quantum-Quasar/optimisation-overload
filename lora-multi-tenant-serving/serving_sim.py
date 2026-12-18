"""Deterministic multi-tenant LoRA serving simulator & Novel Algorithm 1 (`RankCoalesce-LoRA` + `CSF-Pin`).

Compares 6 serving policies under identical seeded Zipfian request traces:
  1. `merged_static`: Weight-merged static LoRA (fails with HBM OOM at A >= 2 on 70B).
  2. `per_request_unbatched`: Shared base + per-request BGMV (`B_adapter=1`, no coalescing) + LRU pool.
  3. `punica_sgmv`: Shared base + Punica SGMV with uniform r_max=64 zero-padding + LRU pool.
  4. `slora_unified`: Shared base + S-LoRA unpadded MBGMM + LRU unified HBM pool.
  5. `unbounded_affinity`: Adversarial dead end — strict adapter-affinity batching with unbounded wait slack.
  6. `rank_coalesce_lora`: Novel Algorithm 1 — Rank-Coalesced Affinity Batching under bounded SLO wait slack
     (`delta_max_ms`) paired with `CSF-Pin` (Cost-Size-Frequency predictive adapter pinning).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from models import (
    GPUProfile,
    ModelProfile,
    adapter_swap_time_ms,
    base_step_time_ms,
    generate_heterogeneous_ranks,
    lora_arithmetic_intensity,
    lora_step_time_ms,
    merged_hbm_oom_threshold,
    zipf_probabilities,
)


@dataclass(frozen=True)
class ServingConfig:
    gpu: GPUProfile
    model: ModelProfile
    num_adapters: int
    zipf_skew: float
    num_requests: int = 2000
    arrival_rate_rps: float = 1200.0
    max_batch_tokens: int = 64
    adapter_pool_gb: float = 4.0       # HBM budget reserved for LoRA adapter pool
    dtype_bytes: int = 2               # BF16=2, FP8=1
    slo_wait_slack_ms: float = 12.0    # Bounded coalescing slack for RankCoalesce-LoRA
    affinity_target_batch: int = 16    # Target per-adapter batch for affinity coalescing
    ttft_slo_ms: float = 500.0
    seed: int = 42


@dataclass
class PolicyMetrics:
    policy: str
    oom: bool
    oom_reason: str
    throughput_tok_s: float
    mean_step_ms: float
    mean_lora_ms: float
    mean_swap_ms: float
    mean_wait_ms: float
    p99_ttft_ms: float
    slo_attainment_pct: float
    cache_hit_rate: float
    mean_adapter_batch: float
    effective_lora_ai: float
    padding_waste_x: float
    total_swaps: int
    total_batches: int


class AdapterCachePool:
    """HBM adapter pool supporting either pure LRU or `CSF-Pin` (Cost-Size-Frequency Pinning)."""

    def __init__(
        self,
        capacity_bytes: int,
        adapter_bytes: np.ndarray,
        policy: str = "lru",
        pinned_ids: Optional[List[int]] = None,
    ) -> None:
        self.capacity_bytes = int(capacity_bytes)
        self.adapter_bytes = adapter_bytes
        self.policy = policy
        self.pinned: set[int] = set()
        self.pinned_bytes = 0

        if pinned_ids:
            for aid in pinned_ids:
                sz = int(self.adapter_bytes[aid])
                if self.pinned_bytes + sz <= self.capacity_bytes:
                    self.pinned.add(int(aid))
                    self.pinned_bytes += sz

        self.dynamic_cap = max(0, self.capacity_bytes - self.pinned_bytes)
        self.dynamic_lru: OrderedDict[int, int] = OrderedDict()
        self.dynamic_used = 0
        self.hits = 0
        self.misses = 0

    def access(self, adapter_id: int) -> bool:
        """Return True on HBM hit, False on miss (triggering PCIe H2D swap)."""
        aid = int(adapter_id)
        if aid in self.pinned:
            self.hits += 1
            return True
        if aid in self.dynamic_lru:
            self.dynamic_lru.move_to_end(aid)
            self.hits += 1
            return True

        self.misses += 1
        sz = int(self.adapter_bytes[aid])
        if sz <= self.dynamic_cap:
            while self.dynamic_used + sz > self.dynamic_cap and self.dynamic_lru:
                _, ev_sz = self.dynamic_lru.popitem(last=False)
                self.dynamic_used -= ev_sz
            if self.dynamic_used + sz <= self.dynamic_cap:
                self.dynamic_lru[aid] = sz
                self.dynamic_used += sz
        return False

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return float(self.hits) / total if total > 0 else 1.0


def compute_csf_pinned_adapters(
    gpu: GPUProfile,
    model: ModelProfile,
    ranks: np.ndarray,
    est_probs: np.ndarray,
    pool_capacity_bytes: int,
    pin_fraction: float = 0.85,
    dtype_bytes: int = 2,
) -> List[int]:
    """Compute `CSF-Pin` optimal pinned adapter set via Cost-Size-Frequency density.

    Each adapter a has:
      - Frequency estimate lambda_a (proportional to est_probs[a])
      - Swap latency cost c_swap(a) = swap_fixed_us + M(a) / BW_PCIe
      - HBM size M(a) = lora_bytes(r_a)
    Utility density per HBM byte:
      u(a) = lambda_a * c_swap(a) / M(a) = lambda_a * (swap_fixed_us / M(a) + 1 / BW_PCIe)
    Greedy packing by descending u(a) gives a (1 - max_M / C)-optimal fractional knapsack solution.
    """
    pin_budget = int(pool_capacity_bytes * pin_fraction)
    scored: List[Tuple[float, int, int]] = []
    for aid in range(len(ranks)):
        r = int(ranks[aid])
        sz = model.lora_bytes(r, dtype_bytes)
        swap_ms = adapter_swap_time_ms(gpu, model, r, dtype_bytes)
        density = float(est_probs[aid]) * swap_ms / max(1.0, float(sz))
        scored.append((density, aid, sz))

    scored.sort(key=lambda t: t[0], reverse=True)
    pinned: List[int] = []
    used = 0
    for _, aid, sz in scored:
        if used + sz <= pin_budget:
            pinned.append(aid)
            used += sz
    return pinned


def generate_request_trace(
    cfg: ServingConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic (arrival_times_ms, adapter_ids, adapter_ranks, true_probs)."""
    rng = np.random.default_rng(cfg.seed)
    ranks = generate_heterogeneous_ranks(cfg.num_adapters, seed=cfg.seed + 7)
    probs = zipf_probabilities(cfg.num_adapters, cfg.zipf_skew)
    adapter_ids = rng.choice(cfg.num_adapters, size=cfg.num_requests, p=probs)
    inter_arrivals_ms = rng.exponential(1000.0 / cfg.arrival_rate_rps, size=cfg.num_requests)
    arrival_times_ms = np.cumsum(inter_arrivals_ms)
    return arrival_times_ms, adapter_ids, ranks, probs


def simulate_policy(
    cfg: ServingConfig,
    policy: str,
    trace: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> PolicyMetrics:
    """Run deterministic multi-tenant LoRA serving simulation for one policy."""
    if trace is None:
        trace = generate_request_trace(cfg)
    arrival_times_ms, adapter_ids, ranks, true_probs = trace

    # Check static weight-merged HBM OOM
    if policy == "merged_static":
        max_fit, copy_gb = merged_hbm_oom_threshold(cfg.gpu, cfg.model, cfg.dtype_bytes)
        if cfg.num_adapters > max_fit:
            req_gb = cfg.num_adapters * copy_gb
            return PolicyMetrics(
                policy=policy,
                oom=True,
                oom_reason=(
                    f"HBM OOM: A={cfg.num_adapters} merged copies require {req_gb:.1f} GB > "
                    f"{cfg.gpu.hbm_capacity_gb:.0f} GB ({cfg.gpu.name}); max_fit={max_fit}"
                ),
                throughput_tok_s=0.0,
                mean_step_ms=float("inf"),
                mean_lora_ms=float("inf"),
                mean_swap_ms=0.0,
                mean_wait_ms=float("inf"),
                p99_ttft_ms=float("inf"),
                slo_attainment_pct=0.0,
                cache_hit_rate=0.0,
                mean_adapter_batch=0.0,
                effective_lora_ai=0.0,
                padding_waste_x=1.0,
                total_swaps=0,
                total_batches=0,
            )

    adapter_bytes = np.array(
        [cfg.model.lora_bytes(int(r), cfg.dtype_bytes) for r in ranks],
        dtype=np.int64,
    )
    pool_capacity_bytes = int(cfg.adapter_pool_gb * 1e9)
    max_rank = int(np.max(ranks))

    if policy == "rank_coalesce_lora":
        # Empirical heavy-hitter frequency estimate from a seeded prior telemetry window
        # (independent of the test trace, representing steady-state 5-min EWMA telemetry).
        est_rng = np.random.default_rng(cfg.seed + 999)
        hist_samples = max(5000, 10 * cfg.num_adapters)
        hist_ids = est_rng.choice(cfg.num_adapters, size=hist_samples, p=true_probs)
        counts = np.bincount(hist_ids, minlength=cfg.num_adapters).astype(np.float64)
        est_probs = (counts + 0.1) / (counts.sum() + 0.1 * cfg.num_adapters)
        top_mass = float(np.sort(est_probs)[::-1][: max(1, cfg.num_adapters // 10)].sum())
        pin_frac = 0.85 if top_mass > 0.30 else 0.70
        pinned = compute_csf_pinned_adapters(
            cfg.gpu, cfg.model, ranks, est_probs, pool_capacity_bytes, pin_frac, cfg.dtype_bytes
        )
        cache = AdapterCachePool(pool_capacity_bytes, adapter_bytes, policy="csf_pin", pinned_ids=pinned)
    else:
        cache = AdapterCachePool(pool_capacity_bytes, adapter_bytes, policy="lru")

    n = len(arrival_times_ms)
    cursor = 0
    now_ms = 0.0
    pending: List[Tuple[int, float, int]] = []  # (req_idx, arrival_ms, adapter_id)

    ttfts_ms: List[float] = []
    waits_ms: List[float] = []
    step_times_ms: List[float] = []
    lora_times_ms: List[float] = []
    swap_times_ms: List[float] = []
    adapter_batches: List[int] = []
    ai_samples: List[float] = []
    padded_flops_total = 0.0
    actual_flops_total = 0.0
    total_swaps = 0
    total_batches = 0

    unbounded_horizon_ms = 60_000.0

    def admit_arrivals(up_to_ms: float) -> None:
        nonlocal cursor
        while cursor < n and arrival_times_ms[cursor] <= up_to_ms:
            pending.append((cursor, float(arrival_times_ms[cursor]), int(adapter_ids[cursor])))
            cursor += 1

    while cursor < n or pending:
        if not pending:
            now_ms = max(now_ms, float(arrival_times_ms[cursor]))
            admit_arrivals(now_ms)

        batch: List[Tuple[int, float, int]] = []
        if policy == "unbounded_affinity":
            while True:
                counts_map: Dict[int, List[int]] = {}
                for pos, (_, _, aid) in enumerate(pending):
                    counts_map.setdefault(aid, []).append(pos)
                ready_aid = None
                for aid, positions in counts_map.items():
                    if len(positions) >= cfg.affinity_target_batch:
                        ready_aid = aid
                        break
                if ready_aid is not None:
                    chosen_pos = set(counts_map[ready_aid][: cfg.max_batch_tokens])
                    batch = [pending[p] for p in sorted(chosen_pos)]
                    pending = [item for p, item in enumerate(pending) if p not in chosen_pos]
                    break
                if cursor < n and (arrival_times_ms[cursor] - pending[0][1]) < unbounded_horizon_ms:
                    now_ms = float(arrival_times_ms[cursor])
                    admit_arrivals(now_ms)
                else:
                    oldest_aid = pending[0][2]
                    chosen_pos = set(counts_map[oldest_aid][: cfg.max_batch_tokens])
                    batch = [pending[p] for p in sorted(chosen_pos)]
                    pending = [item for p, item in enumerate(pending) if p not in chosen_pos]
                    break

        elif policy == "rank_coalesce_lora":
            # Bounded-slack coalescing: if queue < max_batch_tokens and oldest request still has
            # slack, wait up to min(oldest_arrival + slo_wait_slack_ms, when queue reaches max_batch_tokens).
            oldest_arr = pending[0][1]
            deadline_ms = oldest_arr + cfg.slo_wait_slack_ms
            if len(pending) < cfg.max_batch_tokens and now_ms < deadline_ms:
                while cursor < n and arrival_times_ms[cursor] <= deadline_ms and len(pending) < cfg.max_batch_tokens:
                    now_ms = float(arrival_times_ms[cursor])
                    admit_arrivals(now_ms)

            # Group pending by (adapter_id, rank_bucket):
            #   1) Starvation guard: adapters containing requests >= 0.8 * slo_wait_slack_ms go first
            #   2) Otherwise prioritize HBM-pinned adapters & largest coalesced groups in same rank bucket
            by_adapter: Dict[int, List[Tuple[int, float, int]]] = {}
            for item in pending:
                by_adapter.setdefault(item[2], []).append(item)

            urgent_aids = sorted(
                [a for a, items in by_adapter.items() if (now_ms - items[0][1]) >= cfg.slo_wait_slack_ms],
                key=lambda a: by_adapter[a][0][1],
            )
            urgent_set = set(urgent_aids)
            other_aids = sorted(
                [a for a in by_adapter if a not in urgent_set],
                key=lambda a: (
                    0 if a in cache.pinned else 1,
                    -len(by_adapter[a]),
                    int(ranks[a]),
                ),
            )

            selected_ids = set()
            for aid in urgent_aids + other_aids:
                for item in by_adapter[aid]:
                    if len(batch) < cfg.max_batch_tokens:
                        batch.append(item)
                        selected_ids.add(item[0])
                    else:
                        break
                if len(batch) >= cfg.max_batch_tokens:
                    break
            pending = [it for it in pending if it[0] not in selected_ids]

        else:
            # FCFS continuous batching (per_request_unbatched, punica_sgmv, slora_unified, merged_static)
            batch = pending[: cfg.max_batch_tokens]
            pending = pending[cfg.max_batch_tokens :]

        total_batches += 1
        b_total = len(batch)
        base_ms = base_step_time_ms(cfg.gpu, cfg.model, b_total, cfg.dtype_bytes)

        adapter_groups: Dict[int, int] = {}
        for _, _, aid in batch:
            adapter_groups[aid] = adapter_groups.get(aid, 0) + 1

        swap_ms = 0.0
        if policy != "merged_static":
            for aid in adapter_groups:
                hit = cache.access(aid)
                if not hit:
                    total_swaps += 1
                    swap_ms += adapter_swap_time_ms(cfg.gpu, cfg.model, int(ranks[aid]), cfg.dtype_bytes)

        lora_ms = 0.0
        if policy == "merged_static":
            lora_ms = 0.0
            for aid, cnt in adapter_groups.items():
                adapter_batches.append(cnt)
                ai_samples.append(lora_arithmetic_intensity(cfg.model, int(ranks[aid]), cnt, cfg.dtype_bytes))
                fl = cnt * cfg.model.lora_flops_per_token(int(ranks[aid]))
                actual_flops_total += fl
                padded_flops_total += fl

        elif policy == "per_request_unbatched":
            for aid, cnt in adapter_groups.items():
                r = int(ranks[aid])
                one_req_ms = lora_step_time_ms(
                    cfg.gpu, cfg.model, r, adapter_batch_size=1,
                    dtype_bytes=cfg.dtype_bytes, launch_count=cfg.model.num_layers * 7,
                )
                lora_ms += cnt * one_req_ms
                for _ in range(cnt):
                    adapter_batches.append(1)
                    ai_samples.append(lora_arithmetic_intensity(cfg.model, r, 1, cfg.dtype_bytes))
                fl = cnt * cfg.model.lora_flops_per_token(r)
                actual_flops_total += fl
                padded_flops_total += fl

        elif policy == "punica_sgmv":
            for aid, cnt in adapter_groups.items():
                r_true = int(ranks[aid])
                lora_ms += lora_step_time_ms(
                    cfg.gpu, cfg.model, max_rank, adapter_batch_size=cnt,
                    dtype_bytes=cfg.dtype_bytes, launch_count=cfg.model.num_layers,
                )
                adapter_batches.append(cnt)
                ai_samples.append(lora_arithmetic_intensity(cfg.model, max_rank, cnt, cfg.dtype_bytes))
                actual_flops_total += cnt * cfg.model.lora_flops_per_token(r_true)
                padded_flops_total += cnt * cfg.model.lora_flops_per_token(max_rank)

        else:
            # slora_unified, unbounded_affinity, rank_coalesce_lora: unpadded MBGMM per rank bucket
            distinct_ranks = len({int(ranks[aid]) for aid in adapter_groups})
            launch_overhead_ms = (distinct_ranks * cfg.model.num_layers * cfg.gpu.kernel_launch_us) * 1e-3
            for aid, cnt in adapter_groups.items():
                r = int(ranks[aid])
                lora_ms += lora_step_time_ms(
                    cfg.gpu, cfg.model, r, adapter_batch_size=cnt,
                    dtype_bytes=cfg.dtype_bytes, launch_count=0,
                )
                adapter_batches.append(cnt)
                ai_samples.append(lora_arithmetic_intensity(cfg.model, r, cnt, cfg.dtype_bytes))
                fl = cnt * cfg.model.lora_flops_per_token(r)
                actual_flops_total += fl
                padded_flops_total += fl
            lora_ms += launch_overhead_ms

        if policy in ("slora_unified", "rank_coalesce_lora"):
            exposed_swap_ms = max(0.0, swap_ms - 0.5 * base_ms)
        else:
            exposed_swap_ms = swap_ms

        step_ms = base_ms + lora_ms + exposed_swap_ms
        finish_ms = now_ms + step_ms

        for _, arr_ms, _ in batch:
            wait = max(0.0, now_ms - arr_ms)
            ttft = finish_ms - arr_ms
            waits_ms.append(wait)
            ttfts_ms.append(ttft)

        step_times_ms.append(step_ms)
        lora_times_ms.append(lora_ms)
        swap_times_ms.append(exposed_swap_ms)

        now_ms = finish_ms
        admit_arrivals(now_ms)

    total_time_s = max(1e-9, (now_ms - float(arrival_times_ms[0])) / 1000.0)
    ttft_arr = np.asarray(ttfts_ms, dtype=np.float64)
    p99_ttft = float(np.percentile(ttft_arr, 99))
    slo_pct = float(np.mean(ttft_arr <= cfg.ttft_slo_ms) * 100.0)

    return PolicyMetrics(
        policy=policy,
        oom=False,
        oom_reason="",
        throughput_tok_s=float(n) / total_time_s,
        mean_step_ms=float(np.mean(step_times_ms)),
        mean_lora_ms=float(np.mean(lora_times_ms)),
        mean_swap_ms=float(np.mean(swap_times_ms)),
        mean_wait_ms=float(np.mean(waits_ms)),
        p99_ttft_ms=p99_ttft,
        slo_attainment_pct=slo_pct,
        cache_hit_rate=1.0 if policy == "merged_static" else cache.hit_rate,
        mean_adapter_batch=float(np.mean(adapter_batches)),
        effective_lora_ai=float(np.mean(ai_samples)),
        padding_waste_x=float(padded_flops_total) / max(1.0, float(actual_flops_total)),
        total_swaps=total_swaps,
        total_batches=total_batches,
    )


def run_belady_cyclic_thrashing_probe(
    gpu: GPUProfile,
    model: ModelProfile,
    pool_adapters: int = 16,
    rank: int = 32,
    cycles: int = 50,
    dtype_bytes: int = 2,
) -> Dict[str, float]:
    """Exact adversarial probe: cyclic scan over W = C + 1 adapters with pool size C.

    Proves LRU hits 0.0% (Belady/cyclic loop thrashing) while static CSF-Pin hits C/(C+1).
    """
    num_adapters = pool_adapters + 1
    ad_size = model.lora_bytes(rank, dtype_bytes)
    adapter_bytes = np.full(num_adapters, ad_size, dtype=np.int64)
    cap_bytes = pool_adapters * ad_size

    lru_pool = AdapterCachePool(cap_bytes, adapter_bytes, policy="lru")
    pin_pool = AdapterCachePool(
        cap_bytes, adapter_bytes, policy="csf_pin", pinned_ids=list(range(pool_adapters))
    )

    total_reqs = num_adapters * cycles
    for step in range(total_reqs):
        aid = step % num_adapters
        lru_pool.access(aid)
        pin_pool.access(aid)

    swap_ms = adapter_swap_time_ms(gpu, model, rank, dtype_bytes)
    return {
        "pool_capacity_adapters": float(pool_adapters),
        "working_set_adapters": float(num_adapters),
        "lru_hit_rate": lru_pool.hit_rate,
        "csf_pin_hit_rate": pin_pool.hit_rate,
        "theoretical_pin_hit_rate": float(pool_adapters) / float(num_adapters),
        "lru_total_swap_ms": float(lru_pool.misses) * swap_ms,
        "csf_pin_total_swap_ms": float(pin_pool.misses) * swap_ms,
        "swap_stall_reduction_x": float(lru_pool.misses) / max(1.0, float(pin_pool.misses)),
    }
