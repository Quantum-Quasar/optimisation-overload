"""Wave 59 Lab 2: Latency- and Queue-Aware Global Anycast LLM Geo-Routing.

Models 4 global GPU regions with WAN RTT matrix, diurnal regional traffic burst,
prefix-cache KV residency, and queue-depth dynamics. Evaluates Joint-RTT-Queue-Prefix
and Power-of-Two-CacheAware-Anycast against Geo-Nearest BGP Anycast,
Global-Least-Queue (NoRTT), and Hash-Sticky-Prefix-Only baselines.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class GeoConfig:
    regions: Tuple[str, ...] = ("us-east", "us-west", "eu-west", "ap-south")
    # Symmetric WAN RTT matrix (ms) between user PoP and GPU region
    rtt_ms: Tuple[Tuple[float, ...], ...] = (
        (12.0, 68.0, 82.0, 215.0),   # us-east
        (68.0, 12.0, 138.0, 185.0),  # us-west
        (82.0, 138.0, 14.0, 145.0),  # eu-west
        (215.0, 185.0, 145.0, 15.0), # ap-south
    )
    # Regional traffic shares (us-east under 2.6x diurnal spike)
    origin_weights: Tuple[float, ...] = (0.56, 0.16, 0.16, 0.12)
    # Per-region prefill capacity (tokens / ms)
    region_cap_tok_per_ms: float = 13.5
    n_requests: int = 3200
    arrival_rate_req_per_s: float = 28.0
    n_prefixes: int = 40
    prefix_hit_speedup: float = 4.0  # Cache hit reduces prefill compute by 4x (75% savings)
    ttft_slo_ms: float = 450.0


@dataclass(frozen=True)
class GeoRequest:
    req_id: int
    arrival_ms: float
    origin_region: int
    prefix_id: int
    prompt_tokens: int
    cache_home_region: int  # Region where this prefix is initially warm


@dataclass(frozen=True)
class GeoMetrics:
    policy: str
    mean_ttft_ms: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    p99_ttft_ms: float
    slo_attainment_pct: float
    prefix_hit_rate_pct: float
    mean_wan_rtt_ms: float
    max_region_util_pct: float


def generate_workload(cfg: GeoConfig, seed: int) -> List[GeoRequest]:
    rng = random.Random(seed)
    # Zipf-like prefix popularity (top prefixes heavily shared)
    prefix_weights = [1.0 / ((i + 1) ** 0.85) for i in range(cfg.n_prefixes)]
    pw_sum = sum(prefix_weights)
    prefix_cdf: List[float] = []
    acc = 0.0
    for w in prefix_weights:
        acc += w / pw_sum
        prefix_cdf.append(acc)

    # Assign each prefix a deterministic initial warm region biased toward origin
    prefix_homes = [i % len(cfg.regions) for i in range(cfg.n_prefixes)]
    # Top 4 hot prefixes live in us-east (0)
    for i in range(min(4, cfg.n_prefixes)):
        prefix_homes[i] = 0

    origin_cdf: List[float] = []
    acc = 0.0
    for w in cfg.origin_weights:
        acc += w
        origin_cdf.append(acc)

    reqs: List[GeoRequest] = []
    t_ms = 0.0
    mean_interarrival_ms = 1000.0 / cfg.arrival_rate_req_per_s
    for i in range(cfg.n_requests):
        t_ms += rng.expovariate(1.0 / mean_interarrival_ms)
        u_o = rng.random()
        origin = len(cfg.regions) - 1
        for r_idx, c in enumerate(origin_cdf):
            if u_o <= c:
                origin = r_idx
                break

        u_p = rng.random()
        pref = cfg.n_prefixes - 1
        for p_idx, c in enumerate(prefix_cdf):
            if u_p <= c:
                pref = p_idx
                break

        prompt_tok = int(rng.gauss(2200, 500))
        prompt_tok = max(512, min(4096, prompt_tok))
        reqs.append(
            GeoRequest(
                req_id=i,
                arrival_ms=t_ms,
                origin_region=origin,
                prefix_id=pref,
                prompt_tokens=prompt_tok,
                cache_home_region=prefix_homes[pref],
            )
        )
    return reqs


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(math.ceil((pct / 100.0) * len(sorted_vals))) - 1
    idx = max(0, min(len(sorted_vals) - 1, idx))
    return sorted_vals[idx]


def simulate_geo_policy(
    policy: str, reqs: Sequence[GeoRequest], cfg: GeoConfig, seed: int
) -> GeoMetrics:
    rng = random.Random(seed + 77)
    n_reg = len(cfg.regions)
    # Regional server free-at time (ms) modeling FIFO prefill queue
    free_at = [0.0] * n_reg
    busy_time = [0.0] * n_reg
    # Regional LRU-like set of warm prefixes (bounded to 18 prefixes per region)
    cache_order: List[List[int]] = [[] for _ in range(n_reg)]
    for p_id in range(cfg.n_prefixes):
        home = 0 if p_id < 4 else (p_id % n_reg)
        if len(cache_order[home]) < 18:
            cache_order[home].append(p_id)

    ttfts: List[float] = []
    wans: List[float] = []
    hits = 0
    slo_ok = 0

    def est_service_ms(req: GeoRequest, r: int) -> Tuple[float, bool]:
        is_hit = req.prefix_id in cache_order[r]
        eff_tokens = req.prompt_tokens / cfg.prefix_hit_speedup if is_hit else float(req.prompt_tokens)
        return eff_tokens / cfg.region_cap_tok_per_ms, is_hit

    def est_ttft_ms(req: GeoRequest, r: int) -> float:
        wan = cfg.rtt_ms[req.origin_region][r]
        q_wait = max(0.0, free_at[r] - (req.arrival_ms + 0.5 * wan))
        svc, _ = est_service_ms(req, r)
        return wan + q_wait + svc

    for req in reqs:
        if policy == "Joint-RTT-Queue-Prefix-Router":
            chosen = min(range(n_reg), key=lambda r: est_ttft_ms(req, r))
        elif policy == "Power-of-Two-CacheAware-Anycast":
            # Probe nearest region + 1 warm/second-nearest candidate (O(1) decentralized)
            nearest = req.origin_region
            warm_regs = [r for r in range(n_reg) if req.prefix_id in cache_order[r] and r != nearest]
            if warm_regs:
                second = min(warm_regs, key=lambda r: cfg.rtt_ms[nearest][r])
            else:
                # Pick lowest-RTT neighbor
                second = min((r for r in range(n_reg) if r != nearest), key=lambda r: cfg.rtt_ms[nearest][r])
            # Also allow a random 3rd probe if both are heavily queued (>150ms)
            cands = [nearest, second]
            if min(est_ttft_ms(req, r) for r in cands) > 220.0:
                rem = [r for r in range(n_reg) if r not in cands]
                if rem:
                    cands.append(rng.choice(rem))
            chosen = min(cands, key=lambda r: est_ttft_ms(req, r))
        elif policy == "Geo-Nearest-BGP-Anycast":
            chosen = req.origin_region
        elif policy == "Global-Least-Queue-NoRTT":
            chosen = min(range(n_reg), key=lambda r: max(0.0, free_at[r] - req.arrival_ms))
        elif policy == "Hash-Sticky-Prefix-Only":
            chosen = req.cache_home_region
        else:
            raise ValueError(f"Unknown policy: {policy}")

        wan = cfg.rtt_ms[req.origin_region][chosen]
        arrive_at_reg = req.arrival_ms + 0.5 * wan
        start_ms = max(arrive_at_reg, free_at[chosen])
        svc_ms, is_hit = est_service_ms(req, chosen)
        finish_ms = start_ms + svc_ms
        free_at[chosen] = finish_ms
        busy_time[chosen] += svc_ms

        # Update regional LRU prefix cache (cap=18)
        if req.prefix_id in cache_order[chosen]:
            cache_order[chosen].remove(req.prefix_id)
        cache_order[chosen].append(req.prefix_id)
        if len(cache_order[chosen]) > 18:
            cache_order[chosen].pop(0)

        ttft = (finish_ms - req.arrival_ms) + 0.5 * wan
        ttfts.append(ttft)
        wans.append(wan)
        if is_hit:
            hits += 1
        if ttft <= cfg.ttft_slo_ms:
            slo_ok += 1

    ttfts.sort()
    horizon = max(1.0, reqs[-1].arrival_ms - reqs[0].arrival_ms)
    max_util = max(100.0 * b / horizon for b in busy_time)
    n = len(reqs)
    return GeoMetrics(
        policy=policy,
        mean_ttft_ms=sum(ttfts) / n,
        p50_ttft_ms=_percentile(ttfts, 50.0),
        p95_ttft_ms=_percentile(ttfts, 95.0),
        p99_ttft_ms=_percentile(ttfts, 99.0),
        slo_attainment_pct=100.0 * slo_ok / n,
        prefix_hit_rate_pct=100.0 * hits / n,
        mean_wan_rtt_ms=sum(wans) / n,
        max_region_util_pct=max_util,
    )


def run_benchmark(seed: int = 42, cfg: GeoConfig | None = None) -> Dict[str, GeoMetrics]:
    cfg = cfg or GeoConfig()
    reqs = generate_workload(cfg, seed=seed)
    policies = [
        "Joint-RTT-Queue-Prefix-Router",
        "Power-of-Two-CacheAware-Anycast",
        "Geo-Nearest-BGP-Anycast",
        "Global-Least-Queue-NoRTT",
        "Hash-Sticky-Prefix-Only",
    ]
    return {p: simulate_geo_policy(p, reqs, cfg, seed=seed) for p in policies}


if __name__ == "__main__":
    res = run_benchmark(seed=42)
    for k, m in res.items():
        print(
            f"{k:34s} | mean={m.mean_ttft_ms:6.1f}ms | p50={m.p50_ttft_ms:5.1f}ms | "
            f"p99={m.p99_ttft_ms:6.1f}ms | SLO={m.slo_attainment_pct:5.1f}% | "
            f"hit={m.prefix_hit_rate_pct:5.1f}% | wan={m.mean_wan_rtt_ms:5.1f}ms | util={m.max_region_util_pct:5.1f}%"
        )
