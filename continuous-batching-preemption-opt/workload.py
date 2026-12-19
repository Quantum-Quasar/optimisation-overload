"""Deterministic heavy-tailed bursty arrival workload generator.

Generates realistic vLLM-style serving traces calibrated to the H100-SXM5
1536-block (24,576-token) HBM KV-cache pool:
- Two-state Markov-modulated bursty arrival waves
- Heavy-tailed prompt lengths spanning short (256..1600), medium (1600..2944),
  and long (3840..8192) contexts straddling the exact L* = 3000 crossover
- Heavy-tailed output decode lengths (64..320 tokens = 4..20 KV blocks/req),
  creating authentic KV-cache growth pressure during continuous batching
- Realistic prefix-cache hit ratios (0%, 25%, 50%, 75%) modeling system prompts / RAG
- Strict TTFT and TPOT SLO targets
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

WorkloadRegime = Literal["mixed", "short_burst", "long_burst", "overload"]


@dataclass(frozen=True)
class RequestSpec:
    """Immutable specification of an arriving inference request."""

    req_id: int
    arrival_ms: float
    prompt_tokens: int
    prefix_cached_tokens: int
    output_tokens: int
    ttft_slo_ms: float
    tpot_slo_ms: float

    @property
    def uncached_prompt_tokens(self) -> int:
        return self.prompt_tokens - self.prefix_cached_tokens


def _round_to_block(tokens: int, block_size: int = 16) -> int:
    return max(block_size, ((tokens + block_size - 1) // block_size) * block_size)


def generate_workload(
    num_requests: int = 120,
    seed: int = 42,
    load_factor: float = 0.95,
    regime: WorkloadRegime = "mixed",
    ttft_slo_ms: float = 650.0,
    tpot_slo_ms: float = 40.0,
    block_size: int = 16,
) -> list[RequestSpec]:
    """Generate a deterministic bursty heavy-tailed request trace.

    `load_factor` (rho) scales the mean arrival rate relative to true H100
    1536-block KV-pool throughput capacity (rho = 1.0 is true saturation).
    """
    rng = random.Random(seed)
    requests: list[RequestSpec] = []

    # True calibrated inter-arrival times at rho = 1.0 for 1536-block HBM KV pool
    if regime == "short_burst":
        base_inter_ms = 170.0 / max(load_factor, 0.05)
    elif regime == "long_burst":
        base_inter_ms = 1450.0 / max(load_factor, 0.05)
    elif regime == "overload":
        base_inter_ms = 400.0 / max(load_factor, 0.05)
    else:  # mixed heavy-tailed bursty
        base_inter_ms = 430.0 / max(load_factor, 0.05)

    t_ms = 0.0
    in_burst = True
    burst_remaining = 0

    for i in range(num_requests):
        # Two-state Markov burst modulation (sharp burst waves + recovery troughs)
        if burst_remaining <= 0:
            in_burst = not in_burst if i > 0 else True
            burst_remaining = rng.randint(10, 16) if in_burst else rng.randint(6, 10)
        burst_remaining -= 1

        rate_mult = 3.5 if in_burst else 0.40
        mean_gap = base_inter_ms / rate_mult
        gap = rng.expovariate(1.0 / mean_gap)
        t_ms += gap

        # Heavy-tailed output length (4..20 KV blocks of decode growth per request)
        u_out = rng.random()
        if u_out < 0.60:
            output_len = rng.randint(64, 144)
        else:
            output_len = rng.randint(176, 320)

        if regime == "short_burst":
            prompt_len = _round_to_block(rng.randint(256, 1600), block_size)
            prefix_ratio = rng.choice([0.0, 0.0, 0.25, 0.5])
        elif regime == "long_burst":
            prompt_len = _round_to_block(rng.randint(4096, 8192), block_size)
            prefix_ratio = rng.choice([0.0, 0.0, 0.25])
            output_len = rng.randint(128, 288)
        elif regime == "overload":
            u = rng.random()
            if u < 0.55:
                prompt_len = _round_to_block(rng.randint(384, 1792), block_size)
            elif u < 0.78:
                prompt_len = _round_to_block(rng.randint(1920, 2944), block_size)
            else:
                prompt_len = _round_to_block(rng.randint(3840, 6656), block_size)
            prefix_ratio = rng.choice([0.0, 0.0, 0.5, 0.75])
        else:  # mixed heavy-tailed mixture straddling L* = 3000
            u = rng.random()
            if u < 0.52:
                prompt_len = _round_to_block(rng.randint(256, 1536), block_size)
            elif u < 0.68:
                prompt_len = _round_to_block(rng.randint(1600, 2944), block_size)
            else:
                prompt_len = _round_to_block(rng.randint(3840, 7680), block_size)
            prefix_ratio = rng.choice([0.0, 0.0, 0.5, 0.75])

        prefix_cached = _round_to_block(int(prompt_len * prefix_ratio), block_size) if prefix_ratio > 0 else 0
        prefix_cached = min(prefix_cached, prompt_len - block_size)

        requests.append(
            RequestSpec(
                req_id=i,
                arrival_ms=t_ms,
                prompt_tokens=prompt_len,
                prefix_cached_tokens=prefix_cached,
                output_tokens=output_len,
                ttft_slo_ms=ttft_slo_ms,
                tpot_slo_ms=tpot_slo_ms,
            )
        )

    return requests
