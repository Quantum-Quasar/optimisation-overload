"""Wave 54 Lab 5: Closed-Form Optimal Chunk-Size Tuner for Chunked Prefill.

Models a fused chunked-prefill + piggybacked-decode engine on an H100-80GB GPU
balancing Tensor Core saturation (ridge point M_ridge=576 tokens) against
prefix-dependent quadratic attention latency and interactive ITL SLO (45 ms).

Novel algorithms:
  1. ClosedForm-PrefixAware-QuadTuner (exact positive root of prefix-offset
     quadratic step-latency equation -> 0.0% ITL SLO violations + near-peak
     Tensor Core saturation + minimal ITL jitter)
  2. RidgePinned-SlackAware-Tuner (O(1) linearized upper-bound tuner pinned
     above the Tensor Core ridge whenever prefix-offset SLO slack permits)

Falsified dead-end baselines:
  3. Fixed-Large-Chunk-2048 (saturates early, violates ITL SLO on >50% of steps
     once prefix offset P grows)
  4. Fixed-Tiny-Chunk-128 (under-utilizes Tensor Cores below ridge -> >3x TTFT
     inflation)
  5. NonChunked-Atomic-Prefill (catastrophic >300 ms p99 ITL stall)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List
import numpy as np


@dataclass(frozen=True)
class ChunkHWConfig:
    t_weight_ms: float = 12.0         # HBM weight-load floor per step
    tc_tok_per_ms: float = 48.0       # Tensor Core linear-layer ceiling (48K tok/s -> ridge=576)
    c_attn_ms: float = 1.6e-6         # quadratic attention cost per (C * (P + C/2)) token-pair
    c_kv_dec_ms: float = 0.22         # per-decode-stream KV attention cost
    t_overhead_ms: float = 1.5        # scheduler/kernel launch overhead
    itl_slo_ms: float = 45.0          # target interactive ITL SLO
    decode_batch: int = 24            # concurrent active decode streams
    min_chunk: int = 64
    max_chunk: int = 2048


@dataclass
class ChunkPolicyMetrics:
    name: str
    total_prefill_tokens: int
    total_steps: int
    mean_prefill_ttft_ms: float
    mean_itl_ms: float
    p99_itl_ms: float
    itl_jitter_std_ms: float
    itl_slo_violation_pct: float
    mean_tc_utilization_pct: float
    token_conservation_exact: bool


def step_latency_ms(chunk_c: int, prefix_p: int, decode_b: int, cfg: ChunkHWConfig) -> float:
    """Exact roofline + prefix-offset quadratic attention step latency."""
    total_toks = chunk_c + decode_b
    t_lin = max(cfg.t_weight_ms, total_toks / cfg.tc_tok_per_ms)
    t_attn_pref = cfg.c_attn_ms * chunk_c * (prefix_p + 0.5 * chunk_c)
    t_attn_dec = cfg.c_kv_dec_ms * decode_b
    return t_lin + t_attn_pref + t_attn_dec + cfg.t_overhead_ms


def closed_form_quad_chunk(prefix_p: int, decode_b: int, cfg: ChunkHWConfig) -> int:
    """Exact closed-form positive root C*(P, B_d) keeping step_latency_ms <= itl_slo_ms."""
    # Safety margin 0.5 ms to keep 0.0% violations with integer flooring
    target = cfg.itl_slo_ms - 0.5
    budget = target - cfg.c_kv_dec_ms * decode_b - cfg.t_overhead_ms
    if budget <= cfg.t_weight_ms:
        return cfg.min_chunk

    a = 1.0 / cfg.tc_tok_per_ms
    c_a = cfg.c_attn_ms

    # Case 1: Linear-bound regime (C + B_d >= M_ridge => t_lin = a*(C + B_d))
    # 0.5*c_a*C^2 + (a + c_a*P)*C + (a*B_d - budget) <= 0
    b_coef = a + c_a * prefix_p
    rhs = budget - a * decode_b
    if rhs <= 0.0:
        c_lin = cfg.min_chunk
    else:
        disc = b_coef * b_coef + 2.0 * c_a * rhs
        c_lin = int(math.floor((-b_coef + math.sqrt(disc)) / c_a))

    # Case 2: Weight-floor regime (C + B_d <= M_ridge => t_lin = t_weight_ms)
    # 0.5*c_a*C^2 + (c_a*P)*C <= budget - t_weight_ms
    rhs_w = budget - cfg.t_weight_ms
    if rhs_w <= 0.0:
        c_wt = cfg.min_chunk
    else:
        b_w = c_a * prefix_p
        disc_w = b_w * b_w + 2.0 * c_a * rhs_w
        c_wt = int(math.floor((-b_w + math.sqrt(disc_w)) / c_a))

    # Since t_lin = max(t_weight, a*(C+B_d)), valid C must satisfy BOTH constraints
    c_opt = min(c_lin, c_wt)
    c_opt = max(cfg.min_chunk, min(cfg.max_chunk, c_opt))
    # Verify exact integer ceiling (at most 1 step adjustment if rounding boundary)
    while c_opt > cfg.min_chunk and step_latency_ms(c_opt, prefix_p, decode_b, cfg) > cfg.itl_slo_ms:
        c_opt -= 1
    return c_opt


def ridge_pinned_slack_chunk(prefix_p: int, decode_b: int, cfg: ChunkHWConfig) -> int:
    """Fast O(1) linearized upper-bound tuner balancing ridge saturation and SLO slack."""
    target = cfg.itl_slo_ms - 1.5
    budget = target - cfg.c_kv_dec_ms * decode_b - cfg.t_overhead_ms
    a = 1.0 / cfg.tc_tok_per_ms
    # Linearize quadratic term at conservative C_est = 640
    eff_per_tok = a + cfg.c_attn_ms * (prefix_p + 320.0)
    c_est = int(math.floor(max(0.0, budget - max(cfg.t_weight_ms, a * decode_b) * 0.15) / eff_per_tok))
    c_est = max(cfg.min_chunk, min(1400, c_est))
    # Guarantee exact SLO compliance
    while c_est > cfg.min_chunk and step_latency_ms(c_est, prefix_p, decode_b, cfg) > cfg.itl_slo_ms:
        c_est = max(cfg.min_chunk, int(c_est * 0.92))
    return c_est


def generate_prefill_prompts(seed: int = 42) -> List[int]:
    """Generate 16 long-context prefill prompts spanning 8K to 24K tokens."""
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.integers(8192, 24576, size=16)]


def simulate_tuner(name: str, prompts: List[int], cfg: ChunkHWConfig) -> ChunkPolicyMetrics:
    ridge = cfg.t_weight_ms * cfg.tc_tok_per_ms  # 576 tokens
    step_itls: List[float] = []
    tc_utils: List[float] = []
    ttfts: List[float] = []
    total_tokens_processed = 0
    total_expected_tokens = sum(prompts)

    for L in prompts:
        prefix = 0
        prompt_time_ms = 0.0
        while prefix < L:
            rem = L - prefix
            if name == "ClosedForm-PrefixAware-QuadTuner":
                c = min(rem, closed_form_quad_chunk(prefix, cfg.decode_batch, cfg))
            elif name == "RidgePinned-SlackAware-Tuner":
                c = min(rem, ridge_pinned_slack_chunk(prefix, cfg.decode_batch, cfg))
            elif name == "Fixed-Large-Chunk-2048":
                c = min(rem, 2048)
            elif name == "Fixed-Tiny-Chunk-128":
                c = min(rem, 128)
            elif name == "NonChunked-Atomic-Prefill":
                c = rem
            else:
                raise ValueError(f"Unknown tuner: {name}")

            dt = step_latency_ms(c, prefix, cfg.decode_batch, cfg)
            step_itls.append(dt)
            tc_utils.append(100.0 * min(1.0, (c + cfg.decode_batch) / ridge))
            prompt_time_ms += dt
            prefix += c
            total_tokens_processed += c
        ttfts.append(prompt_time_ms)

    arr = np.array(step_itls, dtype=float)
    viol_pct = 100.0 * float(np.mean(arr > cfg.itl_slo_ms))
    return ChunkPolicyMetrics(
        name=name,
        total_prefill_tokens=total_tokens_processed,
        total_steps=len(step_itls),
        mean_prefill_ttft_ms=float(np.mean(ttfts)),
        mean_itl_ms=float(np.mean(arr)),
        p99_itl_ms=float(np.percentile(arr, 99)),
        itl_jitter_std_ms=float(np.std(arr)),
        itl_slo_violation_pct=viol_pct,
        mean_tc_utilization_pct=float(np.mean(tc_utils)),
        token_conservation_exact=(total_tokens_processed == total_expected_tokens),
    )


def run_benchmark(seed: int = 42) -> Dict[str, ChunkPolicyMetrics]:
    cfg = ChunkHWConfig()
    prompts = generate_prefill_prompts(seed=seed)
    policies = [
        "ClosedForm-PrefixAware-QuadTuner",
        "RidgePinned-SlackAware-Tuner",
        "Fixed-Large-Chunk-2048",
        "Fixed-Tiny-Chunk-128",
        "NonChunked-Atomic-Prefill",
    ]
    return {p: simulate_tuner(p, prompts, cfg) for p in policies}


if __name__ == "__main__":
    res = run_benchmark(seed=42)
    print(
        f"{'Tuner':34s} | {'TTFT ms':>8s} | {'p99 ITL':>8s} | {'Jitter':>7s} | {'Viol%':>6s} | {'TC%':>6s}"
    )
    print("-" * 84)
    for m in res.values():
        print(
            f"{m.name:34s} | {m.mean_prefill_ttft_ms:8.1f} | {m.p99_itl_ms:7.1f}ms | "
            f"{m.itl_jitter_std_ms:6.2f}ms | {m.itl_slo_violation_pct:5.1f}% | {m.mean_tc_utilization_pct:5.1f}%"
        )
