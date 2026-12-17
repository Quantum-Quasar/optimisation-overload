"""Pathway A: Exact Break-Even Math & Simulation for Context Compaction vs. KV Prefix-Cache Invalidation.

Analytically derives and empirically simulates when compacting conversation history
at turn t (invalidating cached prefix L_t and forcing re-prefill of rho * L_t) is
strictly worse ([NOT PROMISING]) than keeping the uncompacted cached prefix.

Covers:
  1. Single-compaction GPU-time and TTFT break-even (H100 BF16 & H200 FP8)
  2. API prompt-caching billing break-even (Anthropic & OpenAI pricing)
  3. Periodic compaction thrashing (compacting every K turns)
  4. Capacity-cliff regime (when L_t + R*Delta > HBM KV budget) and tail-only pruning
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from models import (
    H100_70B_BF16,
    H200_70B_FP8,
    HardwareProfile,
    compaction_breakeven_turns_api,
    compaction_breakeven_turns_gpu,
)


@dataclass
class TurnTrace:
    turn: int
    context_len: int
    prefill_tokens: int
    ttft_sec: float
    decode_sec: float
    compressor_sec: float
    total_gpu_sec: float
    cache_invalidated: bool


def simulate_session_gpu(
    initial_prefix: int,
    remaining_turns: int,
    decode_tokens: int,
    tool_output_tokens: int,
    hw: HardwareProfile = H100_70B_BF16,
    compact_every: int | None = None,
    compact_once_at_start: bool = False,
    rho: float = 0.5,
    compressor_sec_per_tok: float = 1.5e-5,  # ~15 us/tok for LLMLingua-2 encoder (~67k tok/s)
    tail_only_prune: bool = False,
    kv_budget_tokens: int | None = None,
) -> Dict[str, object]:
    """Simulate remaining_turns of an agent session starting with `initial_prefix` cached.

    Args:
        initial_prefix: L_t tokens already resident in KV cache at start of turn 0.
        remaining_turns: R remaining turns.
        decode_tokens: Output tokens generated per turn (D).
        tool_output_tokens: New tool/user tokens appended per turn.
        hw: Hardware profile.
        compact_every: If set, compact entire prefix every K turns (e.g. K=4).
        compact_once_at_start: If True, compact L_t -> rho*L_t at turn 0 only.
        rho: Compression retention ratio in (0, 1).
        compressor_sec_per_tok: Compressor latency per input token.
        tail_only_prune: If True, prune ONLY newly arriving tool_output_tokens before
            they enter the KV cache (zero prefix invalidation!).
        kv_budget_tokens: Optional HBM KV cache capacity limit; exceeding triggers
            eviction of oldest prefix and full re-prefill.
    """
    turn_delta = decode_tokens + tool_output_tokens
    cached_prefix = initial_prefix
    traces: List[TurnTrace] = []

    for r in range(remaining_turns):
        comp_sec = 0.0
        invalidated = False

        # Determine if prefix compaction triggers on this turn
        do_compact = False
        if compact_once_at_start and r == 0:
            do_compact = True
        elif compact_every is not None and compact_every > 0 and (r % compact_every == 0):
            do_compact = True

        # New tokens arriving this turn (tool output)
        new_tool_toks = tool_output_tokens
        if tail_only_prune:
            comp_sec += new_tool_toks * compressor_sec_per_tok
            new_tool_toks = max(1, int(round(new_tool_toks * rho)))

        if do_compact:
            # Compacting mutates earlier turns -> invalidates entire KV prefix cache!
            comp_sec += cached_prefix * compressor_sec_per_tok
            compacted_len = max(1, int(round(cached_prefix * rho)))
            prefill_tokens = compacted_len + new_tool_toks
            prefill_sec = hw.prefill_time(prefill_tokens, cached_prefix=0)
            cached_prefix = compacted_len
            invalidated = True
        else:
            # Check KV HBM capacity cliff
            if kv_budget_tokens is not None and (cached_prefix + new_tool_toks + decode_tokens) > kv_budget_tokens:
                # Eviction occurred -> cache miss forces full re-prefill of active window
                evicted_len = min(cached_prefix, kv_budget_tokens - new_tool_toks - decode_tokens)
                evicted_len = max(1, evicted_len)
                prefill_tokens = evicted_len + new_tool_toks
                prefill_sec = hw.prefill_time(prefill_tokens, cached_prefix=0)
                cached_prefix = evicted_len
                invalidated = True
            else:
                # Prefix cache HIT! Only prefill new tool output tokens
                prefill_tokens = new_tool_toks
                prefill_sec = hw.prefill_time(prefill_tokens, cached_prefix=cached_prefix)

        ttft_sec = comp_sec + prefill_sec
        ctx_after_prefill = cached_prefix + new_tool_toks
        decode_sec = hw.decode_time(decode_tokens, ctx_after_prefill)
        total_sec = ttft_sec + decode_sec

        traces.append(
            TurnTrace(
                turn=r,
                context_len=ctx_after_prefill,
                prefill_tokens=prefill_tokens,
                ttft_sec=ttft_sec,
                decode_sec=decode_sec,
                compressor_sec=comp_sec,
                total_gpu_sec=total_sec,
                cache_invalidated=invalidated,
            )
        )

        # After decode completes, both new tool tokens and decoded tokens enter KV cache
        cached_prefix = ctx_after_prefill + decode_tokens

    total_gpu_sec = sum(t.total_gpu_sec for t in traces)
    total_ttft_sec = sum(t.ttft_sec for t in traces)
    max_ttft_sec = max(t.ttft_sec for t in traces) if traces else 0.0
    turn0_ttft_sec = traces[0].ttft_sec if traces else 0.0

    return {
        "total_gpu_sec": total_gpu_sec,
        "total_ttft_sec": total_ttft_sec,
        "max_ttft_sec": max_ttft_sec,
        "turn0_ttft_sec": turn0_ttft_sec,
        "final_context_len": cached_prefix,
        "invalidations": sum(1 for t in traces if t.cache_invalidated),
        "traces": traces,
    }


def simulate_session_api_cost(
    initial_prefix: int,
    remaining_turns: int,
    turn_delta: int,
    compact_once_at_start: bool = False,
    compact_every: int | None = None,
    rho: float = 0.5,
    cache_read_discount: float = 0.10,
    cache_write_mult: float = 1.25,
    compressor_cost_ratio: float = 0.0,
) -> float:
    """Compute normalized API input-token billing units over remaining_turns.

    1.0 unit = 1 uncached input token.
    """
    cached_prefix = float(initial_prefix)
    total_cost = 0.0

    for r in range(remaining_turns):
        do_compact = (compact_once_at_start and r == 0) or (
            compact_every is not None and compact_every > 0 and (r % compact_every == 0)
        )
        if do_compact:
            total_cost += compressor_cost_ratio * cached_prefix
            cached_prefix = cached_prefix * rho
            # Entire compacted prefix + new delta must be written to cache
            total_cost += cache_write_mult * (cached_prefix + turn_delta)
        else:
            # Existing prefix hits cache; only new delta is cache-written
            total_cost += cache_read_discount * cached_prefix + cache_write_mult * turn_delta
        cached_prefix += turn_delta

    return total_cost


def run_pathway_a_experiments() -> Dict[str, object]:
    """Run full Pathway A analytical + empirical sweep."""
    prefix_len = 32_768
    decode_tokens = 256
    tool_tokens = 512
    turn_delta = decode_tokens + tool_tokens
    comp_sec_per_tok = 1.5e-5  # LLMLingua-2 encoder (~67K tok/s)

    rhos = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    remaining_turns_grid = list(range(1, 26))

    # 1. Analytical vs Empirical break-even across hardware profiles
    hw_results = {}
    for hw in [H100_70B_BF16, H200_70B_FP8]:
        gamma = hw.prefill_to_keep_ratio(decode_tokens, turn_delta)
        rows = []
        for rho in rhos:
            r_star_zero_comp = compaction_breakeven_turns_gpu(
                rho, prefix_len, decode_tokens, turn_delta, hw=hw, compressor_sec_per_tok=0.0
            )
            r_star_llmlingua = compaction_breakeven_turns_gpu(
                rho, prefix_len, decode_tokens, turn_delta, hw=hw, compressor_sec_per_tok=comp_sec_per_tok
            )
            # Empirically find smallest integer R where compact_once < keep
            empirical_r_star = None
            turn0_ttft_penalty_ms = 0.0
            for R in remaining_turns_grid:
                res_keep = simulate_session_gpu(
                    prefix_len, R, decode_tokens, tool_tokens, hw=hw,
                    compact_once_at_start=False, rho=rho, compressor_sec_per_tok=comp_sec_per_tok,
                )
                res_comp = simulate_session_gpu(
                    prefix_len, R, decode_tokens, tool_tokens, hw=hw,
                    compact_once_at_start=True, rho=rho, compressor_sec_per_tok=comp_sec_per_tok,
                )
                if R == 1:
                    turn0_ttft_penalty_ms = (res_comp["turn0_ttft_sec"] - res_keep["turn0_ttft_sec"]) * 1e3
                if empirical_r_star is None and res_comp["total_gpu_sec"] < res_keep["total_gpu_sec"]:
                    empirical_r_star = R

            rows.append({
                "rho": rho,
                "compression_x": round(1.0 / rho, 2),
                "gamma": round(gamma, 3),
                "r_star_analytical_zero_comp": round(r_star_zero_comp, 2),
                "r_star_analytical_llmlingua": round(r_star_llmlingua, 2),
                "r_star_empirical": empirical_r_star,
                "turn0_ttft_penalty_ms": round(turn0_ttft_penalty_ms, 1),
            })
        hw_results[hw.name] = rows

    # 2. API billing break-even (Anthropic: delta=0.10, w=1.25; OpenAI: delta=0.50 -> 0.10, w=1.0)
    api_profiles = [
        ("Anthropic_Cache (0.10x read, 1.25x write)", 0.10, 1.25),
        ("OpenAI_Cache (0.10x read, 1.00x write)", 0.10, 1.00),
        ("Discount_0.25x (0.25x read, 1.00x write)", 0.25, 1.00),
    ]
    api_results = {}
    for label, delta, w in api_profiles:
        api_rows = []
        for rho in rhos:
            r_star_api = compaction_breakeven_turns_api(rho, cache_read_discount=delta, cache_write_mult=w)
            emp_r = None
            for R in range(1, 41):
                c_keep = simulate_session_api_cost(prefix_len, R, turn_delta, compact_once_at_start=False, rho=rho, cache_read_discount=delta, cache_write_mult=w)
                c_comp = simulate_session_api_cost(prefix_len, R, turn_delta, compact_once_at_start=True, rho=rho, cache_read_discount=delta, cache_write_mult=w)
                if c_comp < c_keep:
                    emp_r = R
                    break
            api_rows.append({
                "rho": rho,
                "compression_x": round(1.0 / rho, 2),
                "r_star_analytical": round(r_star_api, 2),
                "r_star_empirical": emp_r,
            })
        api_results[label] = api_rows

    # 3. Periodic compaction thrashing vs Keep vs Tail-Only Pruning (20-turn coding session)
    R_long = 20
    periodic_comparison = {}
    for name, kwargs in [
        ("no_compaction", dict(compact_every=None, tail_only_prune=False)),
        ("periodic_K4_rho0.5", dict(compact_every=4, rho=0.5)),
        ("periodic_K8_rho0.5", dict(compact_every=8, rho=0.5)),
        ("periodic_K8_rho0.25", dict(compact_every=8, rho=0.25)),
        ("once_at_t0_rho0.25", dict(compact_once_at_start=True, rho=0.25)),
        ("tail_only_prune_rho0.3", dict(compact_every=None, tail_only_prune=True, rho=0.3)),
    ]:
        res = simulate_session_gpu(
            initial_prefix=16_384,
            remaining_turns=R_long,
            decode_tokens=256,
            tool_output_tokens=1024,
            hw=H100_70B_BF16,
            compressor_sec_per_tok=comp_sec_per_tok,
            **kwargs,
        )
        periodic_comparison[name] = {
            "total_gpu_sec": round(res["total_gpu_sec"], 3),
            "total_ttft_sec": round(res["total_ttft_sec"], 3),
            "max_ttft_sec": round(res["max_ttft_sec"], 3),
            "final_context_len": res["final_context_len"],
            "invalidations": res["invalidations"],
        }

    # 4. Capacity-cliff regime (HBM KV budget = 40K tokens, starting at 32K, 15 turns * 1024 tok)
    cap_keep = simulate_session_gpu(
        initial_prefix=32_768, remaining_turns=15, decode_tokens=256, tool_output_tokens=1024,
        hw=H100_70B_BF16, compact_once_at_start=False, kv_budget_tokens=40_960,
    )
    cap_compact = simulate_session_gpu(
        initial_prefix=32_768, remaining_turns=15, decode_tokens=256, tool_output_tokens=1024,
        hw=H100_70B_BF16, compact_once_at_start=True, rho=0.3, kv_budget_tokens=40_960,
    )
    capacity_cliff = {
        "keep_under_eviction_gpu_sec": round(cap_keep["total_gpu_sec"], 3),
        "keep_invalidations": cap_keep["invalidations"],
        "compact_under_eviction_gpu_sec": round(cap_compact["total_gpu_sec"], 3),
        "compact_invalidations": cap_compact["invalidations"],
        "speedup_x": round(cap_keep["total_gpu_sec"] / cap_compact["total_gpu_sec"], 2),
    }

    # 5. Heatmap grid of GPU-time delta (%) over (R, rho) for plotting
    heatmap_rhos = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    heatmap_Rs = [1, 2, 3, 5, 7, 10, 15, 20]
    heatmap_pct_delta = []
    for rho in heatmap_rhos:
        row = []
        for R in heatmap_Rs:
            rk = simulate_session_gpu(prefix_len, R, decode_tokens, tool_tokens, hw=H100_70B_BF16, compact_once_at_start=False, rho=rho)
            rc = simulate_session_gpu(prefix_len, R, decode_tokens, tool_tokens, hw=H100_70B_BF16, compact_once_at_start=True, rho=rho)
            # Positive = compaction is WORSE (more GPU-sec); negative = compaction SAVES GPU-sec
            pct = 100.0 * (rc["total_gpu_sec"] - rk["total_gpu_sec"]) / rk["total_gpu_sec"]
            row.append(round(pct, 2))
        heatmap_pct_delta.append(row)

    return {
        "params": {
            "prefix_len": prefix_len,
            "decode_tokens": decode_tokens,
            "tool_tokens": tool_tokens,
            "compressor_sec_per_tok": comp_sec_per_tok,
        },
        "hw_breakeven": hw_results,
        "api_breakeven": api_results,
        "periodic_comparison": periodic_comparison,
        "capacity_cliff": capacity_cliff,
        "heatmap": {
            "rhos": heatmap_rhos,
            "Rs": heatmap_Rs,
            "pct_gpu_time_delta": heatmap_pct_delta,
        },
    }


if __name__ == "__main__":
    import json
    res = run_pathway_a_experiments()
    print(json.dumps(res, indent=2))
