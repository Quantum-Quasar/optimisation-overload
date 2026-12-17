"""Shared hardware, KV-cache, and analytical cost models for Agentic Serving Efficiency.

Provides grounded H100/H200-class 70B-model parameters and exact closed-form
analytical formulas for:
  - Pathway A: Context compaction vs. KV prefix-cache invalidation break-even
  - Pathway B: Prefix-affinity spillover threshold (queue wait vs. re-prefill)
  - Pathway C: PASTE speculative tool execution latency & economic break-even
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class HardwareProfile:
    """Realistic GPU replica serving profile (default: Llama-3.1-70B on H100-80GB TP2 or H200-141GB)."""

    name: str
    prefill_tok_per_sec: float  # Compute-bound linear prefill throughput (tok/s)
    hbm_bandwidth_gb_s: float  # Aggregate HBM bandwidth across replica (GB/s)
    kv_bytes_per_tok: int  # KV cache bytes per token across all layers (e.g., 320 KB for 70B BF16 GQA-8)
    quad_attn_sec_per_tok2: float  # Quadratic FlashAttention term c_attn (s / tok^2)
    base_decode_step_sec: float  # Weight-read floor per decode step (s / output token)
    kv_capacity_tokens: int  # Max KV cache tokens resident in replica HBM
    gpu_cost_per_sec: float  # Cloud GPU cost ($ / s) for economic analysis

    @property
    def c_prefill(self) -> float:
        """Linear prefill cost per token (seconds / token)."""
        return 1.0 / self.prefill_tok_per_sec

    @property
    def c_decode_kv(self) -> float:
        """Marginal decode step time per cached KV token (seconds / token / decode step)."""
        return self.kv_bytes_per_tok / (self.hbm_bandwidth_gb_s * 1e9)

    def prefill_time(self, new_tokens: int, cached_prefix: int = 0) -> float:
        """Wall-clock GPU time to prefill `new_tokens` attending over `cached_prefix` + `new_tokens`.

        Linear projection/FFN scales with `new_tokens`; FlashAttention scales with
        `new_tokens * cached_prefix + 0.5 * new_tokens^2`.
        """
        if new_tokens <= 0:
            return 0.0
        linear = new_tokens * self.c_prefill
        attn = self.quad_attn_sec_per_tok2 * (
            new_tokens * cached_prefix + 0.5 * new_tokens * new_tokens
        )
        return linear + attn

    def decode_time(self, decode_tokens: int, context_len: int) -> float:
        """Wall-clock GPU time to decode `decode_tokens` starting from `context_len`."""
        if decode_tokens <= 0:
            return 0.0
        avg_ctx = context_len + 0.5 * decode_tokens
        return decode_tokens * (self.base_decode_step_sec + avg_ctx * self.c_decode_kv)

    def c_keep_per_turn(self, decode_tokens: int, turn_delta: int) -> float:
        """Marginal per-turn GPU-time cost of keeping 1 cached token in prefix (s / tok / turn)."""
        return decode_tokens * self.c_decode_kv + self.quad_attn_sec_per_tok2 * turn_delta

    def prefill_to_keep_ratio(self, decode_tokens: int, turn_delta: int) -> float:
        """Dimensionless ratio gamma = c_p / c_keep."""
        return self.c_prefill / self.c_keep_per_turn(decode_tokens, turn_delta)


# Default realistic profiles
H100_70B_BF16 = HardwareProfile(
    name="70B-BF16-H100-TP2",
    prefill_tok_per_sec=10_000.0,  # 0.10 ms/tok
    hbm_bandwidth_gb_s=3_350.0,  # 3.35 TB/s effective single-GPU HBM3
    kv_bytes_per_tok=327_680,  # 320 KiB/tok (80 layers * 2 * 8 heads * 128 dim * 2 B)
    quad_attn_sec_per_tok2=1.2e-11,  # ~12 ms quadratic term at 32K*32K/2 -> ~6.1 ms
    base_decode_step_sec=0.014,  # ~14 ms weight-read floor (~71 tok/s at short context)
    kv_capacity_tokens=262_144,  # 256K KV tokens (~80 GB KV pool)
    gpu_cost_per_sec=0.0022,  # ~$8/hr for 2x H100
)

H200_70B_FP8 = HardwareProfile(
    name="70B-FP8-H200",
    prefill_tok_per_sec=14_000.0,  # 0.071 ms/tok
    hbm_bandwidth_gb_s=4_800.0,  # 4.8 TB/s HBM3e
    kv_bytes_per_tok=163_840,  # 160 KiB/tok (FP8 KV cache)
    quad_attn_sec_per_tok2=9.0e-12,
    base_decode_step_sec=0.011,
    kv_capacity_tokens=524_288,  # 512K KV tokens
    gpu_cost_per_sec=0.0014,  # ~$5/hr for 1x H200
)


def compaction_breakeven_turns_gpu(
    rho: float,
    prefix_len: int,
    decode_tokens: int,
    turn_delta: int,
    hw: HardwareProfile = H100_70B_BF16,
    compressor_sec_per_tok: float = 0.0,
) -> float:
    """Exact analytical break-even remaining turns R* for GPU-time compaction.

    Compacting prefix of length L_t -> rho * L_t at turn t is STRICTLY WORSE
    than keeping the cached prefix whenever remaining turns R < R*.

    Derivation:
      Cost_keep(L_t, R)    = R * c_keep * L_t
      Cost_compact(L_t, R) = c_comp * L_t + c_p * (rho * L_t)
                             + 0.5 * c_attn * (rho * L_t)^2
                             + R * c_keep * (rho * L_t)
      Cost_compact > Cost_keep  <=>  R < (rho * gamma + eta_comp + 0.5 * kappa * rho^2 * L_t) / (1 - rho)
    """
    if not (0.0 < rho < 1.0):
        raise ValueError(f"Compression ratio rho must be in (0, 1), got {rho}")
    if prefix_len <= 0:
        return math.inf

    c_keep = hw.c_keep_per_turn(decode_tokens, turn_delta)
    gamma = hw.c_prefill / c_keep
    eta_comp = compressor_sec_per_tok / c_keep
    kappa = hw.quad_attn_sec_per_tok2 / c_keep

    return (rho * gamma + eta_comp + 0.5 * kappa * (rho**2) * prefix_len) / (1.0 - rho)


def compaction_breakeven_turns_api(
    rho: float,
    cache_read_discount: float = 0.10,
    cache_write_mult: float = 1.25,
    compressor_cost_ratio: float = 0.0,
) -> float:
    """Exact analytical break-even remaining turns R* under API prompt-caching billing.

    Prices normalized to 1.0 = uncached input token price:
      - Cached input read price = delta (e.g. 0.10 for Anthropic/OpenAI)
      - Cache write price = w (e.g. 1.25 for Anthropic, 1.0 for OpenAI)
      - Compressor cost per input token = c_comp_ratio

    Keep cost over R turns:    R * delta * L_t
    Compact cost over R turns: c_comp_ratio * L_t + w * (rho * L_t) + (R - 1) * delta * (rho * L_t)

    Cost_compact > Cost_keep  <=>  R < (rho * (w - delta) + c_comp_ratio) / (delta * (1 - rho))
    """
    if not (0.0 < rho < 1.0):
        raise ValueError(f"Compression ratio rho must be in (0, 1), got {rho}")
    if cache_read_discount <= 0.0:
        return math.inf

    return (rho * (cache_write_mult - cache_read_discount) + compressor_cost_ratio) / (
        cache_read_discount * (1.0 - rho)
    )


def spillover_wait_threshold(
    hit_tokens: int,
    new_tokens: int = 0,
    hw: HardwareProfile = H100_70B_BF16,
) -> float:
    """Exact queueing-theoretic spillover threshold (seconds).

    If queue wait on warm replica minus queue wait on least-loaded cold replica
    exceeds this value, strict prefix affinity is strictly worse in TTFT than
    spilling over and re-prefilling `hit_tokens`.
    """
    return hw.prefill_time(hit_tokens + new_tokens, 0) - hw.prefill_time(new_tokens, hit_tokens)


def paste_latency_breakeven_phit(
    t_llm: float,
    t_tool: float,
    t_rollback: float = 0.0,
) -> float:
    """Minimum speculation accuracy p_hit required for net latency reduction."""
    overlap = min(t_llm, t_tool)
    if overlap <= 0.0:
        return 1.0
    return t_rollback / (overlap + t_rollback)


def paste_economic_breakeven_phit(
    t_llm: float,
    t_tool: float,
    c_tool: float,
    c_wait_per_sec: float,
    t_rollback: float = 0.0,
) -> float:
    """Minimum speculation accuracy p_hit for net economic savings (latency/GPU value > wasted quota).

    Expected savings = p_hit * min(t_llm, t_tool) * c_wait_per_sec
    Expected waste   = (1 - p_hit) * (c_tool + t_rollback * c_wait_per_sec)
    Break-even when savings == waste.
    """
    overlap = min(t_llm, t_tool)
    waste_on_miss = c_tool + t_rollback * c_wait_per_sec
    denom = waste_on_miss + overlap * c_wait_per_sec
    if denom <= 0.0:
        return 0.0
    return waste_on_miss / denom
