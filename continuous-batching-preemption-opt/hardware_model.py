"""Hardware roofline and exact Swap-vs-Recompute analytical cost model.

Target hardware: NVIDIA H100-SXM5 (FP8 Tensor Cores + FP16 KV cache) with
PCIe Gen5 x16 host DMA, serving a 64-layer GQA-8 model (256 KiB/tok KV cache,
16-token PagedAttention blocks).

Exact analytical preemption latency formulas (in ms):
    T_swap(L, L_p)   = s0 + s1 * (L - L_p)
    T_recomp(L, L_p) = c0 + c1 * (L - L_p) + c2 * (L^2 - L_p^2)

With default H100-SXM5 + PCIe5 parameters:
    s0 = 1.70 ms, s1 = 0.016 ms/tok
    c0 = 0.20 ms, c1 = 0.012 ms/tok, c2 = 1.5e-6 ms/tok^2

At L_p = 0 (no prefix hit), the exact crossover is:
    L* = 3000 tokens (T_swap(3000, 0) = T_recomp(3000, 0) = 49.70 ms).
- For L < 3000: Recompute is strictly cheaper than PCIe5 swap.
- For L > 3000: PCIe5 swap is strictly cheaper than Recompute.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

PreemptionAction = Literal["SWAP", "RECOMPUTE"]


@dataclass(frozen=True)
class HardwareConfig:
    """H100-SXM5 + PCIe5 continuous-batching hardware parameters."""

    block_size: int = 16
    kv_bytes_per_token: int = 262_144  # 256 KiB/tok (64 layers, 8 KV heads, d=128, FP16)
    hbm_kv_capacity_blocks: int = 1536  # 24,576 tokens = 6.0 GiB active KV pool slice
    cpu_swap_capacity_blocks: int = 16384  # 64 GiB pinned host DRAM swap space

    # PCIe Gen5 x16 round-trip swap model (scattered 16-token PagedAttention blocks)
    s0_ms: float = 1.70
    s1_ms_per_tok: float = 0.016

    # H100 FP8-compute / FP16-KV recompute (chunked prefill + FlashAttention-2)
    c0_ms: float = 0.20
    c1_ms_per_tok: float = 0.012
    c2_ms_per_tok2: float = 1.5e-6

    # Continuous-batching step latency parameters
    decode_base_ms: float = 11.5
    decode_kv_ms_per_block: float = 0.008
    prefill_chunk_budget: int = 2048
    pcie_contention_factor: float = 0.35

    # Admission-control HBM watermark fraction (for HybridPreempt-SLO and stable baselines)
    admit_watermark: float = 0.88

    @property
    def hbm_kv_capacity_tokens(self) -> int:
        return self.hbm_kv_capacity_blocks * self.block_size

    @property
    def admit_watermark_blocks(self) -> int:
        return int(self.hbm_kv_capacity_blocks * self.admit_watermark)

    def tokens_to_blocks(self, tokens: int) -> int:
        if tokens <= 0:
            return 0
        return (tokens + self.block_size - 1) // self.block_size


DEFAULT_HW = HardwareConfig()


def swap_cost_ms(
    seq_len: int,
    prefix_cached: int = 0,
    hw: HardwareConfig = DEFAULT_HW,
    concurrent_swaps: int = 1,
) -> float:
    """Exact PCIe5 round-trip swap cost (ms) for uncached suffix `L_u = seq_len - prefix_cached`.

    When `concurrent_swaps > 1`, PCIe5 DMA queue contention scales effective transfer latency.
    """
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative")
    lp = max(0, min(prefix_cached, seq_len))
    lu = seq_len - lp
    if lu == 0:
        return 0.0
    contention = 1.0 + hw.pcie_contention_factor * max(0, concurrent_swaps - 1)
    return (hw.s0_ms + hw.s1_ms_per_tok * lu) * contention


def recompute_cost_ms(
    seq_len: int,
    prefix_cached: int = 0,
    hw: HardwareConfig = DEFAULT_HW,
) -> float:
    """Exact recompute (prefill) cost (ms) for uncached suffix `L_u = seq_len - prefix_cached`.

    Attending over `[0, seq_len)` given cached prefix `[0, prefix_cached)` requires:
      - Linear projection compute proportional to `L_u = L - L_p`
      - Causal attention compute proportional to `L^2 - L_p^2 = L_u * (L + L_p)`
    """
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative")
    lp = max(0, min(prefix_cached, seq_len))
    lu = seq_len - lp
    if lu == 0:
        return 0.0
    return hw.c0_ms + hw.c1_ms_per_tok * lu + hw.c2_ms_per_tok2 * (seq_len * seq_len - lp * lp)


def partial_chunk_swap_cost_ms(
    evicted_tokens: int,
    hw: HardwareConfig = DEFAULT_HW,
    concurrent_swaps: int = 1,
) -> float:
    """PCIe5 round-trip swap cost (ms) for partially evicting `evicted_tokens` tail tokens."""
    if evicted_tokens <= 0:
        return 0.0
    contention = 1.0 + hw.pcie_contention_factor * max(0, concurrent_swaps - 1)
    return (hw.s0_ms + hw.s1_ms_per_tok * evicted_tokens) * contention


def partial_chunk_recompute_cost_ms(
    total_seq_len: int,
    evicted_tokens: int,
    hw: HardwareConfig = DEFAULT_HW,
) -> float:
    """Recompute cost (ms) for restoring `evicted_tokens` tail tokens of a `total_seq_len` sequence."""
    if evicted_tokens <= 0:
        return 0.0
    kept = max(0, total_seq_len - evicted_tokens)
    return recompute_cost_ms(total_seq_len, prefix_cached=kept, hw=hw)


def exact_crossover_length(
    hw: HardwareConfig = DEFAULT_HW,
    prefix_hit_ratio: float = 0.0,
) -> float:
    """Closed-form sequence length `L*(h)` where `T_swap(L, h*L) == T_recomp(L, h*L)`.

    For `h = L_p / L` in `[0, 1)`:
        L_u = (1 - h) * L
        L^2 - L_p^2 = (1 - h^2) * L^2
        c2*(1 - h^2)*L^2 - (s1 - c1)*(1 - h)*L - (s0 - c0) = 0

    With default H100+PCIe5 parameters and h = 0.0:
        L*(0) = 3000.0 tokens exactly.
    """
    if not (0.0 <= prefix_hit_ratio < 1.0):
        raise ValueError("prefix_hit_ratio must be in [0.0, 1.0)")
    a = hw.c2_ms_per_tok2 * (1.0 - prefix_hit_ratio * prefix_hit_ratio)
    b = -(hw.s1_ms_per_tok - hw.c1_ms_per_tok) * (1.0 - prefix_hit_ratio)
    c = -(hw.s0_ms - hw.c0_ms)
    disc = b * b - 4.0 * a * c
    if disc < 0.0 or a <= 0.0:
        return float("inf")
    return (-b + math.sqrt(disc)) / (2.0 * a)


def select_preemption_mode(
    seq_len: int,
    prefix_cached: int = 0,
    hw: HardwareConfig = DEFAULT_HW,
    concurrent_swaps: int = 1,
) -> PreemptionAction:
    """Exact cost-crossover selector choosing PCIe5 SWAP vs RECOMPUTE."""
    t_swap = swap_cost_ms(seq_len, prefix_cached=prefix_cached, hw=hw, concurrent_swaps=concurrent_swaps)
    t_recomp = recompute_cost_ms(seq_len, prefix_cached=prefix_cached, hw=hw)
    return "SWAP" if t_swap < t_recomp else "RECOMPUTE"


def scaled_integer_costs(seq_len: int) -> tuple[int, int]:
    """Exact integer costs (units of 0.5 ns = 2e6 * ms) matching `proofs.lean`."""
    recomp = 3 * seq_len * seq_len + 24000 * seq_len + 400000
    swap = 32000 * seq_len + 3400000
    return swap, recomp
