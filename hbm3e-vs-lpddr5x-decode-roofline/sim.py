"""Deterministic Hardware Roofline & $/M-Tokens TCO Simulator (`MemTier-DecodeTCO`).

Compares HBM3e (8 TB/s), GDDR7 (1.8 TB/s), and LPDDR5x (512 GB/s) across:
  - Models: 7B, 70B, 405B (Llama-3-class GQA architecture)
  - Quantization: FP16 (2 B), FP8 (1 B), INT4 (0.5 B), INT2 (0.25 B)
  - Batch sizes: B in {1, 4, 16, 32, 64, 128} at context length L = 4096

Computes exact roofline decode TPOT (ms/token), system throughput (tok/s),
minimum chip count for capacity fit, SLO compliance (TPOT <= 50 ms), and $/M-tokens TCO.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

QuantType = Literal["fp16", "fp8", "int4", "int2"]

QUANT_BYTES: dict[QuantType, float] = {
    "fp16": 2.0,
    "fp8": 1.0,
    "int4": 0.5,
    "int2": 0.25,
}

# Effective HBM/memory bandwidth utilization & tensor-core compute utilization during decode
MEM_EFF = 0.82
COMPUTE_EFF = 0.65
TPOT_SLO_MS = 50.0  # Interactive decode SLO: <= 50 ms/tok (>= 20 tok/s/user)


@dataclass(frozen=True)
class MemoryTierSpec:
    """Hardware & TCO parameters for one memory-tier accelerator."""

    name: str
    bandwidth_gbs: float         # Peak memory bandwidth per chip (GB/s)
    capacity_gb: float           # Usable memory capacity per chip (GB)
    peak_tflops_fp16: float
    peak_tflops_fp8: float
    peak_tflops_int4: float
    peak_tflops_int2: float
    tco_per_hour_usd: float      # Amortized CapEx + Power + Hosting ($/chip-hour)
    tp_hop_latency_ms: float     # Per-step TP all-reduce overhead when sharded (>1 chip)
    max_chips_per_node: int

    def peak_tflops(self, quant: QuantType) -> float:
        return {
            "fp16": self.peak_tflops_fp16,
            "fp8": self.peak_tflops_fp8,
            "int4": self.peak_tflops_int4,
            "int2": self.peak_tflops_int2,
        }[quant]

    def ridge_point_flops_per_byte(self, quant: QuantType) -> float:
        """Roofline arithmetic intensity ridge point I* = Peak_FLOPs / Peak_BW (FLOPs/Byte)."""
        return (self.peak_tflops(quant) * 1e12) / (self.bandwidth_gbs * 1e9)

    def cost_per_tbs_hour_usd(self) -> float:
        """Normalized bandwidth cost ($/hr per TB/s of peak memory bandwidth)."""
        return self.tco_per_hour_usd / (self.bandwidth_gbs / 1000.0)


HBM3E_TIER = MemoryTierSpec(
    name="HBM3e",
    bandwidth_gbs=8000.0,        # 8.0 TB/s (B200-class SXM)
    capacity_gb=192.0,
    peak_tflops_fp16=2250.0,
    peak_tflops_fp8=4500.0,
    peak_tflops_int4=9000.0,
    peak_tflops_int2=9000.0,
    tco_per_hour_usd=4.50,       # $0.5625 / (TB/s-hr)
    tp_hop_latency_ms=0.35,      # NVLink 5
    max_chips_per_node=8,
)

GDDR7_TIER = MemoryTierSpec(
    name="GDDR7",
    bandwidth_gbs=1800.0,        # 1.8 TB/s (GDDR7 datacenter inference card)
    capacity_gb=32.0,
    peak_tflops_fp16=400.0,
    peak_tflops_fp8=800.0,
    peak_tflops_int4=1600.0,
    peak_tflops_int2=1600.0,
    tco_per_hour_usd=0.65,       # $0.3611 / (TB/s-hr)
    tp_hop_latency_ms=3.20,      # PCIe Gen5 TP penalty
    max_chips_per_node=8,
)

LPDDR5X_TIER = MemoryTierSpec(
    name="LPDDR5x",
    bandwidth_gbs=512.0,         # 512 GB/s (Unified-memory high-capacity APU)
    capacity_gb=256.0,
    peak_tflops_fp16=80.0,
    peak_tflops_fp8=160.0,
    peak_tflops_int4=240.0,
    peak_tflops_int2=240.0,
    tco_per_hour_usd=0.15,       # $0.2930 / (TB/s-hr)
    tp_hop_latency_ms=5.50,      # Ethernet/Inter-node penalty
    max_chips_per_node=4,
)

ALL_TIERS = (HBM3E_TIER, GDDR7_TIER, LPDDR5X_TIER)


@dataclass(frozen=True)
class ModelSpec:
    """Transformer LLM architecture parameters (Llama-3-class GQA)."""

    name: str
    params_b: float              # Total parameters in billions
    n_layers: int
    n_kv_heads: int
    head_dim: int

    def weight_bytes_gb(self, quant: QuantType) -> float:
        return self.params_b * QUANT_BYTES[quant]

    def kv_bytes_per_token_gb(self, kv_bytes_per_elem: float = 1.0) -> float:
        # 2 (K & V) * n_layers * n_kv_heads * head_dim * kv_bytes_per_elem
        return (2.0 * self.n_layers * self.n_kv_heads * self.head_dim * kv_bytes_per_elem) / 1e9


MODEL_7B = ModelSpec("7B", params_b=7.0, n_layers=32, n_kv_heads=8, head_dim=128)
MODEL_70B = ModelSpec("70B", params_b=70.0, n_layers=80, n_kv_heads=8, head_dim=128)
MODEL_405B = ModelSpec("405B", params_b=405.0, n_layers=126, n_kv_heads=8, head_dim=128)
ALL_MODELS = (MODEL_7B, MODEL_70B, MODEL_405B)


@dataclass(frozen=True)
class DecodeEval:
    """Roofline decode latency, throughput, and $/M-tokens TCO for a (Tier, Model, Quant, B) point."""

    tier_name: str
    model_name: str
    quant: QuantType
    batch_size: int
    seq_len: int
    chips_needed: int
    fits_node: bool
    total_mem_gb: float
    arithmetic_intensity: float
    is_memory_bound: bool
    tpot_ms: float
    slo_compliant: bool
    system_tok_per_s: float
    cost_per_m_tokens_usd: float


def evaluate_decode_point(
    tier: MemoryTierSpec,
    model: ModelSpec,
    quant: QuantType,
    batch_size: int,
    seq_len: int = 4096,
) -> DecodeEval:
    """Exact roofline evaluation of a single decode step across `batch_size` sequences."""
    weight_gb = model.weight_bytes_gb(quant)
    # KV cache stored at FP8 (1B) for FP8/INT4/INT2 weights, or FP16 (2B) for FP16 weights
    kv_elem_b = 2.0 if quant == "fp16" else 1.0
    kv_total_gb = model.kv_bytes_per_token_gb(kv_elem_b) * float(batch_size * seq_len)
    # Reserve 12% headroom for activations/workspace
    total_mem_gb = (weight_gb + kv_total_gb) * 1.12

    chips_needed = max(1, int(math.ceil(total_mem_gb / tier.capacity_gb)))
    # Round TP degree up to power of 2 for standard tensor-parallel sharding (1, 2, 4, 8)
    tp_degree = 1
    while tp_degree < chips_needed:
        tp_degree *= 2
    chips_needed = tp_degree
    fits_node = chips_needed <= tier.max_chips_per_node

    if not fits_node:
        return DecodeEval(
            tier_name=tier.name,
            model_name=model.name,
            quant=quant,
            batch_size=batch_size,
            seq_len=seq_len,
            chips_needed=chips_needed,
            fits_node=False,
            total_mem_gb=total_mem_gb,
            arithmetic_intensity=0.0,
            is_memory_bound=True,
            tpot_ms=float("inf"),
            slo_compliant=False,
            system_tok_per_s=0.0,
            cost_per_m_tokens_usd=float("inf"),
        )

    # Decode step FLOPs: 2 * params * B (dense linear projections) + 4 * L * B * seq_len * d_attn
    linear_flops = 2.0 * (model.params_b * 1e9) * float(batch_size)
    attn_flops = 4.0 * model.n_layers * float(batch_size) * float(seq_len) * float(model.n_kv_heads * model.head_dim)
    total_flops = linear_flops + attn_flops

    # Decode step memory bytes read: weights read once + full KV cache read once
    bytes_read = (weight_gb + kv_total_gb) * 1e9
    ai = total_flops / max(1.0, bytes_read)

    eff_bw_bytes_s = float(chips_needed) * tier.bandwidth_gbs * 1e9 * MEM_EFF
    eff_flops_s = float(chips_needed) * tier.peak_tflops(quant) * 1e12 * COMPUTE_EFF

    t_mem_ms = 1000.0 * (bytes_read / eff_bw_bytes_s)
    t_comp_ms = 1000.0 * (total_flops / eff_flops_s)
    # TP all-reduce latency scales logarithmically with TP degree when sharded
    t_comm_ms = tier.tp_hop_latency_ms * math.log2(chips_needed) if chips_needed > 1 else 0.0

    tpot_ms = max(t_mem_ms, t_comp_ms) + t_comm_ms
    is_mem_bound = t_mem_ms >= t_comp_ms
    slo_ok = tpot_ms <= TPOT_SLO_MS

    sys_tok_s = (float(batch_size) * 1000.0) / tpot_ms
    hourly_cost = float(chips_needed) * tier.tco_per_hour_usd
    tokens_per_hour = sys_tok_s * 3600.0
    cost_per_m = (hourly_cost / tokens_per_hour) * 1e6

    return DecodeEval(
        tier_name=tier.name,
        model_name=model.name,
        quant=quant,
        batch_size=batch_size,
        seq_len=seq_len,
        chips_needed=chips_needed,
        fits_node=True,
        total_mem_gb=total_mem_gb,
        arithmetic_intensity=ai,
        is_memory_bound=is_mem_bound,
        tpot_ms=tpot_ms,
        slo_compliant=slo_ok,
        system_tok_per_s=sys_tok_s,
        cost_per_m_tokens_usd=cost_per_m,
    )


def select_optimal_tier(
    model: ModelSpec,
    quant: QuantType,
    batch_size: int,
    seq_len: int = 4096,
    require_slo: bool = True,
) -> tuple[DecodeEval | None, dict[str, DecodeEval]]:
    """MemTier-DecodeTCO selector: picks the lowest $/M-tokens tier meeting TPOT SLO."""
    evals = {
        tier.name: evaluate_decode_point(tier, model, quant, batch_size, seq_len=seq_len)
        for tier in ALL_TIERS
    }
    candidates = [
        ev for ev in evals.values()
        if ev.fits_node and (ev.slo_compliant or not require_slo)
    ]
    if not candidates:
        return None, evals
    best = min(candidates, key=lambda e: e.cost_per_m_tokens_usd)
    return best, evals


def run_benchmark_matrix(
    seq_len: int = 4096,
    require_slo: bool = True,
) -> list[tuple[DecodeEval | None, dict[str, DecodeEval]]]:
    """Run canonical (Model, Quant, Batch) TCO crossover matrix."""
    points: list[tuple[ModelSpec, QuantType, int]] = [
        (MODEL_7B, "int4", 1),
        (MODEL_7B, "int4", 16),
        (MODEL_7B, "int4", 64),
        (MODEL_7B, "fp8", 64),
        (MODEL_7B, "fp16", 16),
        (MODEL_70B, "int2", 1),
        (MODEL_70B, "int4", 1),
        (MODEL_70B, "int4", 16),
        (MODEL_70B, "int4", 128),
        (MODEL_70B, "fp8", 32),
        (MODEL_70B, "fp16", 32),
        (MODEL_405B, "int4", 1),
        (MODEL_405B, "int4", 32),
        (MODEL_405B, "fp8", 64),
    ]
    return [select_optimal_tier(m, q, b, seq_len=seq_len, require_slo=require_slo) for m, q, b in points]


def fleet_tco_savings_vs_hbm_only(seq_len: int = 4096) -> dict[str, float]:
    """Compare MemTier-DecodeTCO optimal routing vs naive HBM3e-only fleet across all 14 points."""
    rows = run_benchmark_matrix(seq_len=seq_len, require_slo=True)
    pct_list: list[float] = []
    winner_counts = {"HBM3e": 0, "GDDR7": 0, "LPDDR5x": 0}
    for best, evals in rows:
        assert best is not None
        hbm_cost = evals["HBM3e"].cost_per_m_tokens_usd
        opt_cost = best.cost_per_m_tokens_usd
        pct_list.append(100.0 * (1.0 - opt_cost / hbm_cost))
        winner_counts[best.tier_name] += 1
    mean_pct = sum(pct_list) / len(pct_list)
    max_pct = max(pct_list)
    return {
        "mean_pct_savings_vs_hbm_only": mean_pct,
        "max_pct_savings_vs_hbm_only": max_pct,
        "hbm3e_wins": float(winner_counts["HBM3e"]),
        "gddr7_wins": float(winner_counts["GDDR7"]),
        "lpddr5x_wins": float(winner_counts["LPDDR5x"]),
    }


if __name__ == "__main__":
    rows = run_benchmark_matrix(seq_len=4096, require_slo=True)
    header = (
        f"{'Model':<5} {'Q':<5} {'B':>4} | "
        f"{'HBM3e $/M (ms)':>18} | {'GDDR7 $/M (ms)':>18} | {'LPDDR5x $/M (ms)':>18} | {'Winner':<8}"
    )
    print(header)
    print("-" * len(header))
    for best, evals in rows:
        m = next(iter(evals.values()))

        def _fmt(ev: DecodeEval) -> str:
            if not ev.fits_node:
                return "OOM (>node)"
            flag = "" if ev.slo_compliant else "*"
            return f"${ev.cost_per_m_tokens_usd:.3f} ({ev.tpot_ms:.1f}ms){flag}"

        win = best.tier_name if best else "NONE"
        print(
            f"{m.model_name:<5} {m.quant:<5} {m.batch_size:>4d} | "
            f"{_fmt(evals['HBM3e']):>18} | {_fmt(evals['GDDR7']):>18} | "
            f"{_fmt(evals['LPDDR5x']):>18} | {win:<8}"
        )
    print("\n(* indicates TPOT > 50.0 ms SLO violation)")
    summary = fleet_tco_savings_vs_hbm_only(seq_len=4096)
    print(
        f"Wins -> LPDDR5x: {int(summary['lpddr5x_wins'])}, "
        f"GDDR7: {int(summary['gddr7_wins'])}, "
        f"HBM3e: {int(summary['hbm3e_wins'])} | "
        f"Mean workload TCO savings vs HBM3e-only: {summary['mean_pct_savings_vs_hbm_only']:.1f}% "
        f"(max {summary['max_pct_savings_vs_hbm_only']:.1f}%)"
    )
