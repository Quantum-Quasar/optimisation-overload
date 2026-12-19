"""Deterministic simulator comparing Dropless Block-Sparse MegaBlocks (`DropLess-MegaOpt`)
against Fixed Capacity-Factor (`CF=1.0`, `CF=1.25`, `CF=1.5`) token dropping and
Naive Dense-Padded Max-Expert across Zipfian routing skew `s = 0.0..1.8` and `E = 64..256` experts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import math
import numpy as np


@dataclass
class MoEConfig:
    """Transformer MoE layer configuration (Mixtral/DeepSeek/Qwen-MoE class)."""

    num_tokens: int = 16384          # T tokens per microbatch
    top_k: int = 2                   # active experts per token
    d_model: int = 4096              # model hidden size
    d_ff: int = 2048                 # per-expert SwiGLU intermediate dim
    b_tile: int = 128                # MegaBlocks TensorCore tile size
    base_ppl: float = 5.20           # zero-drop baseline perplexity
    peak_tflops: float = 989.0       # H100 FP8/BF16 reference peak TFLOPS
    seed: int = 42

    @property
    def total_assignments(self) -> int:
        return self.num_tokens * self.top_k

    @property
    def flops_per_token_expert(self) -> float:
        # SwiGLU FFN: 3 GEMMs (gate, up, down) -> 6 * d_model * d_ff FLOPs
        return float(6 * self.d_model * self.d_ff)


def generate_zipf_expert_loads(
    num_experts: int,
    total_assignments: int,
    skew_s: float,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically route `total_assignments` tokens across `num_experts`
    following a Zipf(s) popularity distribution p_e proportional to (e + 1)^(-s).
    """
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    probs = ranks ** (-skew_s)
    probs /= probs.sum()

    rng = np.random.default_rng(seed + num_experts * 31 + int(round(skew_s * 1000)))
    loads = rng.multinomial(total_assignments, probs)
    assert int(loads.sum()) == total_assignments
    return loads.astype(np.int64)


@dataclass
class PolicyMetrics:
    """Exact FLOP, padding-waste, drop-rate, latency, and quality metrics."""

    policy_name: str
    num_experts: int
    skew_s: float
    total_assignments: int
    processed_tokens: int
    dropped_tokens: int
    drop_rate_pct: float
    padded_slots: int
    padding_waste_slots: int
    padding_waste_pct: float
    ideal_tflops: float
    actual_tflops: float
    compute_overhead_ratio: float
    effective_latency_ms: float
    estimated_ppl: float
    ppl_delta_vs_ideal: float
    quality_adjusted_cost: float     # combined latency + drop quality penalty proxy


def _estimate_ppl(base_ppl: float, drop_rate: float) -> float:
    """Calibrated MoE token-dropping perplexity degradation model.
    Empirical Switch/MegaBlocks curve: linear + quadratic loss penalty in drop rate.
    """
    delta_log_ppl = 0.62 * drop_rate + 1.45 * (drop_rate ** 2)
    return base_ppl * math.exp(delta_log_ppl)


def _finalize_metrics(
    cfg: MoEConfig,
    policy_name: str,
    num_experts: int,
    skew_s: float,
    processed: int,
    dropped: int,
    padded_slots: int,
    mfu: float,
) -> PolicyMetrics:
    total = cfg.total_assignments
    assert processed + dropped == total
    drop_rate = dropped / float(total)
    waste_slots = max(0, padded_slots - processed)
    # Padding waste relative to ideal routed assignments
    waste_pct = 100.0 * (padded_slots - total) / float(total)

    flops_per = cfg.flops_per_token_expert
    ideal_tflops = (total * flops_per) / 1e12
    actual_tflops = (padded_slots * flops_per) / 1e12
    overhead_ratio = actual_tflops / ideal_tflops

    # Effective latency (ms) = actual_tflops / (peak_tflops * mfu) * 1000
    latency_ms = (actual_tflops / (cfg.peak_tflops * mfu)) * 1000.0
    ppl = _estimate_ppl(cfg.base_ppl, drop_rate)
    ppl_delta = ppl - cfg.base_ppl

    # Quality-adjusted effective cost: latency_ms * (1 + 8.0 * drop_rate)
    # (Captures extra training/recompute tokens required to recover dropped-token PPL)
    qa_cost = latency_ms * (1.0 + 8.0 * drop_rate + 16.0 * (drop_rate ** 2))

    return PolicyMetrics(
        policy_name=policy_name,
        num_experts=num_experts,
        skew_s=skew_s,
        total_assignments=total,
        processed_tokens=processed,
        dropped_tokens=dropped,
        drop_rate_pct=100.0 * drop_rate,
        padded_slots=padded_slots,
        padding_waste_slots=waste_slots,
        padding_waste_pct=waste_pct,
        ideal_tflops=ideal_tflops,
        actual_tflops=actual_tflops,
        compute_overhead_ratio=overhead_ratio,
        effective_latency_ms=latency_ms,
        estimated_ppl=ppl,
        ppl_delta_vs_ideal=ppl_delta,
        quality_adjusted_cost=qa_cost,
    )


def eval_dropless_megablocks(
    cfg: MoEConfig,
    loads: np.ndarray,
    skew_s: float,
    b_tile: int | None = None,
    label: str | None = None,
) -> PolicyMetrics:
    """DropLess-MegaOpt: Dropless block-sparse grouped GEMM (MegaBlocks).
    Zero dropped tokens; per-expert padding rounded up to `b_tile` multiples.
    """
    B = cfg.b_tile if b_tile is None else b_tile
    E = len(loads)
    padded_per_expert = ((loads + B - 1) // B) * B
    padded_slots = int(padded_per_expert.sum())
    # Exact theoretical upper bound check: padding <= (B - 1) * E
    assert padded_slots - int(loads.sum()) <= (B - 1) * E
    name = label or f"DropLess-MegaOpt (B={B})"
    # Grouped block-sparse GEMM achieves ~72% MFU (small ~3% metadata/index tax vs 75% dense)
    return _finalize_metrics(
        cfg, name, E, skew_s, processed=int(loads.sum()), dropped=0, padded_slots=padded_slots, mfu=0.72
    )


def eval_fixed_cf(
    cfg: MoEConfig,
    loads: np.ndarray,
    skew_s: float,
    capacity_factor: float,
) -> PolicyMetrics:
    """Fixed Capacity-Factor (`CF`) token dropping with dense batched GEMM [E, C, d]."""
    E = len(loads)
    mean_load = cfg.total_assignments / float(E)
    C = int(math.ceil(capacity_factor * mean_load))
    processed = int(np.minimum(loads, C).sum())
    dropped = int(np.maximum(loads - C, 0).sum())
    padded_slots = E * C
    return _finalize_metrics(
        cfg,
        f"Fixed CF={capacity_factor:.2f}",
        E,
        skew_s,
        processed=processed,
        dropped=dropped,
        padded_slots=padded_slots,
        mfu=0.75,
    )


def eval_naive_dense_max_expert(
    cfg: MoEConfig,
    loads: np.ndarray,
    skew_s: float,
) -> PolicyMetrics:
    """Naive Dropless Dense-Padded Max-Expert: pads every expert to max_e(n_e)."""
    E = len(loads)
    max_load = int(loads.max())
    padded_slots = E * max_load
    return _finalize_metrics(
        cfg,
        "Naive Dense-Max-Pad",
        E,
        skew_s,
        processed=int(loads.sum()),
        dropped=0,
        padded_slots=padded_slots,
        mfu=0.75,
    )


def find_crossover_skew(
    cfg: MoEConfig,
    num_experts: int,
    capacity_factor: float,
    skew_grid: Sequence[float] | None = None,
) -> float:
    """Find earliest Zipf skew s* where DropLess-MegaOpt beats Fixed-CF in quality-adjusted cost."""
    grid = skew_grid if skew_grid is not None else [round(0.05 * i, 2) for i in range(37)]
    for s in grid:
        loads = generate_zipf_expert_loads(num_experts, cfg.total_assignments, s, cfg.seed)
        r_mega = eval_dropless_megablocks(cfg, loads, s)
        r_cf = eval_fixed_cf(cfg, loads, s, capacity_factor)
        if r_mega.quality_adjusted_cost < r_cf.quality_adjusted_cost:
            return float(s)
    return float("inf")


def run_benchmark_suite(
    cfg: MoEConfig | None = None,
    experts_list: Sequence[int] = (64, 128, 256),
    skews: Sequence[float] = (0.0, 0.4, 0.8, 1.2, 1.6, 1.8),
) -> Dict[Tuple[int, float], Dict[str, PolicyMetrics]]:
    """Run full deterministic sweep across E in {64, 128, 256} and Zipf skew s in 0.0..1.8."""
    c = cfg or MoEConfig()
    results: Dict[Tuple[int, float], Dict[str, PolicyMetrics]] = {}
    for E in experts_list:
        for s in skews:
            loads = generate_zipf_expert_loads(E, c.total_assignments, s, c.seed)
            results[(E, s)] = {
                "megablocks": eval_dropless_megablocks(c, loads, s),
                "cf_100": eval_fixed_cf(c, loads, s, 1.00),
                "cf_125": eval_fixed_cf(c, loads, s, 1.25),
                "cf_150": eval_fixed_cf(c, loads, s, 1.50),
                "dense_max": eval_naive_dense_max_expert(c, loads, s),
                "mega_b512": eval_dropless_megablocks(c, loads, s, b_tile=512, label="Oversized-Tile (B=512)"),
            }
    return results


if __name__ == "__main__":
    cfg = MoEConfig()
    suite = run_benchmark_suite(cfg)
    for E in (64, 128, 256):
        s_star_100 = find_crossover_skew(cfg, E, 1.00)
        s_star_125 = find_crossover_skew(cfg, E, 1.25)
        print(f"\n=== E={E} Experts (T={cfg.num_tokens}, top_k={cfg.top_k}, B_tile={cfg.b_tile}) | s*(CF=1.0)={s_star_100:.2f}, s*(CF=1.25)={s_star_125:.2f} ===")
        for s in (0.0, 0.8, 1.2, 1.8):
            print(f"  -- Zipf skew s={s:.1f} --")
            for k in ("megablocks", "cf_100", "cf_125", "cf_150", "dense_max", "mega_b512"):
                r = suite[(E, s)][k]
                print(
                    f"    {r.policy_name:24s} | drop={r.drop_rate_pct:5.2f}% | "
                    f"FLOPs={r.actual_tflops:6.2f}T ({r.compute_overhead_ratio:5.2f}x) | "
                    f"lat={r.effective_latency_ms:5.2f}ms | PPL={r.estimated_ppl:6.3f} (+{r.ppl_delta_vs_ideal:5.3f}) | "
                    f"QA-cost={r.quality_adjusted_cost:6.2f}"
                )
