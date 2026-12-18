"""Multi-pathway crossover solver, SLO-constrained Pareto analysis, and stress-test suite."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional

from hardware import (
    B200_SXM,
    GROQ_LPU,
    H100_SXM5,
    HARDWARE_PROFILES,
    HardwareSpec,
    WSE3_MEMORYX_STREAM,
    WSE3_PINNED,
)
from models import LLAMA3_8B, LLAMA3_70B, LLAMA3_405B, MODELS, ModelSpec
from simulator import (
    DecodeMetrics,
    min_chips_required,
    simulate_decode_step,
    sram_capacity_wall,
)

BATCH_SIZES = [1, 4, 16, 64, 256]
CONTEXT_LENGTHS = [1024, 8192, 32768, 131072]


@dataclass(frozen=True)
class CrossoverResult:
    """Exact crossover boundary where GPU surpasses SRAM-first accelerator."""

    sram_hw: str
    gpu_hw: str
    model_name: str
    metric: str  # "cost_per_1m_tokens" or "tok_s_per_kw"
    fixed_axis_name: str  # "seq_len" or "batch_size"
    fixed_axis_value: int
    crossover_value: Optional[int]  # B* or L* (None if GPU never surpasses in range)
    gpu_wins_at_min: bool
    sram_value_at_crossover: Optional[float]
    gpu_value_at_crossover: Optional[float]


def run_full_sweep(
    models: Optional[Dict[str, ModelSpec]] = None,
    hardwares: Optional[Dict[str, HardwareSpec]] = None,
    batch_sizes: Optional[List[int]] = None,
    context_lengths: Optional[List[int]] = None,
    precision: str = "fp8",
) -> List[DecodeMetrics]:
    """Run full Cartesian sweep over models x hardware x batch sizes x context lengths."""
    models = models or MODELS
    hardwares = hardwares or HARDWARE_PROFILES
    batch_sizes = batch_sizes or BATCH_SIZES
    context_lengths = context_lengths or CONTEXT_LENGTHS

    results: List[DecodeMetrics] = []
    for model in models.values():
        for hw in hardwares.values():
            for L in context_lengths:
                for B in batch_sizes:
                    results.append(simulate_decode_step(hw, model, B, L, precision=precision))
    return results


def _gpu_beats_sram(gpu_m: DecodeMetrics, sram_m: DecodeMetrics, metric: str) -> bool:
    if metric == "cost_per_1m_tokens":
        return gpu_m.cost_per_1m_tokens_usd < sram_m.cost_per_1m_tokens_usd
    if metric == "tok_s_per_kw":
        return gpu_m.tok_s_per_kw > sram_m.tok_s_per_kw
    if metric == "tok_s_per_40kw_rack":
        return gpu_m.tok_s_per_40kw_rack > sram_m.tok_s_per_40kw_rack
    raise ValueError(f"Unsupported metric: {metric}")


def _metric_val(m: DecodeMetrics, metric: str) -> float:
    if metric == "cost_per_1m_tokens":
        return m.cost_per_1m_tokens_usd
    if metric == "tok_s_per_kw":
        return m.tok_s_per_kw
    if metric == "tok_s_per_40kw_rack":
        return m.tok_s_per_40kw_rack
    raise ValueError(f"Unsupported metric: {metric}")


def find_crossover_batch(
    sram_hw: HardwareSpec,
    gpu_hw: HardwareSpec,
    model: ModelSpec,
    seq_len: int,
    metric: str = "cost_per_1m_tokens",
    precision: str = "fp8",
    b_max_search: int = 512,
    tpot_slo_ms: Optional[float] = None,
) -> CrossoverResult:
    """Find smallest integer batch size B* >= 1 where `gpu_hw` surpasses `sram_hw` on `metric`.

    If `tpot_slo_ms` is provided, each architecture scales `n_chips` (up to TP8 for GPUs)
    to satisfy `t_step_ms <= tpot_slo_ms`; if an architecture cannot meet the SLO at a given B,
    it is treated as infeasible (loses to any feasible architecture).
    """

    def _eval(hw: HardwareSpec, b: int) -> Optional[DecodeMetrics]:
        if tpot_slo_ms is None:
            return simulate_decode_step(hw, model, b, seq_len, precision=precision)
        n_min = min_chips_required(hw, model, b, seq_len, precision=precision)
        candidates = [n_min]
        if hw.arch_class == "hbm_gpu":
            candidates = sorted({n for n in [n_min, 2, 4, 8, 16] if n >= n_min})
        for n in candidates:
            m = simulate_decode_step(hw, model, b, seq_len, precision=precision, n_chips=n)
            if m.t_step_ms <= tpot_slo_ms:
                return m
        return None

    m_gpu_1 = _eval(gpu_hw, 1)
    m_sram_1 = _eval(sram_hw, 1)
    gpu_wins_1 = (
        m_gpu_1 is not None
        and (m_sram_1 is None or _gpu_beats_sram(m_gpu_1, m_sram_1, metric))
    )
    if gpu_wins_1:
        return CrossoverResult(
            sram_hw=sram_hw.name,
            gpu_hw=gpu_hw.name,
            model_name=model.name,
            metric=metric,
            fixed_axis_name="seq_len",
            fixed_axis_value=seq_len,
            crossover_value=1,
            gpu_wins_at_min=True,
            sram_value_at_crossover=_metric_val(m_sram_1, metric) if m_sram_1 else None,
            gpu_value_at_crossover=_metric_val(m_gpu_1, metric),
        )

    for b in range(2, b_max_search + 1):
        m_gpu = _eval(gpu_hw, b)
        m_sram = _eval(sram_hw, b)
        if m_gpu is not None and (m_sram is None or _gpu_beats_sram(m_gpu, m_sram, metric)):
            return CrossoverResult(
                sram_hw=sram_hw.name,
                gpu_hw=gpu_hw.name,
                model_name=model.name,
                metric=metric,
                fixed_axis_name="seq_len",
                fixed_axis_value=seq_len,
                crossover_value=b,
                gpu_wins_at_min=False,
                sram_value_at_crossover=_metric_val(m_sram, metric) if m_sram else None,
                gpu_value_at_crossover=_metric_val(m_gpu, metric),
            )

    return CrossoverResult(
        sram_hw=sram_hw.name,
        gpu_hw=gpu_hw.name,
        model_name=model.name,
        metric=metric,
        fixed_axis_name="seq_len",
        fixed_axis_value=seq_len,
        crossover_value=None,
        gpu_wins_at_min=False,
        sram_value_at_crossover=None,
        gpu_value_at_crossover=None,
    )


def find_crossover_context(
    sram_hw: HardwareSpec,
    gpu_hw: HardwareSpec,
    model: ModelSpec,
    batch_size: int,
    metric: str = "cost_per_1m_tokens",
    precision: str = "fp8",
    l_min: int = 256,
    l_max: int = 262_144,
    l_step: int = 256,
) -> CrossoverResult:
    """Find smallest context length L* (in steps of l_step) where `gpu_hw` surpasses `sram_hw`."""
    m_gpu_0 = simulate_decode_step(gpu_hw, model, batch_size, l_min, precision=precision)
    m_sram_0 = simulate_decode_step(sram_hw, model, batch_size, l_min, precision=precision)
    if _gpu_beats_sram(m_gpu_0, m_sram_0, metric):
        return CrossoverResult(
            sram_hw=sram_hw.name,
            gpu_hw=gpu_hw.name,
            model_name=model.name,
            metric=metric,
            fixed_axis_name="batch_size",
            fixed_axis_value=batch_size,
            crossover_value=l_min,
            gpu_wins_at_min=True,
            sram_value_at_crossover=_metric_val(m_sram_0, metric),
            gpu_value_at_crossover=_metric_val(m_gpu_0, metric),
        )

    for L in range(l_min + l_step, l_max + 1, l_step):
        m_gpu = simulate_decode_step(gpu_hw, model, batch_size, L, precision=precision)
        m_sram = simulate_decode_step(sram_hw, model, batch_size, L, precision=precision)
        if _gpu_beats_sram(m_gpu, m_sram, metric):
            return CrossoverResult(
                sram_hw=sram_hw.name,
                gpu_hw=gpu_hw.name,
                model_name=model.name,
                metric=metric,
                fixed_axis_name="batch_size",
                fixed_axis_value=batch_size,
                crossover_value=L,
                gpu_wins_at_min=False,
                sram_value_at_crossover=_metric_val(m_sram, metric),
                gpu_value_at_crossover=_metric_val(m_gpu, metric),
            )

    return CrossoverResult(
        sram_hw=sram_hw.name,
        gpu_hw=gpu_hw.name,
        model_name=model.name,
        metric=metric,
        fixed_axis_name="batch_size",
        fixed_axis_value=batch_size,
        crossover_value=None,
        gpu_wins_at_min=False,
        sram_value_at_crossover=None,
        gpu_value_at_crossover=None,
    )


def compute_pareto_frontier(
    points: List[DecodeMetrics],
    x_attr: str = "t_step_ms",
    y_attr: str = "cost_per_1m_tokens_usd",
    minimize_x: bool = True,
    minimize_y: bool = True,
) -> List[DecodeMetrics]:
    """Return exact non-dominated Pareto frontier in (x_attr, y_attr)."""
    ordered = sorted(
        points,
        key=lambda m: (
            getattr(m, x_attr) if minimize_x else -getattr(m, x_attr),
            getattr(m, y_attr) if minimize_y else -getattr(m, y_attr),
        ),
    )
    frontier: List[DecodeMetrics] = []
    best_y = float("inf") if minimize_y else float("-inf")
    for m in ordered:
        y = getattr(m, y_attr)
        if (minimize_y and y < best_y - 1e-12) or (not minimize_y and y > best_y + 1e-12):
            frontier.append(m)
            best_y = y
    return frontier


def stress_test_sram_long_context_wall() -> Dict[str, object]:
    """Dead End #1: SRAM-only Groq LPU serving 70B FP8 at L >= 32K, B >= 32."""
    pod_576_32k = sram_capacity_wall(GROQ_LPU, LLAMA3_70B, fixed_chips=576, seq_len=32_768, precision="fp8")
    pod_576_128k = sram_capacity_wall(GROQ_LPU, LLAMA3_70B, fixed_chips=576, seq_len=131_072, precision="fp8")

    groq_b32_32k = simulate_decode_step(GROQ_LPU, LLAMA3_70B, 32, 32_768, precision="fp8")
    groq_b64_32k = simulate_decode_step(GROQ_LPU, LLAMA3_70B, 64, 32_768, precision="fp8")
    groq_b64_128k = simulate_decode_step(GROQ_LPU, LLAMA3_70B, 64, 131_072, precision="fp8")

    b200_b32_32k = simulate_decode_step(B200_SXM, LLAMA3_70B, 32, 32_768, precision="fp8")
    b200_b64_32k = simulate_decode_step(B200_SXM, LLAMA3_70B, 64, 32_768, precision="fp8")
    b200_b64_128k = simulate_decode_step(B200_SXM, LLAMA3_70B, 64, 131_072, precision="fp8")

    groq_fixed_spill = simulate_decode_step(
        GROQ_LPU, LLAMA3_70B, 32, 32_768, precision="fp8", n_chips=576, kv_spill_bw_gb_s=64.0
    )

    # CapEx sensitivity: even if Groq LPU CapEx dropped 5x ($20K -> $4K/chip), compare at B=64, L=32K
    groq_5x_cheaper = replace(GROQ_LPU, capex_usd_per_unit=4_000.0)
    groq_cheap_b64_32k = simulate_decode_step(groq_5x_cheaper, LLAMA3_70B, 64, 32_768, precision="fp8")

    return {
        "pod_576_bmax_32k": pod_576_32k.b_max,
        "pod_576_bmax_128k": pod_576_128k.b_max,
        "pod_576_lmax_b1": pod_576_32k.l_max_at_b1,
        "groq_b32_32k": groq_b32_32k,
        "groq_b64_32k": groq_b64_32k,
        "groq_b64_128k": groq_b64_128k,
        "b200_b32_32k": b200_b32_32k,
        "b200_b64_32k": b200_b64_32k,
        "b200_b64_128k": b200_b64_128k,
        "groq_fixed_576_spill_b32_32k": groq_fixed_spill,
        "groq_5x_cheaper_b64_32k": groq_cheap_b64_32k,
    }


def stress_test_gpu_b1_hbm_ceiling() -> Dict[str, object]:
    """Dead End #2: HBM3e GPUs at B=1 ultra-low-latency streaming hitting weight-read ceiling."""
    h100_70b_b1 = simulate_decode_step(H100_SXM5, LLAMA3_70B, 1, 1024, precision="fp8")
    b200_70b_b1 = simulate_decode_step(B200_SXM, LLAMA3_70B, 1, 1024, precision="fp8")
    h100_tp8_70b_b1 = simulate_decode_step(H100_SXM5, LLAMA3_70B, 1, 1024, precision="fp8", n_chips=8)
    b200_tp8_70b_b1 = simulate_decode_step(B200_SXM, LLAMA3_70B, 1, 1024, precision="fp8", n_chips=8)
    groq_70b_b1 = simulate_decode_step(GROQ_LPU, LLAMA3_70B, 1, 1024, precision="fp8")
    wse3_70b_b1 = simulate_decode_step(WSE3_PINNED, LLAMA3_70B, 1, 1024, precision="fp8")

    return {
        "h100_min_70b_b1": h100_70b_b1,
        "b200_min_70b_b1": b200_70b_b1,
        "h100_tp8_70b_b1": h100_tp8_70b_b1,
        "b200_tp8_70b_b1": b200_tp8_70b_b1,
        "groq_70b_b1": groq_70b_b1,
        "wse3_pinned_70b_b1": wse3_70b_b1,
    }


def stress_test_naive_offwafer_streaming() -> Dict[str, object]:
    """Dead End #3: Naive off-wafer weight streaming at B=1 regressing to MemoryX/DRAM/PCIe BW."""
    wse3_pinned_b1 = simulate_decode_step(WSE3_PINNED, LLAMA3_70B, 1, 1024, precision="fp8")
    wse3_memx_1200_b1 = simulate_decode_step(
        WSE3_MEMORYX_STREAM, LLAMA3_70B, 1, 1024, precision="fp8", n_chips=1, stream_bw_override_tb_s=1.2
    )
    wse3_dram_200_b1 = simulate_decode_step(
        WSE3_MEMORYX_STREAM, LLAMA3_70B, 1, 1024, precision="fp8", n_chips=1, stream_bw_override_tb_s=0.20
    )
    wse3_pcie5_64_b1 = simulate_decode_step(
        WSE3_MEMORYX_STREAM, LLAMA3_70B, 1, 1024, precision="fp8", n_chips=1, stream_bw_override_tb_s=0.064
    )
    wse3_memx_1200_b64 = simulate_decode_step(
        WSE3_MEMORYX_STREAM, LLAMA3_70B, 64, 1024, precision="fp8", n_chips=1, stream_bw_override_tb_s=1.2
    )
    return {
        "wse3_pinned_b1": wse3_pinned_b1,
        "wse3_memx_1200_b1": wse3_memx_1200_b1,
        "wse3_dram_200_b1": wse3_dram_200_b1,
        "wse3_pcie5_64_b1": wse3_pcie5_64_b1,
        "wse3_memx_1200_b64": wse3_memx_1200_b64,
    }


def print_summary_report() -> None:
    """Print concise diagnostic summary of hardware profiles, crossovers, and stress tests."""
    print("=== Hardware Ridge Points & Memory Economics (FP8) ===")
    for hw in HARDWARE_PROFILES.values():
        print(
            f"  {hw.name:22s} | Mem={hw.mem_capacity_gb:6.3f} GB | BW={hw.mem_bw_tb_s:8.2f} TB/s | "
            f"I*={hw.ridge_point('fp8'):6.2f} | TFLOP/GB={hw.compute_to_memory_ratio('fp8'):7.1f} | "
            f"$/GB=${hw.capex_per_gb_usd:9,.1f} | TCO=${hw.hourly_tco_usd:6.2f}/hr"
        )

    print("\n=== Llama-3-70B FP8 Representative Operating Points ===")
    for L in [1024, 32768]:
        for B in [1, 16, 64]:
            print(f"\n--- Llama-3-70B FP8 | B={B}, L={L} ---")
            for hw in [H100_SXM5, B200_SXM, GROQ_LPU, WSE3_PINNED, WSE3_MEMORYX_STREAM]:
                m = simulate_decode_step(hw, LLAMA3_70B, B, L, precision="fp8")
                print(
                    f"  {hw.name:22s} | chips={m.n_chips:4d} | TPOT={m.t_step_ms:6.2f} ms "
                    f"({m.tok_s_per_user:7.1f} tok/s/u) | cluster={m.cluster_tok_s:8.1f} tok/s | "
                    f"tok/s/kW={m.tok_s_per_kw:6.1f} | $/1M={m.cost_per_1m_tokens_usd:7.3f} | "
                    f"bn={m.bottleneck}"
                )

    print("\n=== Exact Crossovers: H100 vs WSE3-Pinned (tok/s/kW) ===")
    for mname, model in MODELS.items():
        for L in [1024, 8192, 32768]:
            c = find_crossover_batch(WSE3_PINNED, H100_SXM5, model, L, metric="tok_s_per_kw")
            print(f"  {model.name:12s} | L={L:6d} -> B*={c.crossover_value} (gpu_wins@B=1: {c.gpu_wins_at_min})")

    print("\n=== Exact SLO-Constrained Crossovers: B200 vs WSE3-Pinned (70B FP8, TPOT <= 5 ms) ===")
    for metric in ["cost_per_1m_tokens", "tok_s_per_kw"]:
        for L in [1024, 8192, 32768]:
            c = find_crossover_batch(WSE3_PINNED, B200_SXM, LLAMA3_70B, L, metric=metric, tpot_slo_ms=5.0)
            print(f"  {metric:18s} | L={L:6d} -> B*={c.crossover_value} (gpu_wins@B=1: {c.gpu_wins_at_min})")

    print("\n=== Stress Test 1: SRAM Long-Context KV Wall (70B FP8) ===")
    st1 = stress_test_sram_long_context_wall()
    print(f"  576-chip Groq pod B_max(32K) = {st1['pod_576_bmax_32k']}, B_max(128K) = {st1['pod_576_bmax_128k']}, L_max(B=1) = {st1['pod_576_lmax_b1']:,}")
    for k in ["groq_b32_32k", "groq_b64_32k", "groq_b64_128k", "groq_5x_cheaper_b64_32k", "b200_b32_32k", "b200_b64_32k", "b200_b64_128k"]:
        m = st1[k]
        print(f"  {k:24s}: chips={m.n_chips:4d}, TPOT={m.t_step_ms:6.2f}ms, $/1M=${m.cost_per_1m_tokens_usd:7.3f}, tok/s/kW={m.tok_s_per_kw:6.1f}")

    print("\n=== Stress Test 2: GPU B=1 HBM3e Weight-Read Ceiling (70B FP8, L=1K) ===")
    st2 = stress_test_gpu_b1_hbm_ceiling()
    for k, m in st2.items():
        print(f"  {k:22s}: chips={m.n_chips:4d}, TPOT={m.t_step_ms:6.2f}ms ({m.tok_s_per_user:7.1f} tok/s/u), bn={m.bottleneck}")

    print("\n=== Stress Test 3: Naive Off-Wafer Streaming at B=1 (70B FP8) ===")
    st3 = stress_test_naive_offwafer_streaming()
    for k, m in st3.items():
        print(f"  {k:22s}: TPOT={m.t_step_ms:8.2f}ms ({m.tok_s_per_user:7.1f} tok/s/u), bn={m.bottleneck}")


if __name__ == "__main__":
    print_summary_report()
