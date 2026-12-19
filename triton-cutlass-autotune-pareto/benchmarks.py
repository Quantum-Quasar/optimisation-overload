"""Deterministic benchmark matrix comparing RoofPrune-AutoTune against baselines.

Covers H100-SXM5 and B200-SXM across:
  - FP8 & BF16 GEMM (prefill square, FFN, skinny decode M=16, wave-tail adversarial)
  - FP8 & BF16 FlashAttention-3 (prefill, long-context, skinny low-batch decode L_q=16, wave-tail)
"""

from __future__ import annotations

from dataclasses import dataclass

from autotuner import (
    TuneResult,
    generate_search_space,
    run_bayesian_ucb,
    run_exhaustive_grid,
    run_fixed_default,
    run_no_wave_quant_ablation,
    run_random_k,
    run_roofprune_autotune,
)
from hardware_specs import (
    B200_SPEC,
    H100_SPEC,
    Fa3Workload,
    GemmWorkload,
    GpuSpec,
    Workload,
)


@dataclass(frozen=True)
class BenchmarkRow:
    """Comparison row for one (GPU, Workload) pair."""

    gpu_name: str
    workload_name: str
    kernel_kind: str
    dtype: str
    regime: str
    exhaustive: TuneResult
    fixed_default: TuneResult
    random_k: TuneResult
    bayesian_ucb: TuneResult
    roofprune: TuneResult
    no_wave_quant: TuneResult

    def pct_of_peak(self, res: TuneResult) -> float:
        if self.exhaustive.best_tflops <= 0.0:
            return 0.0
        return 100.0 * res.best_tflops / self.exhaustive.best_tflops


def build_benchmark_workloads() -> list[tuple[GpuSpec, Workload]]:
    """Construct the 12-workload benchmark matrix across H100-SXM5 and B200-SXM."""
    return [
        # --- H100-SXM5 (132 SMs) FP8 & BF16 GEMM ---
        (
            H100_SPEC,
            GemmWorkload("gemm_fp8_prefill_4k", m=4096, n=4096, k=4096, dtype="fp8", regime="prefill_square"),
        ),
        (
            H100_SPEC,
            GemmWorkload("gemm_fp8_decode_m16", m=16, n=4096, k=4096, dtype="fp8", regime="skinny_decode"),
        ),
        (
            H100_SPEC,
            GemmWorkload("gemm_fp8_wavetail_h100", m=1024, n=4352, k=4096, dtype="fp8", regime="wave_tail"),
        ),
        (
            H100_SPEC,
            GemmWorkload("gemm_bf16_decode_m16", m=16, n=8192, k=4096, dtype="bf16", regime="skinny_decode"),
        ),
        # --- B200-SXM (148 SMs) FP8 & BF16 GEMM ---
        (
            B200_SPEC,
            GemmWorkload("gemm_fp8_prefill_8k", m=8192, n=8192, k=4096, dtype="fp8", regime="prefill_square"),
        ),
        (
            B200_SPEC,
            GemmWorkload("gemm_fp8_decode_m16", m=16, n=4096, k=4096, dtype="fp8", regime="skinny_decode"),
        ),
        (
            B200_SPEC,
            GemmWorkload("gemm_bf16_wavetail_b200", m=1024, n=4864, k=4096, dtype="bf16", regime="wave_tail"),
        ),
        (
            B200_SPEC,
            GemmWorkload("gemm_bf16_prefill_ffn", m=4096, n=14336, k=4096, dtype="bf16", regime="prefill_ffn"),
        ),
        # --- H100-SXM5 & B200-SXM FlashAttention-3 (FP8 & BF16) ---
        (
            H100_SPEC,
            Fa3Workload(
                "fa3_fp8_prefill_4k", batch=4, heads=32, seq_q=4096, seq_kv=4096,
                head_dim=128, dtype="fp8", causal=True, regime="prefill",
            ),
        ),
        (
            H100_SPEC,
            Fa3Workload(
                "fa3_bf16_decode_lq16", batch=2, heads=16, seq_q=16, seq_kv=16384,
                head_dim=128, dtype="bf16", causal=False, regime="skinny_decode",
            ),
        ),
        (
            B200_SPEC,
            Fa3Workload(
                "fa3_fp8_longctx_16k", batch=2, heads=32, seq_q=16384, seq_kv=16384,
                head_dim=128, dtype="fp8", causal=True, regime="long_context",
            ),
        ),
        (
            B200_SPEC,
            Fa3Workload(
                "fa3_bf16_wavetail_b200", batch=1, heads=19, seq_q=1024, seq_kv=4096,
                head_dim=128, dtype="bf16", causal=False, regime="wave_tail",
            ),
        ),
    ]


def run_benchmark_matrix(seed: int = 42, baseline_k: int = 48) -> list[BenchmarkRow]:
    """Run all 6 autotuners across the full 12-workload H100/B200 benchmark matrix."""
    rows: list[BenchmarkRow] = []
    space_cache: dict[str, list] = {}

    for idx, (gpu, wl) in enumerate(build_benchmark_workloads()):
        if wl.kernel_kind not in space_cache:
            space_cache[wl.kernel_kind] = generate_search_space(wl)
        space = space_cache[wl.kernel_kind]

        exh, eval_cache = run_exhaustive_grid(gpu, wl, space)
        fixed = run_fixed_default(gpu, wl, space)
        rand = run_random_k(gpu, wl, space, k=baseline_k, seed=seed + idx, eval_cache=eval_cache)
        bayes = run_bayesian_ucb(
            gpu, wl, space, k=baseline_k, init_points=12, seed=seed + 100 + idx, eval_cache=eval_cache
        )
        roof = run_roofprune_autotune(gpu, wl, space, eval_cache=eval_cache)
        nowave = run_no_wave_quant_ablation(gpu, wl, space, top_k=8, eval_cache=eval_cache)

        rows.append(
            BenchmarkRow(
                gpu_name=gpu.name,
                workload_name=wl.name,
                kernel_kind=wl.kernel_kind,
                dtype=wl.dtype,
                regime=wl.regime,
                exhaustive=exh,
                fixed_default=fixed,
                random_k=rand,
                bayesian_ucb=bayes,
                roofprune=roof,
                no_wave_quant=nowave,
            )
        )
    return rows


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    results = run_benchmark_matrix()
    elapsed = time.perf_counter() - t0
    print(f"Completed {len(results)} workloads in {elapsed:.2f}s\n")
    header = (
        f"{'GPU':<10} {'Workload':<24} {'Exh TF':>8} {'Exh(s)':>7} "
        f"{'Fix%':>6} {'Rnd%':>6} {'Bay%':>6} {'NoWv%':>6} "
        f"{'Roof%':>6} {'Redx':>6} {'Rf(s)':>6} {'Eval':>4} {'Par':>4}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.gpu_name:<10} {r.workload_name:<24} "
            f"{r.exhaustive.best_tflops:>8.1f} {r.exhaustive.compile_and_bench_time_s:>7.1f} "
            f"{r.pct_of_peak(r.fixed_default):>6.1f} "
            f"{r.pct_of_peak(r.random_k):>6.1f} "
            f"{r.pct_of_peak(r.bayesian_ucb):>6.1f} "
            f"{r.pct_of_peak(r.no_wave_quant):>6.1f} "
            f"{r.pct_of_peak(r.roofprune):>6.1f} "
            f"{r.roofprune.search_reduction_ratio:>6.1f} "
            f"{r.roofprune.compile_and_bench_time_s:>6.1f} "
            f"{r.roofprune.configs_evaluated:>4d} "
            f"{r.roofprune.pareto_front_size:>4d}"
        )
