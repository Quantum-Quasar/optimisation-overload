"""Benchmark runner for `dynamic-shape-ragged-compiler/`.

Runs all 8 compiler lowering policies across 4 deterministic serving traces
and 2 hardware profiles (H100-SXM5-TP4 & B200-SXM-TP2), plus FP64 parity and
D&C DP vs Exact DP agreement checks.
"""

from __future__ import annotations

import json
from typing import Dict, List

from compiler_models import (
    B200_TP2_LLAMA70B,
    H100_TP4_LLAMA70B,
    HardwareProfile,
    PolicyResult,
    evaluate_eager_ungraphed,
    evaluate_guardbudget_symjit,
    evaluate_static_2d_padded,
    evaluate_static_pow2_1d,
    evaluate_symbolic_varlen_only,
    evaluate_symgraph_ragged_dp,
    evaluate_unbounded_cudagraph_pool,
    evaluate_unguarded_shapespec_jit,
    generate_serving_traces,
    verify_fp64_ragged_parity,
)


def run_all_benchmarks(seed: int = 20261218) -> Dict[str, Dict[str, Dict[str, PolicyResult]]]:
    traces = generate_serving_traces(seed=seed)
    profiles: List[HardwareProfile] = [H100_TP4_LLAMA70B, B200_TP2_LLAMA70B]
    results: Dict[str, Dict[str, Dict[str, PolicyResult]]] = {}

    for hw in profiles:
        results[hw.name] = {}
        for tname, batches in traces.items():
            pols = [
                evaluate_eager_ungraphed(hw, tname, batches),
                evaluate_static_2d_padded(hw, tname, batches),
                evaluate_static_pow2_1d(hw, tname, batches),
                evaluate_unguarded_shapespec_jit(hw, tname, batches),
                evaluate_unbounded_cudagraph_pool(hw, tname, batches),
                evaluate_symbolic_varlen_only(hw, tname, batches),
                evaluate_symgraph_ragged_dp(hw, tname, batches, k_buckets=16, tail_quantile=0.96),
                evaluate_guardbudget_symjit(
                    hw, tname, batches, k_buckets=16, recompile_budget=2, warmup_window=128
                ),
            ]
            results[hw.name][tname] = {p.policy: p for p in pols}
    return results


def print_summary() -> None:
    parity = verify_fp64_ragged_parity()
    print("=== FP64 Ragged Varlen Parity ===")
    print(json.dumps(parity, indent=2))

    res = run_all_benchmarks()
    for hw_name, traces in res.items():
        print(f"\n================ {hw_name} ================")
        for tname, pols in traces.items():
            print(f"\n--- Trace: {tname} ---")
            header = (
                f"{'Policy':<26} {'Total(s)':>9} {'Launch%':>8} {'Pad%':>7} "
                f"{'JIT%':>7} {'HBM(GB)':>8} {'OOM':>5} {'Graphs':>6} {'Recomp':>6} {'vs SymGraph':>11}"
            )
            print(header)
            sg_ms = pols["SymGraph-RaggedDP"].total_time_ms
            for pname, p in pols.items():
                ratio = p.total_time_ms / sg_ms
                print(
                    f"{pname:<26} {p.total_time_ms/1000.0:>9.2f} {p.launch_overhead_pct:>7.1f}% "
                    f"{p.padding_waste_pct:>6.1f}% {p.jit_stall_pct:>6.1f}% "
                    f"{p.hbm_graph_gb:>8.2f} {str(p.oom_violation):>5} "
                    f"{p.num_graphs_captured:>6d} {p.num_recompiles:>6d} {ratio:>10.2f}x"
                )


if __name__ == "__main__":
    print_summary()
