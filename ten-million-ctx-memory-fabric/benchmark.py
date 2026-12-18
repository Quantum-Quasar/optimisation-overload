"""
Benchmark suite for `ten-million-ctx-memory-fabric/` (Wave 25 — 2028+ Frontier #4).
Sweeps 1M–10M context lengths across Llama-3-70B-GQA8 (2-GPU & 1-GPU slices)
and DeepSeek-671B-MoE-MLA (1-GPU slice) for all 6 pathways.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fabric_model import (
    DEEPSEEK_671B_MOE_MLA,
    LLAMA3_70B_GQA8,
    FabricHardwareSpec,
    verify_pim_sketch_exactness,
)
from simulator import simulate_pathway

PATHWAYS = [
    "omnitier_hysteresis",
    "omnitier_no_hysteresis",
    "hbm_only",
    "naive_2tier_conv_nvme",
    "uncoordinated_4tier_lru",
    "full_10m_cxl_nopim",
]

WORKLOADS = [
    ("RepoAgent-10M", 42),
    ("EnterpriseRAG-10M", 101),
    ("AdversarialDrift-10M", 202),
]

CONTEXT_SWEEP = [1_000_000, 4_000_000, 10_000_000]


def run_full_benchmark() -> Dict[str, object]:
    hw = FabricHardwareSpec()
    exactness = verify_pim_sketch_exactness(seed=42)

    # Headline 10M configurations:
    # - DeepSeek-671B-MoE-MLA (0.70 TB KV at 10M): 1-GPU Rubin-HBM4-PIM slice
    # - Llama-3-70B-GQA8 (3.28 TB KV at 10M): 2-GPU Rubin-HBM4-PIM slice (9x fewer than 18-GPU HBM-only)
    configs = [
        (DEEPSEEK_671B_MOE_MLA, 1),
        (LLAMA3_70B_GQA8, 2),
    ]

    results_10m: List[Dict[str, object]] = []
    for model, ng in configs:
        for workload, seed in WORKLOADS:
            for pathway in PATHWAYS:
                res = simulate_pathway(
                    pathway=pathway,
                    model=model,
                    context_tokens=10_000_000,
                    workload=workload,
                    n_steps=160,
                    seed=seed,
                    hw=hw,
                    n_gpus=ng,
                )
                results_10m.append(res.__dict__)

    sweep_70b: List[Dict[str, object]] = []
    for ctx in CONTEXT_SWEEP:
        for pathway in ("omnitier_hysteresis", "hbm_only", "naive_2tier_conv_nvme", "uncoordinated_4tier_lru"):
            res = simulate_pathway(
                pathway=pathway,
                model=LLAMA3_70B_GQA8,
                context_tokens=ctx,
                workload="RepoAgent-10M",
                n_steps=120,
                seed=42,
                hw=hw,
                n_gpus=2,
            )
            sweep_70b.append(res.__dict__)

    return {
        "exactness": exactness,
        "results_10m": results_10m,
        "sweep_70b": sweep_70b,
    }


def print_summary(data: Dict[str, object]) -> None:
    ex = data["exactness"]
    print("=== PIM-Sketch Upper-Bound Admissibility & FP64 Attention Gather Parity ===")
    print(
        f"Admissibility violations: {ex['admissibility_violations']} | "
        f"Min slack: {ex['min_upper_bound_slack']:.3e} | "
        f"Max abs err: {ex['max_abs_err']:.3e} | Rel L2: {ex['rel_l2_err']:.3e}\n"
    )

    for wl in ("RepoAgent-10M", "EnterpriseRAG-10M", "AdversarialDrift-10M"):
        print(f"=== 10M-Token Context Serving ({wl}) ===")
        header = (
            f"{'Model':<22} {'Pathway':<24} {'GPUs':>4} {'p99_ov(ms)':>10} {'Sub-ms%':>7} "
            f"{'CXL_rho':>7} {'WAF':>6} {'BI(GB)':>7} {'MigAmp':>6} {'$/1M':>8}"
        )
        print(header)
        print("-" * len(header))
        for r in data["results_10m"]:
            if r["workload"] != wl:
                continue
            print(
                f"{r['model_name']:<22} {r['pathway']:<24} {r['n_gpus_required']:>4d} "
                f"{r['p99_fabric_overhead_ms']:>10.3f} {r['sub_ms_attainment_pct']:>7.1f} "
                f"{r['p99_cxl_rho']:>7.3f} {r['waf']:>6.3f} {r['cxl_bi_traffic_gb']:>7.2f} "
                f"{r['migration_amplification']:>6.2f} {r['cost_per_1m_tokens_usd']:>8.3f}"
            )
        print()

    print("=== Context Length Scaling (1M -> 4M -> 10M, Llama-3-70B-GQA8, 2-GPU Slice, RepoAgent) ===")
    for r in data["sweep_70b"]:
        ctx_m = r["context_tokens"] // 1_000_000
        print(
            f"{ctx_m:>2d}M | {r['pathway']:<24} | GPUs={r['n_gpus_required']:>2d} | "
            f"p99_ov={r['p99_fabric_overhead_ms']:>9.3f} ms | WAF={r['waf']:.3f} | "
            f"$/1M=${r['cost_per_1m_tokens_usd']:.3f}"
        )


if __name__ == "__main__":
    out = run_full_benchmark()
    print_summary(out)
