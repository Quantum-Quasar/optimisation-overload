"""Deterministic benchmark suite for `multi-tenant-slo-gpu-mig-mps` (Wave 21).

Evaluates:
  1. 5-way comparison on 1000-tick multi-tenant H100 serving trace (`seed=42`):
     Dedicated-Unshared, Temporal-TimeSlice, Uncapped-CUDA-MPS, Static-MIG-3g2g2g,
     and novel `HybMIG-MPS-Gate`.
  2. All 4 `[NOT PROMISING]` graveyard probes (`G1`–`G4`):
     - G1: Temporal time-slicing p99 TPOT collapse
     - G2: Uncapped CUDA MPS HBM/L2 contention cliff
     - G3: Static `7x1g.10gb` MIG fragmentation on 70B FP8 / 8B BF16 models
     - G4: Ungated MPS co-location inside `4g` without admission throttling
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from gpu_fabric import default_h100_fabric
from schedulers import (
    DECODE_SLO_MS,
    EMBED_SLO_MS,
    run_dedicated_unshared,
    run_hybmig_mps_gate,
    run_static_mig,
    run_temporal_timeslicing,
    run_uncapped_mps,
)
from workloads import generate_multitenant_trace


def run_all_benchmarks(save_json: bool = False) -> dict:
    fabric = default_h100_fabric()
    trace = generate_multitenant_trace(
        num_ticks=1000, embed_duty_cycle=0.40, prefill_burst_prob=0.35, seed=42
    )

    # 1. Core 5-way comparison
    policies = [
        run_dedicated_unshared(fabric, trace),
        run_temporal_timeslicing(fabric, trace),
        run_uncapped_mps(fabric, trace),
        run_static_mig(fabric, trace),
        run_hybmig_mps_gate(fabric, trace, enable_admission_gate=True, prefill_bw_cap=0.45),
    ]
    rows = [asdict(p) for p in policies]

    by_name = {r["policy_name"]: r for r in rows}

    # 2. Graveyard probes G1 - G4
    # G1: Temporal time-slicing p99 TPOT collapse
    g1_ts = by_name["Temporal-TimeSlice"]
    g1_hyb = by_name["HybMIG-MPS-Gate"]

    # G2: Uncapped MPS HBM/L2 contention cliff
    g2_mps = by_name["Uncapped-CUDA-MPS"]

    # G3: Static 7x1g.10gb MIG fragmentation on 70B FP8 (70 GB) and 8B BF16 (16 GB)
    mig_7x1g = ["1g.10gb"] * 7
    g3_70b = fabric.check_model_placement_on_mig(70.0, mig_7x1g)
    g3_8b = fabric.check_model_placement_on_mig(16.0, mig_7x1g)

    # G4: Ungated MPS inside 4g partition (no admission gate)
    g4_ungated = asdict(
        run_hybmig_mps_gate(
            fabric,
            trace,
            enable_admission_gate=False,
            name="HybMIG-MPS-Ungated",
        )
    )

    summary = {
        "hardware": {
            "gpu": "H100-80GB SXM",
            "total_mig_slices": fabric.total_mig_slices,
            "total_hbm_gb": fabric.total_hbm_gb,
            "total_hbm_bw_gbps": fabric.total_hbm_bw_gbps,
            "total_compute_tflops": fabric.total_compute_tflops,
            "decode_slo_ms": DECODE_SLO_MS,
            "embed_slo_ms": EMBED_SLO_MS,
        },
        "five_way_comparison": rows,
        "graveyard_probes": {
            "G1_temporal_timeslice_p99_collapse": {
                "quantum_ms": fabric.time_slice_quantum_ms,
                "ctx_switch_ms": fabric.context_switch_ms,
                "decode_p99_ms": g1_ts["decode_p99_ms"],
                "decode_slo_attainment": g1_ts["decode_slo_attainment"],
                "hybmig_decode_p99_ms": g1_hyb["decode_p99_ms"],
                "hybmig_decode_slo_attainment": g1_hyb["decode_slo_attainment"],
                "p99_inflation_vs_hybmig": g1_ts["decode_p99_ms"] / g1_hyb["decode_p99_ms"],
            },
            "G2_uncapped_mps_hbm_l2_cliff": {
                "mps_decode_p99_ms": g2_mps["decode_p99_ms"],
                "mps_decode_slo_attainment": g2_mps["decode_slo_attainment"],
                "hybmig_decode_p99_ms": g1_hyb["decode_p99_ms"],
                "hybmig_decode_slo_attainment": g1_hyb["decode_slo_attainment"],
                "p99_inflation_vs_hybmig": g2_mps["decode_p99_ms"] / g1_hyb["decode_p99_ms"],
            },
            "G3_static_7x1g_mig_fragmentation": {
                "model_70b_fp8": g3_70b,
                "model_8b_bf16": g3_8b,
            },
            "G4_ungated_4g_mps_embed_slo_breach": {
                "ungated_decode_p99_ms": g4_ungated["decode_p99_ms"],
                "ungated_embed_p99_ms": g4_ungated["embed_p99_ms"],
                "ungated_embed_slo_attainment": g4_ungated["embed_slo_attainment"],
                "gated_embed_p99_ms": g1_hyb["embed_p99_ms"],
                "gated_embed_slo_attainment": g1_hyb["embed_slo_attainment"],
            },
        },
    }

    if save_json:
        out_dir = Path(__file__).resolve().parent / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    return summary


if __name__ == "__main__":
    res = run_all_benchmarks(save_json=True)
    print(json.dumps(res, indent=2))
