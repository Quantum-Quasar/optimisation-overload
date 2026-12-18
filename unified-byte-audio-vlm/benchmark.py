"""Benchmark runner for `unified-byte-audio-vlm` (Wave 16 — Frontier #10)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

from algorithms import SimulationMetrics, run_method
from workloads import build_workloads

METHODS: List[str] = [
    "omni_patch_router",
    "static_bpe_fixed_vit_50hz",
    "unguarded_global_pruning",
    "unguarded_blt_duplex",
    "noncausal_batch_pooled",
    "irreversible_visual_drop",
]


def run_all_benchmarks(seed: int = 2026) -> Dict[str, Dict[str, dict]]:
    workloads = build_workloads(seed=seed)
    results: Dict[str, Dict[str, dict]] = {}
    for wl in workloads:
        results[wl.name] = {}
        for m in METHODS:
            res: SimulationMetrics = run_method(wl, m)
            results[wl.name][m] = asdict(res)
    return results


def print_summary(results: Dict[str, Dict[str, dict]]) -> None:
    for wl_name, methods in results.items():
        print(f"\n=== Workload: {wl_name} ===")
        header = (
            f"{'Method':<27} {'TFLOP/s':>8} {'KV MiB/m':>9} {'p95 ms':>8} "
            f"{'SLA':>5} {'OCR%':>6} {'T2-BG%':>7} {'bpb':>6} {'P_avg':>6} {'MaxTok':>6}"
        )
        print(header)
        print("-" * len(header))
        for m, r in methods.items():
            sla = "PASS" if r["duplex_sla_pass"] else "FAIL"
            print(
                f"{m:<27} {r['tflops_per_sec']:>8.3f} {r['kv_mib_per_min']:>9.1f} "
                f"{r['duplex_p95_ms']:>8.1f} {sla:>5} {r['turn1_ocr_recall_pct']:>6.1f} "
                f"{r['turn2_bg_recall_pct']:>7.1f} {r['byte_bpb']:>6.3f} "
                f"{r['mean_patch_bytes']:>6.2f} {r['max_tick_tokens']:>6d}"
            )


def main() -> None:
    results = run_all_benchmarks(seed=2026)
    print_summary(results)
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
