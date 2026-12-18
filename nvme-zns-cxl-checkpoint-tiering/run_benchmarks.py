"""Deterministic benchmark runner for `nvme-zns-cxl-checkpoint-tiering/` (Wave 22).

Runs all 7 pathways across 3 workloads:
  - Workload A (`train_ckpt_kv_stream`, seed=42): Periodic async checkpoints + KV spills + dataset reads
  - Workload B (`heavy_burst_ckpt`, seed=101): High-frequency 18 GB/s checkpoint bursts + heavy reads
  - Workload C (`multi_rank_open_zone_stress`, seed=202): 48 concurrent GPU ranks vs max_open_zones=14
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from simulator import run_simulation
from storage_hardware import DEFAULT_HARDWARE
from workloads import (
    generate_heavy_burst_ckpt,
    generate_multi_rank_open_zone_stress,
    generate_train_ckpt_kv_stream,
)

LAB_DIR = Path(__file__).resolve().parent

ALL_PATHWAYS: List[str] = [
    "ZoneSeg-CXL-ZNS+CXL-CoalesceRing",
    "ZoneSeg-ZNS-NoCXL",
    "Conventional-FTL-NVMe",
    "DeadEnd-Mixed-Stream-ZNS",
    "DeadEnd-Unbounded-Open-Zones-ZNS",
    "DeadEnd-Unaligned-Small-FTL",
    "DeadEnd-Direct-ZNS-No-CXL-Ring",
]


def run_all_benchmarks(save_json: bool = True) -> Dict[str, Any]:
    hw = DEFAULT_HARDWARE
    workloads = [
        generate_train_ckpt_kv_stream(seed=42),
        generate_heavy_burst_ckpt(seed=101),
        generate_multi_rank_open_zone_stress(seed=202),
    ]

    results: Dict[str, Any] = {}
    for trace in workloads:
        wl_res: Dict[str, Any] = {}
        for pathway in ALL_PATHWAYS:
            metrics = run_simulation(trace, pathway, hw=hw)
            wl_res[pathway] = metrics.to_dict()
        results[trace.name] = wl_res

    # Granularity sweep for padding WAF & unaligned FTL bandwidth collapse
    granularity_sweep = []
    for io_kb in (4, 16, 32, 64, 128, 256):
        granularity_sweep.append(
            {
                "io_kb": io_kb,
                "direct_zns_padding_waf": round(hw.padding_waf_for_direct_zns(io_kb), 3),
                "cxl_coalesced_waf": 1.0,
                "ftl_effective_write_bw_gbps": round(hw.unaligned_ftl_write_bw_gbps(io_kb), 3),
                "ftl_bw_collapse_vs_seq": round(
                    hw.seq_write_bw_gbps / hw.unaligned_ftl_write_bw_gbps(io_kb), 3
                ),
            }
        )
    results["granularity_sweep"] = granularity_sweep

    # Exact CXL ring sizing formula check
    results["cxl_ring_sizing"] = {
        "workload_a_min_ring_gb": round(hw.min_cxl_ring_gb(12.0, 12.0, 3), 4),
        "workload_b_min_ring_gb": round(hw.min_cxl_ring_gb(18.0, 18.0, 3), 4),
        "provisioned_cxl_ring_gb": hw.cxl_ring_capacity_gb,
    }

    if save_json:
        out_dir = LAB_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "benchmark_summary.json"
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def _print_table(title: str, wl_results: Dict[str, Dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Pathway':<35} {'WAF':>6} {'DWPD':>5} {'Life(y)':>7} "
        f"{'OpenZ':>5} {'Rej':>5} {'GCStl':>5} "
        f"{'RdP99ms':>8} {'WrP99ms':>8} {'CkptGB/s':>8} {'Stall(s)':>8}"
    )
    print(header)
    print("-" * len(header))
    for pw, m in wl_results.items():
        print(
            f"{pw:<35} {m['waf']:>6.3f} {m['effective_dwpd']:>5.2f} {m['endurance_lifetime_years']:>7.2f} "
            f"{m['max_open_zones_observed']:>5d} {m['open_zone_rejections']:>5d} {m['gc_stall_events']:>5d} "
            f"{m['read_p99_ms']:>8.3f} {m['write_p99_ms']:>8.3f} {m['effective_ckpt_throughput_gbps']:>8.2f} "
            f"{m['gpu_ckpt_stall_s']:>8.2f}"
        )


if __name__ == "__main__":
    summary = run_all_benchmarks(save_json=True)
    for wl_name in ("train_ckpt_kv_stream", "heavy_burst_ckpt", "multi_rank_open_zone_stress"):
        _print_table(wl_name, summary[wl_name])
    print("\n=== Granularity Sweep (Direct ZNS Padding WAF vs Unaligned FTL BW) ===")
    for row in summary["granularity_sweep"]:
        print(row)
