"""Runs the complete 3-tier KV-cache benchmark suite and adversarial falsification sweeps.

Outputs structured results to `kv-tiering-cxl-nvme/results/benchmark_summary.json`
and prints a concise quantitative summary table.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from hardware_model import (
    B200_NVLINK_C2C_RAID0,
    H100_CXL3_RAID0,
    H100_PCIE5_NVME,
    LLAMA3_70B_FP8,
    exact_admission_threshold,
    exact_expected_read_threshold,
    exact_lookahead_depth,
)
from policies import (
    POLICY_BELADY_ORACLE,
    POLICY_LOOKAHEAD_CN_BELADY,
    POLICY_LOOKAHEAD_TIERGATE,
    POLICY_OVER_AGGRESSIVE_PREFETCH,
    POLICY_PREFIX_LFU_LRU,
    POLICY_REACTIVE_LRU,
    POLICY_SMALL_PAGE_4K,
    POLICY_SYNC_NVME_DECODE,
    POLICY_TIERGATE_KV,
    PolicyConfig,
)
from simulator import SimulationResult, TierCapacities, run_simulation
from workloads import (
    generate_long_context_rag_workload,
    generate_low_reuse_single_turn_workload,
    generate_multiturn_zipf_workload,
)


def _res_to_dict(res: SimulationResult) -> Dict[str, Any]:
    d = asdict(res)
    d["hbm_hit_rate"] = round(res.hbm_hit_rate, 6)
    d["dram_hit_rate"] = round(res.dram_hit_rate, 6)
    d["nvme_hit_rate"] = round(res.nvme_hit_rate, 6)
    return d


def run_all_benchmarks(save_json: bool = True) -> Dict[str, Any]:
    """Executes all primary benchmarks and 4 adversarial falsification sweeps."""
    zipf_trace = generate_multiturn_zipf_workload(seed=42)
    rag_trace = generate_long_context_rag_workload(seed=101)
    zero_reuse_trace = generate_low_reuse_single_turn_workload(seed=202)

    caps_zipf = TierCapacities(hbm_pages=34, dram_pages=96, nvme_pages=600)
    caps_rag = TierCapacities(hbm_pages=36, dram_pages=100, nvme_pages=600)
    caps_zero = TierCapacities(hbm_pages=24, dram_pages=60, nvme_pages=600)

    core_policies = [
        POLICY_REACTIVE_LRU,
        POLICY_BELADY_ORACLE,
        POLICY_PREFIX_LFU_LRU,
        POLICY_LOOKAHEAD_CN_BELADY,
        POLICY_TIERGATE_KV,
        POLICY_LOOKAHEAD_TIERGATE,
    ]

    # 1. Primary Benchmark: Multi-Turn Zipfian Prefix-Reuse on H100 + CXL 3.0 + RAID-0 NVMe
    zipf_h100_cxl = {
        p.name: _res_to_dict(run_simulation(zipf_trace, H100_CXL3_RAID0, p, caps_zipf))
        for p in core_policies
    }

    # 2. Hardware Sweep: B200 + NVLink-C2C + RAID-0 NVMe on Multi-Turn Zipf
    zipf_b200_c2c = {
        p.name: _res_to_dict(run_simulation(zipf_trace, B200_NVLINK_C2C_RAID0, p, caps_zipf))
        for p in [POLICY_REACTIVE_LRU, POLICY_BELADY_ORACLE, POLICY_LOOKAHEAD_CN_BELADY, POLICY_LOOKAHEAD_TIERGATE]
    }

    # 3. Long-Context (64K-256K) RAG Benchmark on H100 + PCIe5 + Gen5 NVMe
    rag_h100_pcie5 = {
        p.name: _res_to_dict(run_simulation(rag_trace, H100_PCIE5_NVME, p, caps_rag))
        for p in core_policies
    }

    # 4. Adversarial Falsification Sweeps
    # Dead End 1: Synchronous blocking NVMe KV fetch during decode
    adv1_sync_h100 = _res_to_dict(run_simulation(zipf_trace, H100_CXL3_RAID0, POLICY_SYNC_NVME_DECODE, caps_zipf))
    adv1_sync_pcie5 = _res_to_dict(run_simulation(zipf_trace, H100_PCIE5_NVME, POLICY_SYNC_NVME_DECODE, caps_zipf))

    # Dead End 2: Unfiltered write-everything-to-NVMe on low-reuse single-turn traffic
    adv2_unfiltered = _res_to_dict(run_simulation(zero_reuse_trace, H100_PCIE5_NVME, POLICY_REACTIVE_LRU, caps_zero))
    adv2_tiergate = _res_to_dict(run_simulation(zero_reuse_trace, H100_PCIE5_NVME, POLICY_LOOKAHEAD_TIERGATE, caps_zero))

    # Dead End 3: Naive 4KB small-page NVMe reads vs coalesced 256KB-2MB chunks (IOPS wall)
    chunk_sweep_sizes = [4 * 1024, 16 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024, 2 * 1024 * 1024]
    iops_wall_sweep: List[Dict[str, Any]] = []
    for sz in chunk_sweep_sizes:
        bw_cxl = H100_CXL3_RAID0.effective_nvme_read_bw_gbps(sz)
        bw_pcie5 = H100_PCIE5_NVME.effective_nvme_read_bw_gbps(sz)
        t_256k_cxl = H100_CXL3_RAID0.fetch_time_us(2, 256 * 1024, io_chunk_bytes=sz)
        iops_wall_sweep.append(
            {
                "chunk_kb": sz // 1024,
                "raid0_eff_bw_gbps": round(bw_cxl, 4),
                "raid0_collapse_ratio": round(H100_CXL3_RAID0.nvme_read_bw_gbps / max(1e-9, bw_cxl), 4),
                "single_nvme_eff_bw_gbps": round(bw_pcie5, 4),
                "single_nvme_collapse_ratio": round(H100_PCIE5_NVME.nvme_read_bw_gbps / max(1e-9, bw_pcie5), 4),
                "fetch_256kb_us_raid0": round(t_256k_cxl, 3),
            }
        )
    adv3_small_4k_sim = _res_to_dict(run_simulation(rag_trace, H100_PCIE5_NVME, POLICY_SMALL_PAGE_4K, caps_rag))

    # Dead End 4: Over-aggressive prefetching (delta too large / low accuracy -> HBM pollution)
    adv4_over_prefetch = _res_to_dict(
        run_simulation(zipf_trace, H100_CXL3_RAID0, POLICY_OVER_AGGRESSIVE_PREFETCH, caps_zipf)
    )
    prefetch_sweep: List[Dict[str, Any]] = []
    for delta, acc, unbounded in [(1, 0.94, False), (2, 0.94, False), (8, 0.60, True), (18, 0.25, True)]:
        cfg = PolicyConfig(
            name=f"Prefetch-d{delta}-acc{int(acc*100)}",
            eviction_mode="cn_belady" if not unbounded else "lru",
            enable_lookahead_prefetch=True,
            fixed_lookahead_delta=delta,
            prefetch_accuracy=acc,
            pollute_hbm_unbounded=unbounded,
            enable_fetch_vs_recompute=not unbounded,
        )
        r = run_simulation(zipf_trace, H100_CXL3_RAID0, cfg, caps_zipf)
        prefetch_sweep.append(
            {
                "delta": delta,
                "accuracy": acc,
                "unbounded": unbounded,
                "hbm_hit_rate": round(r.hbm_hit_rate, 6),
                "mean_ttft_ms": round(r.mean_ttft_ms, 4),
                "p99_itl_ms": round(r.p99_itl_ms, 4),
                "itl_slo_attainment": round(r.itl_slo_attainment, 6),
            }
        )

    # Analytical Closed-Form Calibration Snapshot
    p_bytes = LLAMA3_70B_FP8.page_bytes_per_layer
    t_layer_h100 = H100_CXL3_RAID0.layer_decode_time_us(LLAMA3_70B_FP8, 16 * p_bytes)
    t_dram_h100 = H100_CXL3_RAID0.fetch_time_us(1, p_bytes)
    t_nvme_h100 = H100_CXL3_RAID0.fetch_time_us(2, p_bytes)
    t_write_h100 = H100_CXL3_RAID0.nvme_write_time_us(p_bytes)
    t_recomp_64k = H100_CXL3_RAID0.page_recompute_time_us(LLAMA3_70B_FP8, 65536)
    t_recomp_128k = H100_CXL3_RAID0.page_recompute_time_us(LLAMA3_70B_FP8, 131072)

    analytical = {
        "page_bytes_per_layer": p_bytes,
        "t_layer_h100_us": round(t_layer_h100, 3),
        "t_dram_h100_us": round(t_dram_h100, 3),
        "t_nvme_h100_us": round(t_nvme_h100, 3),
        "t_write_h100_us": round(t_write_h100, 3),
        "delta_star_dram_h100": exact_lookahead_depth(t_dram_h100, t_layer_h100),
        "delta_star_nvme_h100": exact_lookahead_depth(t_nvme_h100, t_layer_h100),
        "t_recomp_64k_us": round(t_recomp_64k, 3),
        "t_recomp_128k_us": round(t_recomp_128k, 3),
        "p_reuse_star_64k": round(exact_admission_threshold(t_write_h100, t_nvme_h100, t_recomp_64k), 5),
        "p_reuse_tight_64k": round(exact_expected_read_threshold(t_write_h100, t_nvme_h100, t_recomp_64k), 5),
        "p_reuse_star_128k": round(exact_admission_threshold(t_write_h100, t_nvme_h100, t_recomp_128k), 5),
    }

    summary = {
        "analytical": analytical,
        "zipf_h100_cxl": zipf_h100_cxl,
        "zipf_b200_c2c": zipf_b200_c2c,
        "rag_h100_pcie5": rag_h100_pcie5,
        "adversarial": {
            "sync_nvme_decode_h100_cxl": adv1_sync_h100,
            "sync_nvme_decode_h100_pcie5": adv1_sync_pcie5,
            "zero_reuse_unfiltered": adv2_unfiltered,
            "zero_reuse_tiergate": adv2_tiergate,
            "iops_wall_sweep": iops_wall_sweep,
            "small_page_4k_rag_sim": adv3_small_4k_sim,
            "over_aggressive_prefetch": adv4_over_prefetch,
            "prefetch_pollution_sweep": prefetch_sweep,
        },
    }

    if save_json:
        out_dir = LAB_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "benchmark_summary.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    data = run_all_benchmarks(save_json=True)
    print("=== Analytical Calibration (H100 + CXL3 + RAID-0 NVMe, Llama-3-70B-FP8) ===")
    print(json.dumps(data["analytical"], indent=2))
    print("\n=== Primary Zipf Multi-Turn (H100 + CXL3 + RAID-0 NVMe) ===")
    for name, r in data["zipf_h100_cxl"].items():
        print(
            f"{name:34s} | TTFT={r['mean_ttft_ms']:7.2f}ms (p99={r['p99_ttft_ms']:7.2f}) "
            f"| p99_ITL={r['p99_itl_ms']:6.2f}ms | SLO={r['itl_slo_attainment']*100:5.1f}% "
            f"| HBM={r['hbm_hit_rate']*100:4.1f}% | NVMe_W={r['nvme_write_gb']:6.2f}GB"
        )
    print("\n=== Long-Context 64K-256K RAG (H100 + PCIe5 + Gen5 NVMe) ===")
    for name, r in data["rag_h100_pcie5"].items():
        print(
            f"{name:34s} | TTFT={r['mean_ttft_ms']:7.2f}ms (p99={r['p99_ttft_ms']:7.2f}) "
            f"| p99_ITL={r['p99_itl_ms']:6.2f}ms | SLO={r['itl_slo_attainment']*100:5.1f}% "
            f"| NVMe_W={r['nvme_write_gb']:6.2f}GB | SkipRec={r['nvme_skipped_for_recompute']}"
        )
    print("\n=== Adversarial Dead Ends ===")
    adv = data["adversarial"]
    print(
        f"Dead End 1 (Sync NVMe Decode, CXL/RAID0): p99_ITL={adv['sync_nvme_decode_h100_cxl']['p99_itl_ms']:.2f}ms, "
        f"SLO={adv['sync_nvme_decode_h100_cxl']['itl_slo_attainment']*100:.1f}%"
    )
    print(
        f"Dead End 1 (Sync NVMe Decode, PCIe5/1x):  p99_ITL={adv['sync_nvme_decode_h100_pcie5']['p99_itl_ms']:.2f}ms, "
        f"SLO={adv['sync_nvme_decode_h100_pcie5']['itl_slo_attainment']*100:.1f}%"
    )
    print(
        f"Dead End 2 (Zero-Reuse NVMe Write): Unfiltered={adv['zero_reuse_unfiltered']['nvme_write_gb']:.2f}GB "
        f"(hits={adv['zero_reuse_unfiltered']['nvme_hits']}) vs TierGate={adv['zero_reuse_tiergate']['nvme_write_gb']:.2f}GB"
    )
    print(
        f"Dead End 3 (4KB IOPS Wall RAID-0): 4KB BW={adv['iops_wall_sweep'][0]['raid0_eff_bw_gbps']:.2f}GB/s "
        f"({adv['iops_wall_sweep'][0]['raid0_collapse_ratio']:.2f}x collapse vs 56 GB/s); "
        f"4KB RAG TTFT={adv['small_page_4k_rag_sim']['mean_ttft_ms']:.2f}ms"
    )
    print(
        f"Dead End 4 (Over-Aggressive Prefetch): HBM_hit={adv['over_aggressive_prefetch']['hbm_hit_rate']*100:.1f}%, "
        f"mean_TTFT={adv['over_aggressive_prefetch']['mean_ttft_ms']:.2f}ms, "
        f"p99_ITL={adv['over_aggressive_prefetch']['p99_itl_ms']:.2f}ms"
    )
