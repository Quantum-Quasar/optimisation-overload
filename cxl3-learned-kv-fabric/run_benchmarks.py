"""Benchmark & Falsification Suite for `cxl3-learned-kv-fabric/` (Wave 16 Frontier #6).

Runs deterministic multi-node 1M-context agentic and RAG benchmarks across:
  - 64 GB/s CXL 3.1 + 900 GB/s NVLink-C2C + HBM3e + NVMe
  - 128 GB/s CXL 3.1 + 900 GB/s NVLink-C2C + HBM3e + NVMe
  - Transfer granularity sweep (64 B cacheline wall vs 16-64 KB coalesced pages)
  - Multi-node sharer sweep (1 -> 16 nodes for CXL 3.1 BI storm scaling)
  - Adversarial unpredictable random-walk trace (probing `breaks_at`)
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict

from algorithms import PolicyConfig, get_standard_policies
from hardware_fabric import (
    cxl_bi_traffic_bytes,
    make_cxl3_64g_profile,
    make_cxl3_128g_profile,
)
from simulator import run_fabric_simulation
from workloads import (
    generate_adversarial_unpredictable_trace,
    generate_agentic_1m_trace,
    generate_multinode_rag_1m_trace,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _round_metrics(d: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, 4)
        else:
            out[k] = v
    return out


def run_all_benchmarks(save_json: bool = True) -> Dict[str, Any]:
    policies = get_standard_policies()
    fabric_64 = make_cxl3_64g_profile(num_nodes=8)
    fabric_128 = make_cxl3_128g_profile(num_nodes=8)

    agentic_trace = generate_agentic_1m_trace(num_turns=160, num_nodes=8, seed=42)
    rag_trace = generate_multinode_rag_1m_trace(num_turns=160, num_nodes=8, seed=101)
    adv_trace = generate_adversarial_unpredictable_trace(num_turns=100, num_nodes=8, seed=202)

    agentic_64: Dict[str, Any] = {}
    rag_64: Dict[str, Any] = {}
    agentic_128: Dict[str, Any] = {}

    for name, cfg in policies.items():
        agentic_64[name] = _round_metrics(
            asdict(run_fabric_simulation(agentic_trace, fabric_64, cfg, "agentic_1m"))
        )
        rag_64[name] = _round_metrics(
            asdict(run_fabric_simulation(rag_trace, fabric_64, cfg, "rag_1m"))
        )

    for name in ("LRU", "Lookahead-CN-Belady", "HazardPrefetch-CXL+CoherentPool-KV", "DeadEnd-Unbudgeted-Prefetch"):
        agentic_128[name] = _round_metrics(
            asdict(run_fabric_simulation(agentic_trace, fabric_128, policies[name], "agentic_1m"))
        )

    # Adversarial unpredictable trace: compare HazardPrefetch-CXL+CoherentPool-KV vs Unbudgeted vs LRU
    adversarial_stress: Dict[str, Any] = {}
    for name in ("LRU", "HazardPrefetch-CXL+CoherentPool-KV", "DeadEnd-Unbudgeted-Prefetch"):
        adversarial_stress[name] = _round_metrics(
            asdict(run_fabric_simulation(adv_trace, fabric_64, policies[name], "adversarial_unpredictable"))
        )

    # Granularity sweep: 64 B -> 64 KB on 64 GB/s and 128 GB/s CXL 3.1
    granularity_sweep = []
    for sz in (64, 256, 1_024, 4_096, 16_384, 32_768, 65_536):
        bw64 = fabric_64.effective_cxl_bw_gbps(sz)
        bw128 = fabric_128.effective_cxl_bw_gbps(sz)
        granularity_sweep.append(
            {
                "xfer_bytes": sz,
                "eff_bw_64g_gbps": round(bw64, 3),
                "collapse_ratio_64g": round(fabric_64.cxl_bw_gbps / bw64, 3),
                "eff_bw_128g_gbps": round(bw128, 3),
                "collapse_ratio_128g": round(fabric_128.cxl_bw_gbps / bw128, 3),
            }
        )

    # Sharer scaling sweep: BI storm traffic for 1, 2, 4, 8, 16 nodes
    sharer_sweep = []
    writes_sample = 50_000
    for n in (1, 2, 4, 8, 16):
        bi_mutable_mb = cxl_bi_traffic_bytes(writes_sample, n, fabric_64.cxl_bi_msg_bytes) / 1e6
        bi_ro_mb = cxl_bi_traffic_bytes(0, n, fabric_64.cxl_bi_msg_bytes) / 1e6
        sharer_sweep.append(
            {
                "num_sharers": n,
                "mutable_bi_mb": round(bi_mutable_mb, 3),
                "coherent_pool_ro_bi_mb": round(bi_ro_mb, 3),
            }
        )

    summary = {
        "agentic_1m_cxl64": agentic_64,
        "rag_1m_cxl64": rag_64,
        "agentic_1m_cxl128": agentic_128,
        "adversarial_unpredictable": adversarial_stress,
        "granularity_sweep": granularity_sweep,
        "sharer_bi_sweep": sharer_sweep,
    }

    if save_json:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_DIR / "benchmark_summary.json"
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


if __name__ == "__main__":
    data = run_all_benchmarks(save_json=True)
    for group_name in ("agentic_1m_cxl64", "rag_1m_cxl64", "agentic_1m_cxl128", "adversarial_unpredictable"):
        print(f"\n=== {group_name} ===")
        for pname, m in data[group_name].items():
            print(
                f"  {pname:36s} | TTFT={m['mean_ttft_ms']:7.1f}ms | "
                f"p99_stall={m['p99_fabric_stall_ms']:6.3f}ms | p99_ITL={m['p99_itl_ms']:6.2f}ms | "
                f"sub_ms={m['sub_ms_fabric_stall_attainment']*100:5.1f}% | "
                f"HBM={m['hbm_hit_rate']*100:4.1f}% C2C={m['c2c_hit_rate']*100:4.1f}% CXL={m['cxl_hit_rate']*100:4.1f}% | "
                f"rho_p99={m['p99_cxl_rho']:.3f} | BI={m['cxl_bi_traffic_gb']:5.2f}GB | "
                f"ZC_save={m['cxl_zero_copy_savings_gb']:6.1f}GB"
            )
    print("\n=== granularity_sweep ===")
    for row in data["granularity_sweep"]:
        print(" ", row)
