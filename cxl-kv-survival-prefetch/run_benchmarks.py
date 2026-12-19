"""Benchmark runner for `cxl-kv-survival-prefetch` across 128K..1M contexts and 4 workloads.

Runs deterministic sweeps and saves JSON summary to `results/benchmark_summary.json`.
"""

from dataclasses import asdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hardware_fabric import default_cxl31_c2c_profile
from policies import (
    LFUPolicy,
    LRUPolicy,
    LookaheadCNBeladyPolicy,
    OracleBeladyOPTPolicy,
    StaticDepthPrefetchPolicy,
    SurvPrefetchCXLPolicy,
)
from simulator import SimResult, simulate_trace
from workloads import WorkloadConfig, generate_trace, standard_context_ladder


def build_core_policies(adversarial_noise: float = 0.0):
    return [
        LRUPolicy(),
        LFUPolicy(),
        LookaheadCNBeladyPolicy(lookahead_depth=2, enable_tiergate=True),
        OracleBeladyOPTPolicy(),
        SurvPrefetchCXLPolicy(
            name="SurvPrefetch-CXL",
            survival_mode="weibull",
            enable_gating=True,
            enable_tiergate=True,
            adversarial_noise=adversarial_noise,
        ),
    ]


def run_all_benchmarks(num_events: int = 1600, save_json: bool = True) -> dict:
    fabric = default_cxl31_c2c_profile(c2c_cap=32, cxl_cap=128, nvme_cap=4096, block_size_mb=2.0, tail_slo_us=120.0)
    summary: dict = {
        "fabric": {
            "c2c_gbps": fabric.c2c.read_bw_gbps,
            "cxl_gbps": fabric.cxl.read_bw_gbps,
            "nvme_read_gbps": fabric.nvme.read_bw_gbps,
            "nvme_write_gbps": fabric.nvme.write_bw_gbps,
            "tail_slo_us": fabric.tail_slo_us,
            "p_star_prefetch_cxl_to_c2c": round(fabric.prefetch_break_even_prob("cxl", "c2c"), 4),
            "p_star_nvme_admission": round(fabric.nvme_admission_threshold(), 4),
            "optimal_lookahead_cxl": fabric.optimal_lookahead_depth("cxl"),
        },
        "context_sweep_zipf": {},
        "workloads_1m": {},
        "graveyard_probes": {},
    }

    # 1. Context ladder 128K..1M on Zipfian skew
    for ctx in standard_context_ladder():
        cfg = WorkloadConfig(name="zipf", context_tokens=ctx, num_events=num_events, seed=42)
        trace = generate_trace(cfg)
        rows = []
        for pol in build_core_policies():
            res = simulate_trace(trace, fabric, pol, workload_name="zipf", context_tokens=ctx)
            rows.append(asdict(res))
        summary["context_sweep_zipf"][f"{ctx // 1024}K"] = rows

    # 2. All 4 workloads at 1M context (1,048,576 tokens)
    ctx_1m = 1048576
    for wl, noise in [("zipf", 0.0), ("rag_burst", 0.0), ("zero_reuse", 0.0), ("adversarial", 0.80)]:
        cfg = WorkloadConfig(
            name=wl,
            context_tokens=ctx_1m,
            num_events=num_events,
            seed=42 if wl != "rag_burst" else 101,
            adversarial_noise=noise,
        )
        trace = generate_trace(cfg)
        rows = []
        for pol in build_core_policies(adversarial_noise=noise):
            res = simulate_trace(trace, fabric, pol, workload_name=wl, context_tokens=ctx_1m)
            rows.append(asdict(res))
        summary["workloads_1m"][wl] = rows

    # 3. Graveyard probes (exact falsification numbers)
    # G1: Ungated SurvPrefetch under adversarial noisy predictor (noise=0.80) at 1M
    adv_trace = generate_trace(WorkloadConfig(name="adversarial", context_tokens=ctx_1m, num_events=num_events, seed=42, adversarial_noise=0.80))
    g1_ungated = simulate_trace(
        adv_trace, fabric,
        SurvPrefetchCXLPolicy(name="SurvPrefetch-Ungated", survival_mode="weibull", enable_gating=False, adversarial_noise=0.80, max_queue_depth=4),
        workload_name="adversarial", context_tokens=ctx_1m,
    )
    g1_gated = simulate_trace(
        adv_trace, fabric,
        SurvPrefetchCXLPolicy(name="SurvPrefetch-CXL", survival_mode="weibull", enable_gating=True, adversarial_noise=0.80),
        workload_name="adversarial", context_tokens=ctx_1m,
    )
    summary["graveyard_probes"]["G1_adversarial_ungated"] = {
        "ungated": asdict(g1_ungated),
        "gated": asdict(g1_gated),
    }

    # G2: Unfiltered NVMe write-back on zero-reuse 1M streaming
    zr_trace = generate_trace(WorkloadConfig(name="zero_reuse", context_tokens=ctx_1m, num_events=num_events, seed=42))
    g2_lru = simulate_trace(zr_trace, fabric, LRUPolicy(), workload_name="zero_reuse", context_tokens=ctx_1m)
    g2_surv = simulate_trace(zr_trace, fabric, SurvPrefetchCXLPolicy(name="SurvPrefetch-CXL"), workload_name="zero_reuse", context_tokens=ctx_1m)
    summary["graveyard_probes"]["G2_zero_reuse_unfiltered_nvme"] = {
        "lru_unfiltered": asdict(g2_lru),
        "survprefetch_gated": asdict(g2_surv),
    }

    # G3: Static fixed-depth prefetching (d=8) on 1M RAG burst over CXL 3.1 (128 GB/s)
    rag_trace = generate_trace(WorkloadConfig(name="rag_burst", context_tokens=ctx_1m, num_events=num_events, seed=101))
    g3_static = simulate_trace(rag_trace, fabric, StaticDepthPrefetchPolicy(depth=8), workload_name="rag_burst", context_tokens=ctx_1m)
    g3_surv = simulate_trace(rag_trace, fabric, SurvPrefetchCXLPolicy(name="SurvPrefetch-CXL"), workload_name="rag_burst", context_tokens=ctx_1m)
    summary["graveyard_probes"]["G3_static_depth_cxl_saturation"] = {
        "static_d8": asdict(g3_static),
        "survprefetch_gated": asdict(g3_surv),
    }

    # G4: Memoryless Exponential hazard vs Weibull hazard on heavy-tailed RAG burst (1M)
    g4_exp = simulate_trace(
        rag_trace, fabric,
        SurvPrefetchCXLPolicy(name="SurvPrefetch-Exp", survival_mode="exponential"),
        workload_name="rag_burst", context_tokens=ctx_1m,
    )
    summary["graveyard_probes"]["G4_exponential_vs_weibull"] = {
        "exponential": asdict(g4_exp),
        "weibull": asdict(g3_surv),
    }

    if save_json:
        out_path = HERE / "results" / "benchmark_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2))

    return summary


def _print_table(title: str, rows: list[dict]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Policy':<24} {'C2C%':>6} {'CXL%':>6} {'Mean(us)':>9} {'p99(us)':>9} {'SLO%':>6} {'NVMe(GB)':>9} {'PfPrec%':>8} {'Throttle':>8}")
    for r in rows:
        print(
            f"{r['policy_name']:<24} "
            f"{r['c2c_hit_rate']*100:6.1f} "
            f"{r['cxl_hit_rate']*100:6.1f} "
            f"{r['mean_latency_us']:9.2f} "
            f"{r['p99_latency_us']:9.2f} "
            f"{r['slo_attainment']*100:6.1f} "
            f"{r['nvme_written_gb']:9.3f} "
            f"{r['prefetch_precision']*100:8.1f} "
            f"{r['gate_throttled_steps']:8d}"
        )


if __name__ == "__main__":
    s = run_all_benchmarks()
    print("Fabric thresholds:", s["fabric"])
    for k, rows in s["workloads_1m"].items():
        _print_table(f"1M Context — {k}", rows)
    for k, rows in s["context_sweep_zipf"].items():
        _print_table(f"Zipf Context Sweep — {k}", rows)
    print("\n=== Graveyard Probes ===")
    print("G1 ungated vs gated (adversarial p99 us):",
          f"{s['graveyard_probes']['G1_adversarial_ungated']['ungated']['p99_latency_us']:.2f}",
          "vs",
          f"{s['graveyard_probes']['G1_adversarial_ungated']['gated']['p99_latency_us']:.2f}")
    print("G2 zero-reuse NVMe written GB (LRU vs SurvPrefetch):",
          f"{s['graveyard_probes']['G2_zero_reuse_unfiltered_nvme']['lru_unfiltered']['nvme_written_gb']:.3f}",
          "vs",
          f"{s['graveyard_probes']['G2_zero_reuse_unfiltered_nvme']['survprefetch_gated']['nvme_written_gb']:.3f}")
    print("G3 static d=8 vs SurvPrefetch (RAG 1M p99 us / SLO%):",
          f"{s['graveyard_probes']['G3_static_depth_cxl_saturation']['static_d8']['p99_latency_us']:.2f}",
          f"({s['graveyard_probes']['G3_static_depth_cxl_saturation']['static_d8']['slo_attainment']*100:.1f}%)",
          "vs",
          f"{s['graveyard_probes']['G3_static_depth_cxl_saturation']['survprefetch_gated']['p99_latency_us']:.2f}",
          f"({s['graveyard_probes']['G3_static_depth_cxl_saturation']['survprefetch_gated']['slo_attainment']*100:.1f}%)")
    print("G4 exponential vs Weibull (RAG 1M C2C% / mean us / p99 us):",
          f"{s['graveyard_probes']['G4_exponential_vs_weibull']['exponential']['c2c_hit_rate']*100:.1f}% / {s['graveyard_probes']['G4_exponential_vs_weibull']['exponential']['mean_latency_us']:.2f} / {s['graveyard_probes']['G4_exponential_vs_weibull']['exponential']['p99_latency_us']:.2f}",
          "vs",
          f"{s['graveyard_probes']['G4_exponential_vs_weibull']['weibull']['c2c_hit_rate']*100:.1f}% / {s['graveyard_probes']['G4_exponential_vs_weibull']['weibull']['mean_latency_us']:.2f} / {s['graveyard_probes']['G4_exponential_vs_weibull']['weibull']['p99_latency_us']:.2f}")
