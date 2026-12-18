"""Deterministic benchmark runner for quantized-comm-collectives."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from collectives import (
    bf16_ring_allreduce_mean,
    exact_allreduce_mean,
    hier_direct_quant_allreduce_mean,
    hop_requant_ring_allreduce_mean,
    run_ef_convergence_experiment,
    simulate_moe_all_to_all,
)
from quantizers import compute_metrics, generate_distribution
from topology import (
    DEFAULT_CLUSTER,
    all_to_all_time_us,
    hierarchical_2d_allreduce_time_us,
    rhd_allreduce_time_us,
    ring_allreduce_time_us,
    theoretical_crossover_bytes,
)

RANKS_GRID = [8, 32, 64, 256]
MSG_SIZES_BYTES = {
    "64KB": 64 * 1024,
    "1MB": 1024 * 1024,
    "32MB": 32 * 1024 * 1024,
    "256MB": 256 * 1024 * 1024,
}
DISTRIBUTIONS = ["gaussian", "heavy_tailed_12sigma", "sparse_moe"]


def run_all_benchmarks() -> dict:
    t0 = time.perf_counter()
    results: dict = {
        "cluster_config": {
            "gpus_per_node": DEFAULT_CLUSTER.gpus_per_node,
            "bw_nvlink_gbps": DEFAULT_CLUSTER.bw_nvlink_gbps,
            "bw_ib_gbps": DEFAULT_CLUSTER.bw_ib_gbps,
            "bw_sharp_gbps": DEFAULT_CLUSTER.bw_sharp_gbps,
            "alpha_nvlink_us": DEFAULT_CLUSTER.alpha_nvlink_us,
            "alpha_ib_us": DEFAULT_CLUSTER.alpha_ib_us,
            "alpha_sharp_us": DEFAULT_CLUSTER.alpha_sharp_us,
            "quant_fixed_us": DEFAULT_CLUSTER.quant_fixed_us,
        },
        "topology_sweep": {},
        "crossover_m_star_kb": {},
        "numerical_allreduce": {},
        "ef_convergence": {},
        "moe_all_to_all": {},
    }

    # 1. Topology & Latency/Bandwidth Sweep across P x M
    for p in RANKS_GRID:
        p_key = f"P={p}"
        results["topology_sweep"][p_key] = {}
        m_star = theoretical_crossover_bytes(p, inter_bits=4.25, use_hadamard=True)
        results["crossover_m_star_kb"][p_key] = None if np.isinf(m_star) else round(m_star / 1024.0, 2)

        for m_label, m_bytes in MSG_SIZES_BYTES.items():
            ring_bf16 = ring_allreduce_time_us(p, m_bytes, bits_per_elem=16.0)
            rhd_bf16 = rhd_allreduce_time_us(p, m_bytes, bits_per_elem=16.0)
            hier_bf16 = hierarchical_2d_allreduce_time_us(p, m_bytes, inter_bits=16.0)
            ring_hop_int4 = ring_allreduce_time_us(p, m_bytes, bits_per_elem=4.25, hop_requant=True)
            href_int4 = hierarchical_2d_allreduce_time_us(
                p, m_bytes, inter_bits=4.25, use_hadamard=True, use_sharp=False, use_nvshmem=True
            )
            sharp_bf16 = hierarchical_2d_allreduce_time_us(
                p, m_bytes, inter_bits=16.0, use_hadamard=False, use_sharp=True, use_nvshmem=True
            )
            sharp_fp8 = hierarchical_2d_allreduce_time_us(
                p, m_bytes, inter_bits=8.25, use_hadamard=True, use_sharp=True, use_nvshmem=True
            )

            ib_ratio_href = (
                hier_bf16["ib_bytes_per_rank"] / href_int4["ib_bytes_per_rank"]
                if href_int4["ib_bytes_per_rank"] > 0
                else 1.0
            )
            speedup_href_vs_hier_bf16 = hier_bf16["total_us"] / href_int4["total_us"]
            speedup_href_vs_ring_bf16 = ring_bf16["total_us"] / href_int4["total_us"]

            results["topology_sweep"][p_key][m_label] = {
                "ring_bf16_us": round(ring_bf16["total_us"], 3),
                "rhd_bf16_us": round(rhd_bf16["total_us"], 3),
                "hier_2d_bf16_us": round(hier_bf16["total_us"], 3),
                "ring_hop_int4_us": round(ring_hop_int4["total_us"], 3),
                "hr_ef_int4_us": round(href_int4["total_us"], 3),
                "sharp_nvshmem_bf16_us": round(sharp_bf16["total_us"], 3),
                "sharp_nvshmem_fp8_us": round(sharp_fp8["total_us"], 3),
                "ib_reduction_hr_ef": round(ib_ratio_href, 3),
                "speedup_hr_ef_vs_hier_bf16": round(speedup_href_vs_hier_bf16, 3),
                "speedup_hr_ef_vs_ring_bf16": round(speedup_href_vs_ring_bf16, 3),
                "ring_vs_sharp_vol_ratio": round(
                    (2.0 * (p // 8 - 1) / (p // 8)) if p > 8 else 1.0, 4
                ),
            }

    # 2. Numerical AllReduce Accuracy Sweep across P x Distributions
    dim = 2048
    for dist in DISTRIBUTIONS:
        results["numerical_allreduce"][dist] = {}
        for p in RANKS_GRID:
            tensors = generate_distribution(dist, (p, dim), seed=100 + p)
            ref = exact_allreduce_mean(tensors)

            bf16_est = bf16_ring_allreduce_mean(tensors)
            hop_int4_est, hop_rounds = hop_requant_ring_allreduce_mean(tensors, fmt="int4", group_size=64)
            direct_int4_est, direct_rounds, _ = hier_direct_quant_allreduce_mean(
                tensors, fmt="int4", group_size=64, gpus_per_node=8, hadamard=False, seed=42
            )
            href_int4_est, href_rounds, href_bits = hier_direct_quant_allreduce_mean(
                tensors, fmt="int4", group_size=64, gpus_per_node=8, hadamard=True, seed=42
            )
            href_fp8_est, _, _ = hier_direct_quant_allreduce_mean(
                tensors, fmt="fp8_e4m3", group_size=64, gpus_per_node=8, hadamard=True, seed=42
            )

            m_bf16 = compute_metrics(ref, bf16_est)
            m_hop = compute_metrics(ref, hop_int4_est)
            m_direct = compute_metrics(ref, direct_int4_est)
            m_href_int4 = compute_metrics(ref, href_int4_est)
            m_href_fp8 = compute_metrics(ref, href_fp8_est)

            mse_gain_vs_direct = (
                m_direct["mse"] / max(m_href_int4["mse"], 1e-30) if p > 8 else 1.0
            )
            mse_gain_vs_hop = m_hop["mse"] / max(m_href_int4["mse"], 1e-30) if p > 8 else float("inf")

            results["numerical_allreduce"][dist][f"P={p}"] = {
                "bf16_ring_snr_db": round(m_bf16["snr_db"], 2),
                "hop_ring_int4_snr_db": round(m_hop["snr_db"], 2),
                "hop_ring_int4_mse": m_hop["mse"],
                "hop_ring_quant_rounds": hop_rounds,
                "hier_direct_int4_snr_db": round(m_direct["snr_db"], 2),
                "hier_direct_int4_mse": m_direct["mse"],
                "hr_ef_int4_snr_db": round(m_href_int4["snr_db"], 2),
                "hr_ef_int4_mse": m_href_int4["mse"],
                "hr_ef_quant_rounds": href_rounds,
                "hr_ef_fp8_snr_db": round(m_href_fp8["snr_db"], 2),
                "mse_improvement_hadamard_vs_direct": round(mse_gain_vs_direct, 2),
                "mse_improvement_hr_ef_vs_hop_ring": round(mse_gain_vs_hop, 2) if np.isfinite(mse_gain_vs_hop) else "INF",
            }

    # 3. Multi-Step Error-Feedback Convergence Experiment
    results["ef_convergence"] = run_ef_convergence_experiment(
        p=32, dim=1024, steps=40, lr=0.05, fmt="int4", block_size=64, seed=123
    )

    # 4. MoE All-to-All (Asym-Q-A2A) Numerical + Topology Experiment
    moe_num = simulate_moe_all_to_all(
        n_tokens=512, d_model=512, n_experts=8, top_k=2, block_size=64, seed=77
    )
    # Pair with P=64, M=32MB A2A topology timings
    a2a_topo = {}
    for name, stats in moe_num.items():
        t_stats = all_to_all_time_us(
            p=64,
            msg_bytes_bf16=32 * 1024 * 1024,
            dispatch_bits=stats["dispatch_bits"],
            combine_bits=stats["combine_bits"],
            use_hadamard_dispatch=("Had" in name),
        )
        a2a_topo[name] = {
            **{k: round(v, 4) for k, v in stats.items()},
            "time_us_P64_32MB": round(t_stats["total_us"], 2),
            "ib_mb_per_rank_P64_32MB": round(t_stats["ib_bytes_per_rank"] / (1024.0 * 1024.0), 2),
        }
    results["moe_all_to_all"] = a2a_topo
    results["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return results


def main() -> None:
    res = run_all_benchmarks()
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Benchmarks completed in {res['elapsed_sec']}s -> {out_path}")
    print("\n--- Crossover M* (KB) for HR-EF-AllReduce vs Hier-2D-BF16 ---")
    for k, v in res["crossover_m_star_kb"].items():
        print(f"  {k}: {v} KB")
    print("\n--- Heavy-Tailed (+/-12 sigma) AllReduce SNR (dB) & MSE Gain ---")
    for pk, d in res["numerical_allreduce"]["heavy_tailed_12sigma"].items():
        print(
            f"  {pk}: Hop-Ring-INT4={d['hop_ring_int4_snr_db']} dB (rounds={d['hop_ring_quant_rounds']}), "
            f"Direct-INT4={d['hier_direct_int4_snr_db']} dB, "
            f"HR-EF-INT4={d['hr_ef_int4_snr_db']} dB (rounds={d['hr_ef_quant_rounds']}, "
            f"{d['mse_improvement_hadamard_vs_direct']}x lower MSE vs Direct, "
            f"{d['mse_improvement_hr_ef_vs_hop_ring']}x vs Hop-Ring)"
        )
    print("\n--- Multi-Step EF Convergence (P=32, 40 steps, heavy-tailed noise) ---")
    for k, v in res["ef_convergence"].items():
        print(f"  {k}: {v}")
    print("\n--- MoE All-to-All (Asym-Q-A2A) ---")
    for name, v in res["moe_all_to_all"].items():
        print(
            f"  {name}: SNR={v['snr_db']} dB, BulkSNR={v['bulk_snr_db']} dB, "
            f"CommRed={v['comm_reduction_vs_bf16']}x, T(P=64,32MB)={v['time_us_P64_32MB']} us"
        )


if __name__ == "__main__":
    main()
