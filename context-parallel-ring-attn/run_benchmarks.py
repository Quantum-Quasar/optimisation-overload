"""Benchmark & Roofline Sweep for Context Parallelism (Ring vs. Striped/Zig-Zag vs. Ulysses vs. USP).

Runs deterministic experiments covering:
  1. Exact numerical parity (float64 & float32) for all distributed attention schemes.
  2. Exact causal load-imbalance & sync-bubble scaling for CP in {4, 8, 16, 32, 64}.
  3. Varlen packed-document load balance: Naive Global Zig-Zag failure vs. Per-Doc Zig-Zag.
  4. Analytical overlap thresholds (L/CP)* on 900 GB/s NVLink vs. 400 Gbps IB/RoCE
     across MHA-64, GQA-8, and MLA (DeepSeek-V3).
  5. End-to-end latency & MFU sweep for L in {32K, 128K, 512K, 1M}, CP in {4, 8, 16, 32, 64}.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from typing import Any, Dict, List
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exact_distributed_attn import (
    make_naive_contiguous_indices,
    make_striped_indices,
    make_varlen_per_doc_zigzag_indices,
    make_zigzag_indices,
    reference_causal_attention,
    ring_attention_naive,
    ring_attention_striped,
    ring_attention_varlen_zigzag,
    ring_attention_zigzag,
    ulysses_attention,
    usp_2d_attention,
    build_doc_ids,
)
from roofline_sim import (
    ARCH_GQA8,
    ARCH_MHA,
    ARCH_MLA,
    H100_ANALYTICAL,
    exact_ring_overlap_threshold,
    simulate_ring_roofline,
    simulate_ulysses_roofline,
    simulate_usp_2d_roofline,
)


def _fast_load_balance_metrics(
    rank_indices: List[np.ndarray],
    cu_seqlens: List[int] | None = None,
) -> Dict[str, float]:
    """Compute exact per-rank valid causal pairs & step-sync bubble without O(L^2) matmul."""
    cp = len(rank_indices)
    doc_ids = build_doc_ids(cu_seqlens) if cu_seqlens is not None else None
    per_rank_pairs = [0] * cp
    per_step_max = []

    for step in range(cp):
        step_pairs = []
        for r in range(cp):
            src = (r - step) % cp
            q_pos = rank_indices[r]
            k_pos = rank_indices[src]
            if doc_ids is None:
                # Exact count of k_pos <= q_pos via binary search on sorted arrays
                k_sorted = np.sort(k_pos)
                cnt = int(np.searchsorted(k_sorted, q_pos, side="right").sum())
            else:
                q_doc = doc_ids[q_pos]
                k_doc = doc_ids[k_pos]
                # Count pairs with same doc and k_pos <= q_pos per unique doc
                cnt = 0
                common_docs = np.intersect1d(np.unique(q_doc), np.unique(k_doc))
                for d in common_docs:
                    qp = q_pos[q_doc == d]
                    kp = np.sort(k_pos[k_doc == d])
                    cnt += int(np.searchsorted(kp, qp, side="right").sum())
            per_rank_pairs[r] += cnt
            step_pairs.append(cnt)
        per_step_max.append(max(step_pairs))

    mean_p = sum(per_rank_pairs) / cp
    max_p = max(per_rank_pairs)
    min_p = min(per_rank_pairs)
    total_useful = sum(per_rank_pairs)
    total_barrier = cp * sum(per_step_max)
    return {
        "max_over_mean": max_p / mean_p,
        "max_over_min": max_p / min_p if min_p > 0 else float("inf"),
        "step_sync_bubble_pct": 100.0 * (1.0 - total_useful / total_barrier),
        "min_pairs": min_p,
        "max_pairs": max_p,
        "mean_pairs": mean_p,
    }


def run_parity_benchmarks() -> Dict[str, Any]:
    """Verify exact numerical parity (< 1e-6 fp32, < 1e-12 fp64) across all schemes."""
    rng = np.random.default_rng(42)
    B, H_q, H_kv, L, D = 1, 8, 2, 128, 16

    results: Dict[str, Any] = {}
    for dtype_name, dtype in [("float64", np.float64), ("float32", np.float32)]:
        q = rng.standard_normal((B, H_q, L, D)).astype(dtype)
        k = rng.standard_normal((B, H_kv, L, D)).astype(dtype)
        v = rng.standard_normal((B, H_kv, L, D)).astype(dtype)
        ref = reference_causal_attention(q, k, v)

        # 1. Naive Ring (CP=4)
        o_naive, st_naive = ring_attention_naive(q, k, v, cp_size=4)
        # 2. Zig-Zag Ring (CP=4)
        o_zz, st_zz = ring_attention_zigzag(q, k, v, cp_size=4)
        # 3. Striped Ring (CP=4)
        o_str, st_str = ring_attention_striped(q, k, v, cp_size=4)
        # 4a. Ulysses within GQA ceiling (CP=2 <= H_kv=2)
        o_uly2, st_uly2 = ulysses_attention(q, k, v, cp_size=2)
        # 4b. Ulysses exceeding GQA ceiling (CP=4 > H_kv=2 -> kv_rep=2)
        o_uly4, st_uly4 = ulysses_attention(q, k, v, cp_size=4)
        # 5. USP 2D Hybrid (U=2 intra-node x R=4 inter-node -> CP=8)
        o_usp, st_usp = usp_2d_attention(q, k, v, ulysses_degree=2, ring_degree=4)

        # 6. Varlen packed documents (skewed: 64, 32, 16, 16; CP=4)
        cu_seqlens = [0, 64, 96, 112, 128]
        ref_varlen = reference_causal_attention(q, k, v, cu_seqlens=cu_seqlens)
        o_varlen_global, st_varlen_global = ring_attention_zigzag(
            q, k, v, cp_size=4, cu_seqlens=cu_seqlens
        )
        o_varlen_perdoc, st_varlen_perdoc = ring_attention_varlen_zigzag(
            q, k, v, cp_size=4, cu_seqlens=cu_seqlens
        )
        o_usp_varlen, st_usp_varlen = usp_2d_attention(
            q, k, v, ulysses_degree=2, ring_degree=4, cu_seqlens=cu_seqlens
        )

        results[dtype_name] = {
            "naive_ring_cp4_max_err": float(np.max(np.abs(o_naive - ref))),
            "zigzag_ring_cp4_max_err": float(np.max(np.abs(o_zz - ref))),
            "striped_ring_cp4_max_err": float(np.max(np.abs(o_str - ref))),
            "ulysses_cp2_max_err": float(np.max(np.abs(o_uly2 - ref))),
            "ulysses_cp4_rep2_max_err": float(np.max(np.abs(o_uly4 - ref))),
            "usp_u2_r4_cp8_max_err": float(np.max(np.abs(o_usp - ref))),
            "varlen_global_zz_cp4_max_err": float(np.max(np.abs(o_varlen_global - ref_varlen))),
            "varlen_perdoc_zz_cp4_max_err": float(np.max(np.abs(o_varlen_perdoc - ref_varlen))),
            "usp_varlen_u2_r4_max_err": float(np.max(np.abs(o_usp_varlen - ref_varlen))),
            "ulysses_cp4_kv_rep": st_uly4.kv_replication_factor,
            "naive_ring_cp4_imbalance": st_naive.max_over_mean_imbalance,
            "zigzag_ring_cp4_imbalance": st_zz.max_over_mean_imbalance,
            "varlen_global_zz_imbalance": st_varlen_global.max_over_mean_imbalance,
            "varlen_perdoc_zz_imbalance": st_varlen_perdoc.max_over_mean_imbalance,
        }
    return results


def run_load_balance_scaling() -> Dict[str, Any]:
    """Exact causal load-imbalance sweep across CP in {4, 8, 16, 32, 64} at L=4096."""
    L = 4096
    cp_list = [4, 8, 16, 32, 64]
    single_doc_rows = []
    for cp in cp_list:
        naive = _fast_load_balance_metrics(make_naive_contiguous_indices(L, cp))
        zz = _fast_load_balance_metrics(make_zigzag_indices(L, cp))
        striped = _fast_load_balance_metrics(make_striped_indices(L, cp))
        single_doc_rows.append(
            {
                "cp": cp,
                "naive_max_over_mean": round(naive["max_over_mean"], 6),
                "naive_theoretical": round(2.0 - 1.0 / cp, 6),
                "naive_max_over_min": round(naive["max_over_min"], 4),
                "naive_sync_bubble_pct": round(naive["step_sync_bubble_pct"], 3),
                "zigzag_max_over_mean": round(zz["max_over_mean"], 6),
                "zigzag_sync_bubble_pct": round(zz["step_sync_bubble_pct"], 4),
                "striped_max_over_mean": round(striped["max_over_mean"], 6),
                "striped_sync_bubble_pct": round(striped["step_sync_bubble_pct"], 4),
            }
        )

    # Varlen packed-document stress tests at L=16384, CP in {8, 16, 32}
    # Scenario 1 (Front-Loaded Half): 1 long doc (8192) + 32 short docs (256 each)
    # Scenario 2 (Dominant Quarter):  1 long doc (4096) at front + 48 short docs (256 each)
    # Scenario 3 (Skewed Multi-Doc):  docs [4096, 2048, 1024, 512, 512, ... (256s)]
    L_var = 16384
    scenarios = {
        "front_half_8k_plus_256s": [8192] + [256] * 32,
        "front_quarter_4k_plus_256s": [4096] + [256] * 48,
        "power_law_packed": [6144, 3072, 2048, 1024, 1024, 512, 512, 512, 512] + [256] * 4,
    }
    varlen_rows = []
    for name, lengths in scenarios.items():
        assert sum(lengths) == L_var
        cu = [0]
        for ln in lengths:
            cu.append(cu[-1] + ln)
        for cp in [8, 16, 32]:
            # Global Zig-Zag on packed sequence
            g_zz = _fast_load_balance_metrics(make_zigzag_indices(L_var, cp), cu_seqlens=cu)
            # Per-Doc Zig-Zag on packed sequence
            p_zz = _fast_load_balance_metrics(
                make_varlen_per_doc_zigzag_indices(cu, cp), cu_seqlens=cu
            )
            varlen_rows.append(
                {
                    "scenario": name,
                    "cp": cp,
                    "global_zz_max_over_mean": round(g_zz["max_over_mean"], 4),
                    "global_zz_sync_bubble_pct": round(g_zz["step_sync_bubble_pct"], 2),
                    "per_doc_zz_max_over_mean": round(p_zz["max_over_mean"], 6),
                    "per_doc_zz_sync_bubble_pct": round(p_zz["step_sync_bubble_pct"], 4),
                }
            )

    return {"single_doc": single_doc_rows, "varlen_packed": varlen_rows}


def run_roofline_benchmarks() -> Dict[str, Any]:
    """Compute exact (L/CP)* overlap thresholds and full (L, CP, arch) roofline sweep."""
    archs = [ARCH_MHA, ARCH_GQA8, ARCH_MLA]
    thresholds = []
    for arch in archs:
        for link in ["nvlink", "rdma"]:
            for mode in ["fwd", "bwd"]:
                s_ring = exact_ring_overlap_threshold(arch, H100_ANALYTICAL, link=link, mode=mode, ulysses_degree=1)
                s_usp8 = exact_ring_overlap_threshold(arch, H100_ANALYTICAL, link=link, mode=mode, ulysses_degree=8)
                thresholds.append(
                    {
                        "arch": arch.name,
                        "link": link,
                        "mode": mode,
                        "ring_s_star": round(s_ring, 2),
                        "usp_u8_s_star": round(s_usp8, 2),
                    }
                )

    seq_lens = [32768, 131072, 524288, 1048576]
    cp_sizes = [4, 8, 16, 32, 64]
    sweep = []
    for arch in archs:
        for L in seq_lens:
            for cp in cp_sizes:
                r_naive = simulate_ring_roofline(L, cp, arch, H100_ANALYTICAL, zigzag=False)
                r_zz = simulate_ring_roofline(L, cp, arch, H100_ANALYTICAL, zigzag=True)
                r_uly = simulate_ulysses_roofline(L, cp, arch, H100_ANALYTICAL)
                r_usp = simulate_usp_2d_roofline(L, cp, arch, H100_ANALYTICAL)
                sweep.append(
                    {
                        "arch": arch.name,
                        "L": L,
                        "CP": cp,
                        "L_per_CP": L // cp,
                        "naive_ring": asdict(r_naive),
                        "zigzag_ring": asdict(r_zz),
                        "ulysses": asdict(r_uly),
                        "usp_2d": asdict(r_usp),
                    }
                )

    return {"overlap_thresholds": thresholds, "sweep": sweep}


def main() -> None:
    parity = run_parity_benchmarks()
    load_bal = run_load_balance_scaling()
    roofline = run_roofline_benchmarks()

    out = {
        "parity": parity,
        "load_balance": load_bal,
        "roofline": roofline,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("=== 1. EXACT NUMERICAL PARITY (max abs error vs. single-device causal) ===")
    for dt in ["float64", "float32"]:
        p = parity[dt]
        print(
            f"  [{dt}] Naive={p['naive_ring_cp4_max_err']:.2e} | "
            f"ZigZag={p['zigzag_ring_cp4_max_err']:.2e} | "
            f"Striped={p['striped_ring_cp4_max_err']:.2e} | "
            f"Ulysses(CP=2)={p['ulysses_cp2_max_err']:.2e} | "
            f"Ulysses(CP=4,rep=2)={p['ulysses_cp4_rep2_max_err']:.2e} | "
            f"USP(U2xR4)={p['usp_u2_r4_cp8_max_err']:.2e} | "
            f"VarlenPerDoc={p['varlen_perdoc_zz_cp4_max_err']:.2e}"
        )

    print("\n=== 2. CAUSAL LOAD IMBALANCE SCALING (L=4096) ===")
    print(f"  {'CP':>4} | {'Naive Max/Mean':>14} | {'Naive Bubble%':>13} | {'ZigZag Max/Mean':>15} | {'Striped Max/Mean':>16}")
    for row in load_bal["single_doc"]:
        print(
            f"  {row['cp']:>4} | {row['naive_max_over_mean']:>13.4f}x | "
            f"{row['naive_sync_bubble_pct']:>12.2f}% | "
            f"{row['zigzag_max_over_mean']:>14.6f}x | "
            f"{row['striped_max_over_mean']:>15.6f}x"
        )

    print("\n=== 3. VARLEN PACKED-DOCUMENT LOAD BALANCE (L=16384) ===")
    print(f"  {'Scenario':<28} | {'CP':>3} | {'Global ZZ':>10} | {'Global Bubble':>13} | {'Per-Doc ZZ':>10}")
    for row in load_bal["varlen_packed"]:
        print(
            f"  {row['scenario']:<28} | {row['cp']:>3} | "
            f"{row['global_zz_max_over_mean']:>9.3f}x | "
            f"{row['global_zz_sync_bubble_pct']:>12.2f}% | "
            f"{row['per_doc_zz_max_over_mean']:>9.6f}x"
        )

    print("\n=== 4. EXACT ANALYTICAL OVERLAP THRESHOLDS (L/CP)* ON H100 (692.3 TFLOP/s FA3) ===")
    print(f"  {'Arch':<10} | {'Link':<6} | {'Mode':<4} | {'Ring (L/CP)*':>12} | {'USP U=8 (L/CP)*':>15}")
    for t in roofline["overlap_thresholds"]:
        if t["mode"] == "fwd":
            print(
                f"  {t['arch']:<10} | {t['link']:<6} | {t['mode']:<4} | "
                f"{t['ring_s_star']:>12.1f} | {t['usp_u8_s_star']:>15.1f}"
            )

    print("\n=== 5. GQA-8 END-TO-END ROOFLINE HIGHLIGHTS (Forward Latency ms & Effective MFU) ===")
    print(f"  {'L':>7} | {'CP':>3} | {'NaiveRing':>14} | {'ZigZagRing':>14} | {'Ulysses':>18} | {'USP 2D':>15}")
    for row in roofline["sweep"]:
        if row["arch"] == "GQA-8" and row["L"] in (32768, 131072, 1048576) and row["CP"] in (8, 16, 32, 64):
            nr = row["naive_ring"]
            zz = row["zigzag_ring"]
            ul = row["ulysses"]
            us = row["usp_2d"]
            l_str = f"{row['L']//1024}K" if row["L"] < 1048576 else "1M"
            print(
                f"  {l_str:>7} | {row['CP']:>3} | "
                f"{nr['total_ms']:6.2f}ms {nr['effective_mfu']*100:4.1f}% | "
                f"{zz['total_ms']:6.2f}ms {zz['effective_mfu']*100:4.1f}% | "
                f"{ul['total_ms']:6.2f}ms {ul['effective_mfu']*100:4.1f}%(r{ul['kv_replication']}) | "
                f"{us['total_ms']:6.2f}ms {us['effective_mfu']*100:4.1f}%"
            )

    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
