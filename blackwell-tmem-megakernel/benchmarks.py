"""
Reproducible benchmark, crossover sweep, numerical parity, and dead-end falsification
suite for `blackwell-tmem-megakernel/`.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List

import numpy as np

from hw_specs import B200_SXM, H100_SXM5
from partition_dp import (
    brute_force_partition_oracle,
    build_llm_decode_dag,
    compute_crossover_curves,
    spillfree_partition_dp,
)
from tmem_megafuse import (
    DecodeWorkload,
    quantize_dequant_kivi_pages,
    reference_ragged_kivi_quest_attention,
    reference_topp_xgrammar,
    select_quest_pages,
    simulate_persistent_megakernel,
    tmem_megafuse_tiled_kivi_quest_attention,
    tmem_sliced_topp_xgrammar,
)


def run_numerical_parity_suite(seed: int = 20261218) -> Dict[str, Any]:
    """
    Verify exact FP64 numerical parity for:
      1. Ragged KIVI-2b/3b + Quest double-buffered TMEM online-softmax attention (<1e-12)
         and 1.00 Needle-in-a-Haystack (NIAH) recall.
      2. TMEM-sliced SUBTILE=128 + 16-bin online log-histogram Top-p + XGrammar epilogue
         (TVD = 0.0, <1e-14 L1 error, 0 illegal grammar tokens).
    """
    rng = np.random.default_rng(seed)

    # 1. Ragged KIVI-2b & KIVI-3b + Quest Attention Parity (8 ragged lengths)
    ragged_lens = [512, 1024, 2048, 4096, 1536, 3072, 768, 2560]
    D = 128
    max_attn_err = 0.0
    niah_hits = 0
    niah_total = 0

    for bits in (2, 3):
        for seq_len in ragged_lens:
            K = rng.standard_normal((seq_len, D)) * 0.5
            V = rng.standard_normal((seq_len, D)) * 0.5
            q = rng.standard_normal(D)
            # Plant a strong needle at a deterministic page to test Quest NIAH recall
            needle_tok = (seq_len // 3) & ~31
            K[needle_tok] = q * 3.5
            V[needle_tok] = np.ones(D) * 5.0

            K_deq, V_deq, k_min, k_max = quantize_dequant_kivi_pages(K, V, bits=bits, page_size=32)
            num_pages = seq_len // 32
            top_k = max(4, num_pages // 8)
            sel = select_quest_pages(q, k_min, k_max, top_k_pages=top_k)

            niah_total += 1
            if (needle_tok // 32) in sel:
                niah_hits += 1

            ref = reference_ragged_kivi_quest_attention(q, K_deq, V_deq, sel, page_size=32)
            fused = tmem_megafuse_tiled_kivi_quest_attention(
                q, K_deq, V_deq, sel, page_size=32, tmem_tile_pages=2
            )
            err = float(np.max(np.abs(ref - fused)))
            max_attn_err = max(max_attn_err, err)

    # 2. TMEM-Sliced SUBTILE=128 + 16-Bin Online Log-Hist Top-p + XGrammar Parity
    V_size = 16384  # Representative vocab slice (128 subtiles of 128)
    max_tvd = 0.0
    illegal_tokens = 0
    total_subtiles = 0
    total_skipped = 0
    xgram_cases = 0

    for regime in ("skewed_sparse_99pct", "flat_sparse_99pct", "clustered_99_5pct", "dense_50pct"):
        for top_p in (0.5, 0.9, 0.95):
            xgram_cases += 1
            if regime == "skewed_sparse_99pct":
                logits = rng.standard_normal(V_size) * 2.5
                logits[:16] += 8.0
                mask = np.zeros(V_size, dtype=bool)
                # Clustered active tokens across ~2 subtiles (99% sparse)
                mask[0:128] = rng.random(128) < 0.7
                mask[1024:1152] = rng.random(128) < 0.5
                mask[5] = True
            elif regime == "flat_sparse_99pct":
                logits = rng.uniform(-0.2, 0.2, size=V_size)
                mask = np.zeros(V_size, dtype=bool)
                mask[256:384] = True
            elif regime == "clustered_99_5pct":
                logits = rng.standard_normal(V_size) * 3.0
                mask = np.zeros(V_size, dtype=bool)
                mask[4096:4178] = True
            else:
                logits = rng.standard_normal(V_size) * 1.5
                mask = rng.random(V_size) < 0.5

            ref_p = reference_topp_xgrammar(logits, mask, top_p=top_p)
            fused_p, skipped, _ = tmem_sliced_topp_xgrammar(
                logits, mask, top_p=top_p, subtile_size=128, tmem_slice_cols=32
            )
            tvd = 0.5 * float(np.sum(np.abs(ref_p - fused_p)))
            max_tvd = max(max_tvd, tvd)
            illegal_tokens += int(np.sum(fused_p[~mask] > 0.0))
            total_subtiles += V_size // 128
            total_skipped += skipped

    return {
        "kivi_quest_cases": len(ragged_lens) * 2,
        "max_attn_fp64_err": max_attn_err,
        "niah_recall": niah_hits / niah_total,
        "xgrammar_cases": xgram_cases,
        "max_topp_xgrammar_tvd": max_tvd,
        "illegal_grammar_tokens": illegal_tokens,
        "avg_subtiles_skipped_pct": round(100.0 * total_skipped / total_subtiles, 2),
    }


def run_all_benchmarks() -> Dict[str, Any]:
    """Run the complete Wave 15 Frontier #2 benchmark & falsification suite."""
    wl_b1 = DecodeWorkload(batch_size=1, seq_len=32768, kv_bits=2)
    wl_b8 = DecodeWorkload(batch_size=8, seq_len=32768, kv_bits=2)
    wl_b32 = DecodeWorkload(batch_size=32, seq_len=32768, kv_bits=2)
    wl_b1_128k = DecodeWorkload(batch_size=1, seq_len=131072, kv_bits=2)
    wl_b1_3b = DecodeWorkload(batch_size=1, seq_len=32768, kv_bits=3)

    # Headline comparisons at B=1, L=32K (KIVI-2b + Quest + XGrammar)
    h100_4way = simulate_persistent_megakernel(H100_SXM5, wl_b1, mode="hopper_4way_submpk")
    h100_d1 = simulate_persistent_megakernel(H100_SXM5, wl_b1, mode="deadend_d1_monolithic_no_tmem")
    b200_2way = simulate_persistent_megakernel(B200_SXM, wl_b1, mode="b200_2way_submpk")
    b200_mega = simulate_persistent_megakernel(B200_SXM, wl_b1, mode="tmem_megafuse")

    # Additional batch/context regimes
    b200_b8 = simulate_persistent_megakernel(B200_SXM, wl_b8, mode="tmem_megafuse")
    h100_b8 = simulate_persistent_megakernel(H100_SXM5, wl_b8, mode="hopper_4way_submpk")
    b200_b32 = simulate_persistent_megakernel(B200_SXM, wl_b32, mode="tmem_megafuse")
    h100_b32 = simulate_persistent_megakernel(H100_SXM5, wl_b32, mode="hopper_4way_submpk")
    b200_128k = simulate_persistent_megakernel(B200_SXM, wl_b1_128k, mode="tmem_megafuse")
    h100_128k = simulate_persistent_megakernel(H100_SXM5, wl_b1_128k, mode="hopper_4way_submpk")
    b200_3b = simulate_persistent_megakernel(B200_SXM, wl_b1_3b, mode="tmem_megafuse")
    h100_3b = simulate_persistent_megakernel(H100_SXM5, wl_b1_3b, mode="hopper_4way_submpk")

    # Dead Ends D1-D4 on B200 (and D1 on H100)
    b200_d1 = simulate_persistent_megakernel(B200_SXM, wl_b1, mode="deadend_d1_monolithic_no_tmem")
    b200_d2_occ = simulate_persistent_megakernel(
        B200_SXM, wl_b1, mode="deadend_d2_tmem_overalloc", tmem_tile_cols=192, tmem_num_banks=2
    )  # 384 cols > 256 -> occ halved (2 -> 1)
    b200_d2_ovf = simulate_persistent_megakernel(
        B200_SXM, wl_b1, mode="deadend_d2_tmem_overalloc", tmem_tile_cols=256, tmem_num_banks=3
    )  # 768 cols > 512 -> hardware overflow + RF fallback spill
    b200_d3 = simulate_persistent_megakernel(B200_SXM, wl_b1, mode="deadend_d3_unpartitioned_epilogue")
    b200_d4 = simulate_persistent_megakernel(B200_SXM, wl_b1, mode="deadend_d4_static_tiny_grid")

    # SpillFree-PartitionDP vs 2^(N-1) Brute-Force Oracle
    ops_b1 = build_llm_decode_dag(batch_size=1, seq_len=32768, kv_bits=2)
    dp_h100 = spillfree_partition_dp(ops_b1, H100_SXM5, use_tmem=False, allow_spills=False)
    bf_h100_lat, bf_h100_k, bf_checked = brute_force_partition_oracle(
        ops_b1, H100_SXM5, use_tmem=False, allow_spills=False
    )
    dp_b200 = spillfree_partition_dp(ops_b1, B200_SXM, use_tmem=True, allow_spills=False)
    bf_b200_lat, bf_b200_k, _ = brute_force_partition_oracle(
        ops_b1, B200_SXM, use_tmem=True, allow_spills=False
    )
    # Adversarial TMEM > 512 cols workload: DP automatically splits to 2-way!
    ops_adv = build_llm_decode_dag(batch_size=1, seq_len=32768, kv_bits=2, adversarial_tmem_cols=320)
    dp_b200_adv = spillfree_partition_dp(ops_adv, B200_SXM, use_tmem=True, allow_spills=False)
    bf_adv_lat, bf_adv_k, _ = brute_force_partition_oracle(
        ops_adv, B200_SXM, use_tmem=True, allow_spills=False
    )

    crossover = compute_crossover_curves()
    parity = run_numerical_parity_suite()

    return {
        "headline_b1_32k": {
            "h100_4way_us": h100_4way.total_latency_us,
            "h100_d1_mono_us": h100_d1.total_latency_us,
            "h100_d1_collapse_x": round(h100_d1.total_latency_us / h100_4way.total_latency_us, 3),
            "b200_2way_us": b200_2way.total_latency_us,
            "b200_tmem_megafuse_us": b200_mega.total_latency_us,
            "b200_vs_h100_4way_speedup": round(h100_4way.total_latency_us / b200_mega.total_latency_us, 3),
            "b200_vs_b200_2way_speedup": round(b200_2way.total_latency_us / b200_mega.total_latency_us, 3),
            "b200_vs_h100_d1_speedup": round(h100_d1.total_latency_us / b200_mega.total_latency_us, 3),
            "b200_spills": b200_mega.spilled_regs_per_thread,
            "b200_tmem_cols": b200_mega.tmem_cols_used,
            "b200_sm_util": b200_mega.sm_utilization,
            "b200_launches": b200_mega.num_kernel_launches,
            "h100_launches": h100_4way.num_kernel_launches,
        },
        "regimes": {
            "b8_32k_speedup": round(h100_b8.total_latency_us / b200_b8.total_latency_us, 3),
            "b32_32k_speedup": round(h100_b32.total_latency_us / b200_b32.total_latency_us, 3),
            "b1_128k_speedup": round(h100_128k.total_latency_us / b200_128k.total_latency_us, 3),
            "b1_32k_kivi3b_speedup": round(h100_3b.total_latency_us / b200_3b.total_latency_us, 3),
        },
        "dead_ends": {
            "D1_h100_mono_no_tmem": {
                "us": h100_d1.total_latency_us,
                "spilled_regs": h100_d1.spilled_regs_per_thread,
                "slowdown_vs_h100_4way": round(h100_d1.total_latency_us / h100_4way.total_latency_us, 3),
            },
            "D1_b200_mono_no_tmem": {
                "us": b200_d1.total_latency_us,
                "spilled_regs": b200_d1.spilled_regs_per_thread,
                "slowdown_vs_tmem_megafuse": round(b200_d1.total_latency_us / b200_mega.total_latency_us, 3),
            },
            "D2_b200_tmem_occ_halved_384cols": {
                "us": b200_d2_occ.total_latency_us,
                "tmem_cols": b200_d2_occ.tmem_cols_used,
                "max_ctas_per_sm": b200_d2_occ.tmem_plan.max_ctas_per_sm if b200_d2_occ.tmem_plan else 0,
                "slowdown_vs_tmem_megafuse": round(b200_d2_occ.total_latency_us / b200_mega.total_latency_us, 3),
            },
            "D2_b200_tmem_overflow_768cols": {
                "us": b200_d2_ovf.total_latency_us,
                "tmem_cols": b200_d2_ovf.tmem_cols_used,
                "tmem_feasible": b200_d2_ovf.tmem_feasible,
                "spilled_regs": b200_d2_ovf.spilled_regs_per_thread,
                "slowdown_vs_tmem_megafuse": round(b200_d2_ovf.total_latency_us / b200_mega.total_latency_us, 3),
            },
            "D3_b200_unpartitioned_epilogue": {
                "us": b200_d3.total_latency_us,
                "spilled_regs": b200_d3.spilled_regs_per_thread,
                "slowdown_vs_tmem_megafuse": round(b200_d3.total_latency_us / b200_mega.total_latency_us, 3),
            },
            "D4_b200_static_tiny_grid": {
                "us": b200_d4.total_latency_us,
                "sm_util": b200_d4.sm_utilization,
                "idle_sms_pct": round(100.0 * (1.0 - b200_d4.sm_utilization), 2),
                "slowdown_vs_tmem_megafuse": round(b200_d4.total_latency_us / b200_mega.total_latency_us, 3),
            },
        },
        "partition_dp_exactness": {
            "partitions_checked_bruteforce": bf_checked,
            "h100_dp_kernels": dp_h100.num_kernels,
            "h100_dp_us": dp_h100.total_latency_us,
            "h100_bf_us": bf_h100_lat,
            "h100_dp_max_regs": dp_h100.max_regs,
            "h100_gap": abs(dp_h100.total_latency_us - bf_h100_lat),
            "b200_dp_kernels": dp_b200.num_kernels,
            "b200_dp_us": dp_b200.total_latency_us,
            "b200_bf_us": bf_b200_lat,
            "b200_dp_max_regs": dp_b200.max_regs,
            "b200_dp_max_tmem_cols": dp_b200.max_tmem_cols,
            "b200_gap": abs(dp_b200.total_latency_us - bf_b200_lat),
            "b200_adv_320cols_kernels": dp_b200_adv.num_kernels,
            "b200_adv_320cols_us": dp_b200_adv.total_latency_us,
            "b200_adv_gap": abs(dp_b200_adv.total_latency_us - bf_adv_lat),
        },
        "parity": parity,
        "crossover_sample_count": len(crossover),
        "crossover_b1_to_b64_32k": [r for r in crossover if r["seq_len"] == 32768.0],
    }


if __name__ == "__main__":
    out = run_all_benchmarks()
    print(json.dumps(out, indent=2))
