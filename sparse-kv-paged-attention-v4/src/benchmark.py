"""End-to-end benchmark runner for sparse-kv-paged-attention-v4."""

from __future__ import annotations

from typing import Any, Dict, List

from .allocator import (
    BuddySlabKVAllocator,
    FixedPagedKVAllocator,
    simulate_naive_compaction,
    verify_exact_attention_parity,
)
from .hardware_model import (
    B200_SXM,
    DEFAULT_MODEL,
    GPU_PROFILES,
    H100_SXM5,
    evaluate_page_table_and_hbm,
    exact_pagesize_opt,
)
from .traces import (
    WorkloadTrace,
    generate_agentic_tree_trace,
    generate_rag_128k_trace,
    generate_short_chat_trace,
)


def benchmark_trace_on_gpu(trace: WorkloadTrace, gpu_name: str) -> Dict[str, Any]:
    gpu = GPU_PROFILES[gpu_name]
    fixed_sizes = [1, 16, 32, 64, 256]
    opt = exact_pagesize_opt(
        mean_seq_len=trace.mean_length,
        gpu=gpu,
        prefix_branch_weight=trace.prefix_branch_weight,
        model=DEFAULT_MODEL,
    )

    methods: Dict[str, Dict[str, float]] = {}

    for bp in fixed_sizes:
        alloc = FixedPagedKVAllocator(page_size=bp)
        for s in trace.sequences:
            alloc.allocate_sequence(s.seq_id, s.tokens, s.shared_prefix_len)
        m = alloc.metrics(keep_masks=trace.keep_masks if trace.sparse_eviction_target_pct > 0 else None)
        hw = evaluate_page_table_and_hbm(trace.lengths, bp, None, gpu, DEFAULT_MODEL)
        methods[f"Fixed(Bp={bp})"] = {
            "page_size": float(bp),
            "internal_frag_pct": m.internal_frag_pct,
            "prefix_hit_rate_pct": m.prefix_hit_rate_pct,
            "radix_hbm_saved_pct": m.hbm_capacity_saved_via_radix_pct,
            "zombie_waste_pct": m.zombie_page_waste_pct,
            "sparse_hbm_savings_pct": m.effective_sparse_hbm_savings_pct,
            "per_seq_pt_kib": hw["per_seq_pt_kib"],
            "single_layer_pt_mib": hw["single_layer_pt_mib"],
            "pte_traffic_pct": hw["pte_traffic_pct"],
            "effective_bw_pct": hw["effective_bw_pct"],
            "effective_bw_tbs": hw["effective_bw_tbs"],
            "smem_overflow": hw["smem_overflow"],
            "l2_overflow": hw["l2_overflow"],
        }

    # Exact-PageSize-Opt selects optimal power-of-two fixed page size
    bp_opt = opt.b_star_pow2
    if f"Fixed(Bp={bp_opt})" in methods:
        opt_row = dict(methods[f"Fixed(Bp={bp_opt})"])
    else:
        alloc = FixedPagedKVAllocator(page_size=bp_opt)
        for s in trace.sequences:
            alloc.allocate_sequence(s.seq_id, s.tokens, s.shared_prefix_len)
        m = alloc.metrics(keep_masks=trace.keep_masks if trace.sparse_eviction_target_pct > 0 else None)
        hw = evaluate_page_table_and_hbm(trace.lengths, bp_opt, None, gpu, DEFAULT_MODEL)
        opt_row = {
            "page_size": float(bp_opt),
            "internal_frag_pct": m.internal_frag_pct,
            "prefix_hit_rate_pct": m.prefix_hit_rate_pct,
            "radix_hbm_saved_pct": m.hbm_capacity_saved_via_radix_pct,
            "zombie_waste_pct": m.zombie_page_waste_pct,
            "sparse_hbm_savings_pct": m.effective_sparse_hbm_savings_pct,
            "per_seq_pt_kib": hw["per_seq_pt_kib"],
            "single_layer_pt_mib": hw["single_layer_pt_mib"],
            "pte_traffic_pct": hw["pte_traffic_pct"],
            "effective_bw_pct": hw["effective_bw_pct"],
            "effective_bw_tbs": hw["effective_bw_tbs"],
            "smem_overflow": hw["smem_overflow"],
            "l2_overflow": hw["l2_overflow"],
        }
    opt_row["b_star_continuous"] = opt.b_star_continuous
    opt_row["am_gm_floor_cost"] = opt.am_gm_floor_cost
    opt_row["buddyslab_beats_am_gm"] = 1.0 if opt.buddyslab_beats_am_gm else 0.0
    methods["Exact-PageSize-Opt"] = opt_row

    # Novel Method 1: BuddySlab-PagedKV (64, 8)
    buddy = BuddySlabKVAllocator(b_super=64, b_slab=8)
    for s in trace.sequences:
        buddy.allocate_sequence(s.seq_id, s.tokens, s.shared_prefix_len)
    bm = buddy.metrics(keep_masks=trace.keep_masks if trace.sparse_eviction_target_pct > 0 else None)
    bhw = evaluate_page_table_and_hbm(trace.lengths, 64, 8, gpu, DEFAULT_MODEL)
    methods["BuddySlab(64,8)"] = {
        "page_size": 64.0,
        "slab_size": 8.0,
        "internal_frag_pct": bm.internal_frag_pct,
        "prefix_hit_rate_pct": bm.prefix_hit_rate_pct,
        "radix_hbm_saved_pct": bm.hbm_capacity_saved_via_radix_pct,
        "zombie_waste_pct": bm.zombie_page_waste_pct,
        "sparse_hbm_savings_pct": bm.effective_sparse_hbm_savings_pct,
        "per_seq_pt_kib": bhw["per_seq_pt_kib"],
        "single_layer_pt_mib": bhw["single_layer_pt_mib"],
        "pte_traffic_pct": bhw["pte_traffic_pct"],
        "effective_bw_pct": bhw["effective_bw_pct"],
        "effective_bw_tbs": bhw["effective_bw_tbs"],
        "superpage_token_share_pct": bhw["superpage_token_share_pct"],
        "smem_overflow": bhw["smem_overflow"],
        "l2_overflow": bhw["l2_overflow"],
    }

    # Dead End 3: Naive Compaction stall on this trace's physical KV pool
    comp = simulate_naive_compaction(
        total_live_tokens=bm.total_allocated_tokens,
        hbm_bw_tbs=gpu.hbm_bw_tbs,
        bytes_per_token_all_layers=DEFAULT_MODEL.bytes_per_token_all_layers,
    )

    return {
        "trace": trace.name,
        "gpu": gpu_name,
        "mean_length": trace.mean_length,
        "exact_opt": {
            "b_star_continuous": opt.b_star_continuous,
            "b_star_pow2": opt.b_star_pow2,
            "am_gm_floor_cost": opt.am_gm_floor_cost,
            "single_tier_opt_cost": opt.single_tier_opt_cost,
            "buddyslab_cost": opt.buddyslab_cost,
            "buddyslab_beats_am_gm": opt.buddyslab_beats_am_gm,
            "buddyslab_savings_vs_opt_pct": opt.buddyslab_savings_vs_opt_pct,
        },
        "methods": methods,
        "compaction_dead_end": comp,
    }


def run_full_benchmark() -> Dict[str, Any]:
    traces = [
        generate_short_chat_trace(),
        generate_agentic_tree_trace(),
        generate_rag_128k_trace(),
    ]
    results: Dict[str, Any] = {"runs": {}, "parity": {}, "high_batch_128k_pt_stress": {}}

    for gpu_name in ("H100-SXM5", "B200-SXM"):
        results["runs"][gpu_name] = {}
        for tr in traces:
            results["runs"][gpu_name][tr.name] = benchmark_trace_on_gpu(tr, gpu_name)

        # High-batch 128K page-table L2/SMEM stress test (B=256, L=131072)
        gpu = GPU_PROFILES[gpu_name]
        lens_256 = [131_072] * 256
        results["high_batch_128k_pt_stress"][gpu_name] = {
            "Bp=1": evaluate_page_table_and_hbm(lens_256, 1, None, gpu, DEFAULT_MODEL),
            "Bp=16": evaluate_page_table_and_hbm(lens_256, 16, None, gpu, DEFAULT_MODEL),
            "BuddySlab(64,8)": evaluate_page_table_and_hbm(lens_256, 64, 8, gpu, DEFAULT_MODEL),
        }

    # Exact FP64 attention parity across multiple non-aligned sequence lengths
    results["parity"] = {
        "L=317": verify_exact_attention_parity(seq_len=317, seed=20261218),
        "L=1029": verify_exact_attention_parity(seq_len=1029, seed=20261219),
    }
    return results


if __name__ == "__main__":
    out = run_full_benchmark()
    print("=== Exact FP64 Parity ===")
    for k, v in out["parity"].items():
        print(f"  {k}: kv_err={v['kv_gather_max_err']:.2e}, attn_max_err={v['attn_max_abs_err']:.2e}, rel_l2={v['attn_rel_l2_err']:.2e}")
    for gpu_name in ("H100-SXM5", "B200-SXM"):
        print(f"\n==================== {gpu_name} ====================")
        for tr_name, r in out["runs"][gpu_name].items():
            eo = r["exact_opt"]
            comp = r["compaction_dead_end"]
            print(f"\nTrace: {tr_name} (mean_L={r['mean_length']:.1f}) | Exact-PageSize-Opt: B*={eo['b_star_continuous']:.1f} -> {eo['b_star_pow2']} | BuddySlab beats AM-GM: {eo['buddyslab_beats_am_gm']} ({eo['buddyslab_savings_vs_opt_pct']:.1f}% lower cost)")
            print(f"  {'Method':<18} {'Frag%':>7} {'PrefixHit%':>10} {'Zombie%':>8} {'SpSave%':>8} {'EffBW%':>8} {'BW(TB/s)':>9} {'PTE%':>6}")
            for mname, m in r["methods"].items():
                print(f"  {mname:<18} {m['internal_frag_pct']:>7.2f} {m['prefix_hit_rate_pct']:>10.2f} {m['zombie_waste_pct']:>8.2f} {m['sparse_hbm_savings_pct']:>8.2f} {m['effective_bw_pct']:>8.2f} {m['effective_bw_tbs']:>9.2f} {m['pte_traffic_pct']:>6.2f}")
            print(f"  Compaction Dead End: p99_stall={comp['p99_stall_ms']:.2f} ms, memcpy={comp['memcpy_gib']:.2f} GiB, extra_HBM={comp['extra_hbm_traffic_pct']:.1f}%")
        st = out["high_batch_128k_pt_stress"][gpu_name]
        print(f"\nHigh-Batch 128K PT Stress (B=256, L=128K) on {gpu_name}:")
        for mname, m in st.items():
            print(f"  {mname:<16}: per_seq_PT={m['per_seq_pt_kib']:.1f} KiB (SMEM_ovf={int(m['smem_overflow'])}), L2_PT={m['single_layer_pt_mib']:.2f} MiB (L2_ovf={int(m['l2_overflow'])}), EffBW={m['effective_bw_pct']:.2f}% ({m['effective_bw_tbs']:.2f} TB/s)")
