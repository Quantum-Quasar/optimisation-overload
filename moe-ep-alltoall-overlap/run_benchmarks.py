"""
Run comprehensive deterministic MoE EP routing, EPLB, and DeepEP overlap benchmarks.
Outputs clean tables to stdout and writes structured JSON to results.json.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List
import numpy as np

from routing_sim import (
    MoEConfig,
    compute_load_stats,
    generate_stream_logits,
    plan_eplb_replicas,
    simulate_aux_loss_vs_bias_training,
    simulate_bias_oscillation_and_shift,
    simulate_capacity_factor_routing,
    simulate_node_limited_routing,
    topk_indices_and_values,
    verify_eplb_exact_output_parity,
)
from deepep_overlap import (
    HardwareSpec,
    MoELayerSpec,
    simulate_deepep_layer,
    simulate_fp8_dispatch_vs_combine_precision,
)


def run_all_benchmarks() -> Dict[str, Any]:
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Hard Capacity Factor C in {1.0, 1.25, 1.5, 2.0} under Uniform, Zipf, Domain-Shift
    #    (E=256, top-k=8, EP=32, T=4096)
    # ------------------------------------------------------------------
    cfg256 = MoEConfig(num_experts=256, top_k=8, ep_size=32, batch_tokens=4096)
    cap_results: Dict[str, List[Dict[str, float]]] = {}
    for mode in ("uniform", "zipf", "domain_shift"):
        rng = np.random.default_rng(101)
        logits, _, _ = generate_stream_logits(cfg256, rng, mode=mode, zipf_alpha=1.0)
        cap_results[mode] = [
            simulate_capacity_factor_routing(logits, cfg256.top_k, C, cfg256.ep_size)
            for C in (1.0, 1.25, 1.5, 2.0)
        ]
    results["capacity_factor_sweep"] = cap_results

    # Sweep E in {64, 256} and top-k in {2, 6, 8} under Zipfian skew
    topk_sweep = []
    for E, k in [(64, 2), (64, 6), (256, 8)]:
        cfg_ek = MoEConfig(num_experts=E, top_k=k, ep_size=16, batch_tokens=4096)
        rng = np.random.default_rng(102)
        logits, _, _ = generate_stream_logits(cfg_ek, rng, mode="zipf", zipf_alpha=1.0)
        r_c10 = simulate_capacity_factor_routing(logits, k, 1.0, cfg_ek.ep_size)
        r_c125 = simulate_capacity_factor_routing(logits, k, 1.25, cfg_ek.ep_size)
        topk_sweep.append({
            "E": E,
            "top_k": k,
            "raw_expert_imbalance": r_c10["raw_expert_imbalance"],
            "c100_drop_rate": r_c10["token_drop_rate"],
            "c125_drop_rate": r_c125["token_drop_rate"],
            "c125_padding_waste": r_c125["padding_waste_frac"],
        })
    results["expert_topk_sweep"] = topk_sweep

    # ------------------------------------------------------------------
    # 2. Aux-Loss vs. Aux-Loss-Free Dynamic Bias Training (E=64, top-k=6, EP=16)
    # ------------------------------------------------------------------
    aux_sweep = [
        simulate_aux_loss_vs_bias_training(aux_alpha=a, bias_gamma=0.0, lr=2.0, steps=150, seed=42)
        for a in (0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0)
    ]
    bias_train_sweep = [
        simulate_aux_loss_vs_bias_training(aux_alpha=0.0, bias_gamma=g, lr=2.0, steps=150, seed=42)
        for g in (0.005, 0.02, 0.05, 0.15, 0.5)
    ]
    results["aux_loss_sweep"] = aux_sweep
    results["bias_training_sweep"] = bias_train_sweep

    # ------------------------------------------------------------------
    # 3. Aux-Loss-Free Dynamic Bias Gamma Oscillation & Domain-Shift Recovery (E=256, top-k=8)
    # ------------------------------------------------------------------
    cfg256_fast = MoEConfig(num_experts=256, top_k=8, ep_size=32, batch_tokens=1024)
    gamma_sweep = [
        simulate_bias_oscillation_and_shift(cfg256_fast, gamma=g, steps_pre=70, steps_post=70, seed=7)
        for g in (0.0, 0.005, 0.02, 0.05, 0.15, 0.5, 1.0)
    ]
    results["bias_gamma_oscillation_sweep"] = gamma_sweep

    # ------------------------------------------------------------------
    # 4. Node-Limited Routing across EP in {8, 16, 32, 64} (N_nodes in {1, 2, 4, 8})
    # ------------------------------------------------------------------
    node_limit_results = []
    for ep in (8, 16, 32, 64):
        cfg_ep = MoEConfig(num_experts=256, top_k=8, ep_size=ep, batch_tokens=4096)
        rng = np.random.default_rng(202)
        logits, _, _ = generate_stream_logits(
            cfg_ep, rng, mode="zipf", zipf_alpha=1.0, cross_node_domains=True
        )
        N = cfg_ep.num_nodes
        m_list: List[Any] = [None]
        for m in (1, 2, 4):
            if m < N:
                m_list.append(m)
        for m in m_list:
            r = simulate_node_limited_routing(logits, cfg_ep, m_nodes=m)
            r["ep_size"] = float(ep)
            r["limited"] = m is not None
            node_limit_results.append(r)
    results["node_limited_routing"] = node_limit_results

    # ------------------------------------------------------------------
    # 5. EPLB Redundant Hot-Expert Replication (Serving, E=256, EP=32) + Exact Parity
    # ------------------------------------------------------------------
    eplb_results: Dict[str, Any] = {}
    for mode in ("zipf", "domain_shift"):
        rng = np.random.default_rng(303)
        logits, _, _ = generate_stream_logits(cfg256, rng, mode=mode, zipf_alpha=1.1)
        topk_idx, _ = topk_indices_and_values(logits, cfg256.top_k)
        loads = np.bincount(topk_idx.reshape(-1), minlength=cfg256.num_experts).astype(np.float64)
        mode_rows = []
        for r_slots in (0, 32, 64, 128):
            _, _, m = plan_eplb_replicas(loads, cfg256.ep_size, r_slots)
            mode_rows.append(m)
        eplb_results[mode] = mode_rows
    eplb_results["exact_output_parity_max_abs_err"] = verify_eplb_exact_output_parity()
    results["eplb_serving"] = eplb_results

    # ------------------------------------------------------------------
    # 6. DeepEP NVLink + RDMA All-to-All Overlap Roofline across EP in {8, 16, 32, 64}
    # ------------------------------------------------------------------
    hw = HardwareSpec()
    layer = MoELayerSpec()
    fp8_b = 1.03125
    bf16_b = 2.0

    ep_scaling = []
    for ep in (8, 16, 32, 64):
        if ep == 64:
            m_cap = 4  # DeepSeek-V3 M=4 on 8 nodes
        elif ep == 32:
            m_cap = 2  # 4 nodes -> M=2 halves RDMA
        elif ep == 16:
            m_cap = 2  # 2 nodes
        else:
            m_cap = 1  # 1 node (pure NVLink)

        r_block_flat = simulate_deepep_layer(
            hw, layer, ep, gpu_imbalance=1.0, overlap_mode="blocking",
            dispatch_bytes_per_elem=bf16_b, combine_bytes_per_elem=bf16_b,
            hierarchical_dedup=False, m_nodes_limit=None,
        )
        r_block_hier = simulate_deepep_layer(
            hw, layer, ep, gpu_imbalance=1.0, overlap_mode="blocking",
            dispatch_bytes_per_elem=bf16_b, combine_bytes_per_elem=bf16_b,
            hierarchical_dedup=True, m_nodes_limit=None,
        )
        r_pp_bf16 = simulate_deepep_layer(
            hw, layer, ep, gpu_imbalance=1.0, overlap_mode="pingpong",
            dispatch_bytes_per_elem=bf16_b, combine_bytes_per_elem=bf16_b,
            hierarchical_dedup=True, m_nodes_limit=None,
        )
        r_pp_fp8 = simulate_deepep_layer(
            hw, layer, ep, gpu_imbalance=1.0, overlap_mode="pingpong",
            dispatch_bytes_per_elem=fp8_b, combine_bytes_per_elem=bf16_b,
            hierarchical_dedup=True, m_nodes_limit=None,
        )
        r_pp_full = simulate_deepep_layer(
            hw, layer, ep, gpu_imbalance=1.0, overlap_mode="pingpong",
            dispatch_bytes_per_elem=fp8_b, combine_bytes_per_elem=bf16_b,
            hierarchical_dedup=True, m_nodes_limit=m_cap,
        )
        ep_scaling.append({
            "ep_size": ep,
            "m_cap": m_cap,
            "blocking_flat_bf16": r_block_flat,
            "blocking_hier_bf16": r_block_hier,
            "pingpong_hier_bf16": r_pp_bf16,
            "pingpong_hier_fp8disp": r_pp_fp8,
            "pingpong_full_opt": r_pp_full,
            "speedup_full_vs_block_flat": r_block_flat["t_step_ms"] / r_pp_full["t_step_ms"],
            "speedup_full_vs_block_hier": r_block_hier["t_step_ms"] / r_pp_full["t_step_ms"],
            "speedup_fp8_vs_bf16_pp": r_pp_bf16["t_step_ms"] / r_pp_fp8["t_step_ms"],
        })
    results["deepep_ep_scaling"] = ep_scaling

    # ------------------------------------------------------------------
    # 7. Straggler Tail Amplification across EP in {8, 16, 32, 64}
    # ------------------------------------------------------------------
    straggler_rows = []
    for ep in (8, 16, 32, 64):
        cfg_ep = MoEConfig(num_experts=256, top_k=8, ep_size=ep, batch_tokens=4096)
        rng = np.random.default_rng(404)
        logits_zipf, _, _ = generate_stream_logits(cfg_ep, rng, mode="zipf", zipf_alpha=1.0)
        topk_idx, _ = topk_indices_and_values(logits_zipf, cfg_ep.top_k)
        loads = np.bincount(topk_idx.reshape(-1), minlength=256).astype(np.float64)
        st = compute_load_stats(loads, ep)
        _, _, eplb_1pg = plan_eplb_replicas(loads, ep, ep)
        _, _, eplb64 = plan_eplb_replicas(loads, ep, 64)

        m_cap = 2 if ep == 32 else (4 if ep == 64 else max(1, ep // 8))
        sim_ideal = simulate_deepep_layer(
            hw, layer, ep, gpu_imbalance=1.0, overlap_mode="pingpong",
            dispatch_bytes_per_elem=fp8_b, combine_bytes_per_elem=bf16_b,
            hierarchical_dedup=True, m_nodes_limit=m_cap,
        )
        sim_skew = simulate_deepep_layer(
            hw, layer, ep, gpu_imbalance=st["gpu_imbalance"], overlap_mode="pingpong",
            dispatch_bytes_per_elem=fp8_b, combine_bytes_per_elem=bf16_b,
            hierarchical_dedup=True, m_nodes_limit=m_cap,
        )
        sim_eplb64 = simulate_deepep_layer(
            hw, layer, ep, gpu_imbalance=eplb64["eplb_gpu_imbalance"], overlap_mode="pingpong",
            dispatch_bytes_per_elem=fp8_b, combine_bytes_per_elem=bf16_b,
            hierarchical_dedup=True, m_nodes_limit=m_cap,
        )
        straggler_rows.append({
            "ep_size": ep,
            "expert_imbalance": st["expert_imbalance"],
            "raw_gpu_imbalance": st["gpu_imbalance"],
            "eplb_1slot_per_gpu_imbalance": eplb_1pg["eplb_gpu_imbalance"],
            "eplb64_gpu_imbalance": eplb64["eplb_gpu_imbalance"],
            "ideal_step_ms": sim_ideal["t_step_ms"],
            "ideal_mfu_pct": sim_ideal["mfu_pct"],
            "skew_step_ms": sim_skew["t_step_ms"],
            "skew_mfu_pct": sim_skew["mfu_pct"],
            "eplb64_step_ms": sim_eplb64["t_step_ms"],
            "eplb64_mfu_pct": sim_eplb64["mfu_pct"],
            "straggler_slowdown": sim_skew["t_step_ms"] / sim_ideal["t_step_ms"],
            "eplb64_recovery_speedup": sim_skew["t_step_ms"] / sim_eplb64["t_step_ms"],
        })
    results["straggler_ep_sweep"] = straggler_rows

    # ------------------------------------------------------------------
    # 8. FP8 Dispatch + BF16 Combine vs FP8 Dispatch + FP8 Combine Precision
    # ------------------------------------------------------------------
    results["fp8_precision"] = simulate_fp8_dispatch_vs_combine_precision()

    results["runtime_sec"] = round(time.perf_counter() - t0, 3)
    return results


def print_summary(res: Dict[str, Any]) -> None:
    print(f"=== MoE EP & DeepEP Overlap Benchmark Summary (runtime={res['runtime_sec']}s) ===\n")

    print("1) Hard Capacity Factor C (E=256, k=8, EP=32):")
    for mode in ("uniform", "zipf", "domain_shift"):
        print(f"  Stream={mode}:")
        for r in res["capacity_factor_sweep"][mode]:
            print(
                f"    C={r['capacity_factor']:4.2f} | drop={100*r['token_drop_rate']:5.2f}% "
                f"| top1_drop={100*r['top1_drop_rate']:5.2f}% "
                f"| mass_drop={100*r['dropped_gate_mass_frac']:5.2f}% "
                f"| pad_waste={100*r['padding_waste_frac']:5.2f}% "
                f"| raw_imb={r['raw_expert_imbalance']:.2f}x"
            )

    print("\n2) Aux-Loss vs Aux-Loss-Free Dynamic Bias Training (E=64, k=6, EP=16, Zipf=1.1):")
    print("  Aux-Loss Sweep:")
    for r in res["aux_loss_sweep"]:
        print(
            f"    alpha={r['aux_alpha']:5.2f} | imb={r['final_expert_imbalance']:.2f}x "
            f"| task_loss={r['final_task_loss']:.4f} | purity={100*r['final_domain_purity']:5.1f}% "
            f"| grad_cos={r['mean_grad_cosine']:+.3f}"
        )
    print("  Aux-Loss-Free Bias Sweep:")
    for r in res["bias_training_sweep"]:
        print(
            f"    gamma={r['bias_gamma']:5.3f} | imb={r['final_expert_imbalance']:.2f}x "
            f"| std={r['tail_imbalance_std']:.3f} | task_loss={r['final_task_loss']:.4f} "
            f"| purity={100*r['final_domain_purity']:5.1f}% | grad_cos={r['mean_grad_cosine']:+.3f}"
        )

    print("\n3) Dynamic Bias Gamma Oscillation & Domain-Shift Recovery (E=256, k=8):")
    for r in res["bias_gamma_oscillation_sweep"]:
        print(
            f"    gamma={r['gamma']:5.3f} | pre_imb={r['pre_steady_imbalance']:.2f}x "
            f"| osc_L1={r['step_to_step_l1_oscillation']:.3f} "
            f"| shift_peak={r['shift_peak_imbalance']:.2f}x "
            f"| post_imb={r['post_steady_imbalance']:.2f}x"
        )

    print("\n4) Node-Limited Routing (E=256, k=8, Zipf=1.0, cross-node domains):")
    for r in res["node_limited_routing"]:
        tag = f"M={int(r['m_nodes'])}" if r["limited"] else "Unconstrained"
        print(
            f"    EP={int(r['ep_size']):2d} (N={int(r['num_nodes'])}) | {tag:13s} "
            f"| max_nodes={int(r['max_distinct_nodes'])} "
            f"| mean_nodes={r['mean_distinct_nodes']:.2f} "
            f"| remote_dedup={r['mean_remote_nodes_dedup']:.2f} "
            f"| remote_flat={r['mean_remote_experts_flat']:.2f} "
            f"| mass_ret={100*r['affinity_mass_retention']:5.2f}%"
        )

    print("\n5) EPLB Serving Hot-Expert Replication (E=256, EP=32):")
    print(f"    Exact output parity max_abs_err = {res['eplb_serving']['exact_output_parity_max_abs_err']:.2e}")
    for mode in ("zipf", "domain_shift"):
        print(f"  Stream={mode}:")
        for r in res["eplb_serving"][mode]:
            print(
                f"    +{int(r['redundancy_slots']):3d} slots (+{r['hbm_weight_overhead_pct']:4.1f}% HBM) "
                f"| base_gpu_imb={r['baseline_gpu_imbalance']:.2f}x -> eplb={r['eplb_gpu_imbalance']:.2f}x "
                f"({r['imbalance_reduction_ratio']:.2f}x cut) | max_rep={int(r['max_replicas_for_hottest'])}"
            )

    print("\n6) DeepEP NVLink (900 GB/s) + RDMA (400 Gbps) Overlap Scaling (imb=1.0):")
    for row in res["deepep_ep_scaling"]:
        bf = row["blocking_flat_bf16"]
        bh = row["blocking_hier_bf16"]
        pb = row["pingpong_hier_bf16"]
        pf = row["pingpong_hier_fp8disp"]
        po = row["pingpong_full_opt"]
        print(
            f"    EP={row['ep_size']:2d} (M<={row['m_cap']}) | "
            f"BlockFlat={bf['t_step_ms']:.2f}ms (MFU {bf['mfu_pct']:.1f}%) | "
            f"BlockHier={bh['t_step_ms']:.2f}ms (MFU {bh['mfu_pct']:.1f}%) | "
            f"PP-BF16={pb['t_step_ms']:.2f}ms (MFU {pb['mfu_pct']:.1f}%, exp {pb['exposed_comm_pct']:.1f}%) | "
            f"PP-FP8={pf['t_step_ms']:.2f}ms (MFU {pf['mfu_pct']:.1f}%) | "
            f"PP-Opt={po['t_step_ms']:.2f}ms (MFU {po['mfu_pct']:.1f}%, {row['speedup_full_vs_block_flat']:.2f}x vs Flat)"
        )

    print("\n7) Straggler Tail Amplification across EP in {8, 16, 32, 64} (Zipf=1.0):")
    for row in res["straggler_ep_sweep"]:
        print(
            f"    EP={row['ep_size']:2d} | raw_gpu_imb={row['raw_gpu_imbalance']:.2f}x "
            f"-> eplb64={row['eplb64_gpu_imbalance']:.2f}x | "
            f"ideal={row['ideal_step_ms']:.2f}ms ({row['ideal_mfu_pct']:.1f}% MFU) "
            f"-> skew={row['skew_step_ms']:.2f}ms ({row['skew_mfu_pct']:.1f}% MFU, {row['straggler_slowdown']:.2f}x slower) "
            f"-> eplb64={row['eplb64_step_ms']:.2f}ms ({row['eplb64_mfu_pct']:.1f}% MFU, {row['eplb64_recovery_speedup']:.2f}x recov)"
        )

    fp = res["fp8_precision"]
    print("\n8) FP8 Dispatch vs Combine Precision (rel L2 vs FP32):")
    print(
        f"    BF16+BF16={fp['bf16_disp_bf16_comb_rel_l2']:.5f} | "
        f"FP8-Disp+BF16-Comb={fp['fp8_disp_bf16_comb_rel_l2']:.5f} | "
        f"FP8-Disp+FP8-Comb={fp['fp8_disp_fp8_comb_rel_l2']:.5f}"
    )


if __name__ == "__main__":
    res = run_all_benchmarks()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print_summary(res)
