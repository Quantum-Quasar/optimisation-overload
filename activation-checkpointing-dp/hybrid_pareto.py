"""Hybrid Exact Selective-Recompute + Async CPU Offload Pareto Solver and Sweep Runner.

Combines 3-way per-operator decisions (KEEP / RECOMPUTE / OFFLOAD) via exact intra-layer DP
with NumPy-vectorized multi-layer HBM-constrained DP verified directly by the 3-stream
discrete-event simulator (`offload_sim.simulate_async_offload`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dp_solver import (
    compute_layer_bwd_time_s,
    compute_layer_fwd_time_s,
    pareto_step_numpy,
    solve_full_layer_checkpoint,
    solve_multi_layer_dp,
    solve_no_checkpoint,
    solve_sqrt_n_checkpoint,
)
from hardware import B200_192GB_NVLINK_C2C, H100_80GB_PCIE5, HardwareSpec
from model_graph import LLAMA_7B, LLAMA_70B, TransformerGraph, build_transformer_graph
from offload_sim import (
    LayerOffloadPlan,
    OffloadSimResult,
    make_full_offload_plans,
    simulate_async_offload,
    simulate_sync_offload,
    zero_stall_offload_bytes_per_layer,
)


@dataclass(frozen=True)
class HybridLayerPolicy:
    """Single-layer 3-way policy (KEEP / RECOMPUTE / OFFLOAD per operator)."""

    keep_bytes: int
    offload_bytes: int
    active_peak_bytes: int
    recompute_flops: float
    recompute_time_s: float
    steady_overhead_s: float    # recomp_time + max(0, d2h - t_fwd) + max(0, h2d - (t_bwd + recomp))
    actions: tuple[int, ...]    # 0=RECOMPUTE, 1=KEEP, 2=OFFLOAD per op

    def to_offload_plan(self) -> LayerOffloadPlan:
        return LayerOffloadPlan(
            keep_bytes=self.keep_bytes,
            offload_bytes=self.offload_bytes,
            active_peak_bytes=self.active_peak_bytes,
            recompute_flops=self.recompute_flops,
            recompute_time_s=self.recompute_time_s,
        )


def solve_intra_layer_hybrid_dp(
    graph: TransformerGraph,
    hw: HardwareSpec,
) -> list[HybridLayerPolicy]:
    """Exact intra-layer 3-way DP over {RECOMPUTE, KEEP, OFFLOAD} per operator."""
    ops = graph.ops
    x_bytes = graph.layer_input_bytes
    t_fwd = compute_layer_fwd_time_s(graph, hw)
    t_bwd = compute_layer_bwd_time_s(graph, hw)
    op_times = [hw.op_time_s(op.fwd_flops, op.fwd_hbm_io_bytes) for op in ops]

    states: dict[tuple[int, int, int, int], tuple[float, float, tuple[int, ...]]] = {
        (x_bytes, 0, 0, x_bytes): (0.0, 0.0, ())
    }

    for i, op in enumerate(ops):
        m_i = op.activation_bytes
        t_i = op_times[i]
        f_i = op.fwd_flops
        next_states: dict[tuple[int, int, int, int], tuple[float, float, tuple[int, ...]]] = {}

        for (k_b, o_b, g_b, p_b), (rt, rf, acts) in states.items():
            # Action 0: RECOMPUTE
            key0 = (k_b, o_b, g_b + m_i, p_b)
            rt0 = rt + t_i
            prev0 = next_states.get(key0)
            if prev0 is None or rt0 < prev0[0]:
                next_states[key0] = (rt0, rf + f_i, acts + (0,))

            # Action 1: KEEP in HBM
            p1 = max(p_b, k_b + o_b + g_b + m_i)
            key1 = (k_b + m_i, o_b, 0, p1)
            prev1 = next_states.get(key1)
            if prev1 is None or rt < prev1[0]:
                next_states[key1] = (rt, rf, acts + (1,))

            # Action 2: OFFLOAD to CPU RAM
            p2 = max(p_b, k_b + o_b + g_b + m_i)
            key2 = (k_b, o_b + m_i, 0, p2)
            prev2 = next_states.get(key2)
            if prev2 is None or rt < prev2[0]:
                next_states[key2] = (rt, rf, acts + (2,))

        by_kg: dict[tuple[int, int], list[tuple[int, int, float, float, tuple[int, ...]]]] = {}
        for (k_b, o_b, g_b, p_b), (rt, rf, acts) in next_states.items():
            by_kg.setdefault((k_b, g_b), []).append((o_b, p_b, rt, rf, acts))

        pruned: dict[tuple[int, int, int, int], tuple[float, float, tuple[int, ...]]] = {}
        for (k_b, g_b), items in by_kg.items():
            items.sort(key=lambda x: (x[0], x[1], x[2]))
            kept: list[tuple[int, int, float, float, tuple[int, ...]]] = []
            for o_b, p_b, rt, rf, acts in items:
                dom = False
                for eo, ep, ert, _, _ in kept:
                    if ep <= p_b and ert <= rt + 1e-15:
                        dom = True
                        break
                if not dom:
                    kept.append((o_b, p_b, rt, rf, acts))
                    pruned[(k_b, o_b, g_b, p_b)] = (rt, rf, acts)
        states = pruned

    by_ko: dict[tuple[int, int, int], HybridLayerPolicy] = {}
    for (k_b, o_b, g_b, p_b), (rt, rf, acts) in states.items():
        final_peak = max(p_b, k_b + o_b + g_b)
        dma_t = hw.dma_time_s(o_b)
        d2h_stall = max(0.0, dma_t - t_fwd)
        h2d_stall = max(0.0, dma_t - (t_bwd + rt))
        steady_oh = rt + d2h_stall + h2d_stall
        pol = HybridLayerPolicy(
            keep_bytes=k_b,
            offload_bytes=o_b,
            active_peak_bytes=final_peak,
            recompute_flops=rf,
            recompute_time_s=rt,
            steady_overhead_s=steady_oh,
            actions=acts,
        )
        key = (k_b, o_b, final_peak)
        prev = by_ko.get(key)
        if prev is None or pol.steady_overhead_s < prev.steady_overhead_s:
            by_ko[key] = pol

    ordered = sorted(
        by_ko.values(),
        key=lambda p: (p.keep_bytes, p.offload_bytes, p.active_peak_bytes, p.steady_overhead_s),
    )
    pareto: list[HybridLayerPolicy] = []
    for cand in ordered:
        dom = False
        for ex in pareto:
            if (
                ex.offload_bytes <= cand.offload_bytes
                and ex.active_peak_bytes <= cand.active_peak_bytes
                and ex.steady_overhead_s <= cand.steady_overhead_s + 1e-15
            ):
                dom = True
                break
        if not dom:
            pareto.append(cand)
    return pareto


def solve_hybrid_pareto(
    graph: TransformerGraph,
    hw: HardwareSpec,
    hbm_cap_bytes: int,
    hybrid_policies: list[HybridLayerPolicy] | None = None,
) -> OffloadSimResult:
    """Multi-layer Hybrid Selective-Recompute + Async-Offload Solver under strict HBM cap.

    Uses NumPy-vectorized exact multi-layer Pareto DP over sampled staging buffer ceilings
    (always including 0, the zero-stall DMA ceiling, and full offload), verifying every
    candidate through `simulate_async_offload`.
    """
    N = graph.num_layers
    if hybrid_policies is None:
        hybrid_policies = solve_intra_layer_hybrid_dp(graph, hw)
    last_layer_policies = [p for p in hybrid_policies if p.offload_bytes == 0]

    unique_offloads = sorted({p.offload_bytes for p in hybrid_policies})
    if len(unique_offloads) > 10:
        z_ceil = zero_stall_offload_bytes_per_layer(graph, hw)
        idxs = np.linspace(0, len(unique_offloads) - 1, 8, dtype=int)
        sampled = {unique_offloads[int(i)] for i in idxs}
        sampled.add(unique_offloads[0])
        sampled.add(unique_offloads[-1])
        below_z = [o for o in unique_offloads if o <= z_ceil]
        if below_z:
            sampled.add(below_z[-1])
        unique_offloads = sorted(sampled)

    best_sim: OffloadSimResult | None = None

    for max_offload_buf in unique_offloads:
        elig_raw = [p for p in hybrid_policies if p.offload_bytes <= max_offload_buf]
        elig_raw.sort(key=lambda p: (p.keep_bytes, p.active_peak_bytes, p.steady_overhead_s))
        elig: list[HybridLayerPolicy] = []
        for cand in elig_raw:
            dom = False
            for ex in elig:
                if (
                    ex.active_peak_bytes <= cand.active_peak_bytes
                    and ex.steady_overhead_s <= cand.steady_overhead_s + 1e-15
                ):
                    dom = True
                    break
            if not dom:
                elig.append(cand)

        if not elig:
            continue

        pol_keep = np.array([p.keep_bytes for p in elig], dtype=np.int64)
        pol_req_l0 = np.array(
            [max(p.keep_bytes + p.offload_bytes, p.active_peak_bytes) for p in elig],
            dtype=np.int64,
        )
        pol_req_l = np.array(
            [max(p.keep_bytes + p.offload_bytes, p.active_peak_bytes) + max_offload_buf for p in elig],
            dtype=np.int64,
        )
        pol_cost = np.array([p.steady_overhead_s for p in elig], dtype=np.float64)

        cur_res = np.array([0], dtype=np.int64)
        cur_cost = np.array([0.0], dtype=np.float64)
        backpointers: list[tuple[np.ndarray, np.ndarray]] = []
        feasible_run = True

        for l in range(N - 1):
            req_arr = pol_req_l0 if l == 0 else pol_req_l
            nxt_res, nxt_cost, parent_idx, pol_idx = pareto_step_numpy(
                cur_res, cur_cost, pol_keep, req_arr, pol_cost, hbm_cap_bytes
            )
            if nxt_res.size == 0:
                feasible_run = False
                break
            cur_res, cur_cost = nxt_res, nxt_cost
            backpointers.append((parent_idx, pol_idx))

        if not feasible_run:
            continue

        # Final layer N-1 (no offload, only needs prefetch slot for N-2)
        lp_req = np.array(
            [max(p.keep_bytes, p.active_peak_bytes) + (max_offload_buf if N > 1 else 0) for p in last_layer_policies],
            dtype=np.int64,
        )
        lp_cost = np.array([p.recompute_time_s for p in last_layer_policies], dtype=np.float64)
        feas_last = (cur_res[:, None] + lp_req[None, :]) <= hbm_cap_bytes
        s_idx, lp_idx = np.nonzero(feas_last)
        if s_idx.size == 0:
            continue

        tot_oh = cur_cost[s_idx] + lp_cost[lp_idx]
        best_pos = int(np.argmin(tot_oh))
        cur_s = int(s_idx[best_pos])
        last_lp_idx = int(lp_idx[best_pos])

        chosen: list[HybridLayerPolicy] = [last_layer_policies[last_lp_idx]]
        for l in range(N - 2, -1, -1):
            parent_arr, pol_arr = backpointers[l]
            chosen.append(elig[int(pol_arr[cur_s])])
            cur_s = int(parent_arr[cur_s])
        chosen.reverse()

        plans = tuple(p.to_offload_plan() for p in chosen)
        sim = simulate_async_offload(
            graph, hw, plans, hbm_cap_bytes=hbm_cap_bytes, strategy="hybrid_dp_async_offload"
        )
        if sim.feasible:
            if best_sim is None or sim.total_step_time_s < best_sim.total_step_time_s:
                best_sim = sim

    if best_sim is not None:
        return best_sim

    base_time = N * (compute_layer_fwd_time_s(graph, hw) + compute_layer_bwd_time_s(graph, hw))
    return OffloadSimResult(
        strategy="hybrid_dp_async_offload",
        feasible=False,
        peak_hbm_bytes=N * graph.layer_input_bytes + graph.per_layer_activation_bytes,
        hbm_cap_bytes=hbm_cap_bytes,
        total_step_time_s=float("inf"),
        base_time_s=base_time,
        recompute_time_s=float("inf"),
        dma_stall_time_s=0.0,
        total_d2h_bytes=0,
        total_h2d_bytes=0,
        recompute_flops=float("inf"),
        base_flops=graph.total_base_flops,
        tensor_core_util_ratio=0.0,
    )


def run_benchmark_suite() -> dict:
    """Run comprehensive benchmarks across 7B/70B, L in {4K,16K,64K,128K}, H100 & B200."""
    results: dict = {}

    asymmetry = {}
    for L in (4096, 16384, 65536, 131072):
        g_flash = build_transformer_graph(LLAMA_7B, seq_len=L, attention_mode="flash")
        g_eager = build_transformer_graph(LLAMA_7B, seq_len=L, attention_mode="eager")
        flash_op = [op for op in g_flash.ops if op.name == "flash_attn"][0]
        swiglu_op = [op for op in g_flash.ops if op.name == "mlp_swiglu_act"][0]
        norm_op = [op for op in g_flash.ops if op.name == "attn_rmsnorm"][0]
        gate_op = [op for op in g_flash.ops if op.name == "mlp_gate_up"][0]
        eager_sm = [op for op in g_eager.ops if op.name == "eager_qk_softmax"][0]
        asymmetry[L] = {
            "flash_total_act_gb": g_flash.total_activation_bytes / (1024 ** 3),
            "eager_total_act_gb": g_eager.total_activation_bytes / (1024 ** 3),
            "flash_attn_flop_share_pct": 100.0 * flash_op.fwd_flops / g_flash.per_layer_fwd_flops,
            "flash_attn_byte_share_pct": 100.0 * flash_op.activation_bytes / g_flash.per_layer_activation_bytes,
            "bytes_per_flop": {
                "attn_rmsnorm": norm_op.bytes_per_flop,
                "mlp_swiglu_act": swiglu_op.bytes_per_flop,
                "mlp_gate_up": gate_op.bytes_per_flop,
                "flash_attn": flash_op.bytes_per_flop,
                "eager_qk_softmax": eager_sm.bytes_per_flop,
            },
            "swiglu_to_flash_bpf_ratio": swiglu_op.bytes_per_flop / flash_op.bytes_per_flop,
            "norm_to_flash_bpf_ratio": norm_op.bytes_per_flop / flash_op.bytes_per_flop,
        }
    results["asymmetry_7b"] = asymmetry

    sweeps = []
    configs = [
        ("7B_L4K_H100_tight10GB", LLAMA_7B, 4096, 1, H100_80GB_PCIE5, 10.0),
        ("7B_L16K_H100_15pct_over", LLAMA_7B, 16384, 1, H100_80GB_PCIE5, 58.0),
        ("7B_L16K_H100_tight40GB", LLAMA_7B, 16384, 1, H100_80GB_PCIE5, 40.0),
        ("7B_L16K_H100_tight20GB", LLAMA_7B, 16384, 1, H100_80GB_PCIE5, 20.0),
        ("7B_L64K_H100_tight50GB", LLAMA_7B, 65536, 1, H100_80GB_PCIE5, 50.0),
        ("7B_L128K_H100_tight60GB", LLAMA_7B, 131072, 1, H100_80GB_PCIE5, 60.0),
        ("7B_L64K_B200_tight120GB", LLAMA_7B, 65536, 1, B200_192GB_NVLINK_C2C, 120.0),
        ("7B_L128K_B200_tight120GB", LLAMA_7B, 131072, 1, B200_192GB_NVLINK_C2C, 120.0),
        ("70B_TP8_L64K_H100_tight50GB", LLAMA_70B, 65536, 8, H100_80GB_PCIE5, 50.0),
        ("70B_TP8_L128K_B200_tight140GB", LLAMA_70B, 131072, 8, B200_192GB_NVLINK_C2C, 140.0),
    ]
    # Cache intra-layer hybrid policies per (model, L, tp, hw)
    hyb_cache: dict[tuple, list[HybridLayerPolicy]] = {}
    for label, model, L, tp, hw, cap_gb in configs:
        g = build_transformer_graph(model, seq_len=L, tp_degree=tp, attention_mode="flash")
        cap_b = int(cap_gb * (1024 ** 3))
        ck = (model.name, L, tp, hw.name)
        if ck not in hyb_cache:
            hyb_cache[ck] = solve_intra_layer_hybrid_dp(g, hw)

        no_ck = solve_no_checkpoint(g, hw)
        full_ck = solve_full_layer_checkpoint(g, hw, hbm_cap_bytes=cap_b)
        sqrt_ck = solve_sqrt_n_checkpoint(g, hw, hbm_cap_bytes=cap_b)
        sel_dp = solve_multi_layer_dp(g, hw, hbm_cap_bytes=cap_b, objective="time")
        full_off_plans = make_full_offload_plans(g)
        sync_off = simulate_sync_offload(g, hw, full_off_plans, hbm_cap_bytes=cap_b)
        async_off = simulate_async_offload(g, hw, full_off_plans, hbm_cap_bytes=cap_b)
        hybrid = solve_hybrid_pareto(g, hw, hbm_cap_bytes=cap_b, hybrid_policies=hyb_cache[ck])

        sweeps.append({
            "label": label,
            "model": model.name,
            "seq_len": L,
            "tp": tp,
            "hw": hw.name,
            "cap_gb": cap_gb,
            "no_ckpt_gb": no_ck.peak_hbm_bytes / (1024 ** 3),
            "zero_stall_offload_pct": min(100.0, 100.0 * zero_stall_offload_bytes_per_layer(g, hw) / g.per_layer_activation_bytes),
            "full_ckpt": {
                "feasible": full_ck.feasible,
                "peak_gb": full_ck.peak_hbm_bytes / (1024 ** 3),
                "flop_oh_pct": full_ck.flop_overhead_pct,
                "time_oh_pct": full_ck.time_overhead_pct,
            },
            "sqrt_ckpt": {
                "feasible": sqrt_ck.feasible,
                "peak_gb": sqrt_ck.peak_hbm_bytes / (1024 ** 3),
                "flop_oh_pct": sqrt_ck.flop_overhead_pct,
                "time_oh_pct": sqrt_ck.time_overhead_pct,
            },
            "selective_dp": {
                "feasible": sel_dp.feasible,
                "peak_gb": sel_dp.peak_hbm_bytes / (1024 ** 3),
                "flop_oh_pct": sel_dp.flop_overhead_pct,
                "time_oh_pct": sel_dp.time_overhead_pct,
            },
            "sync_offload": {
                "feasible": sync_off.feasible,
                "peak_gb": sync_off.peak_hbm_bytes / (1024 ** 3),
                "slowdown": sync_off.slowdown_vs_base,
                "overhead_pct": sync_off.overhead_pct,
            },
            "async_full_offload": {
                "feasible": async_off.feasible,
                "peak_gb": async_off.peak_hbm_bytes / (1024 ** 3),
                "slowdown": async_off.slowdown_vs_base,
                "overhead_pct": async_off.overhead_pct,
            },
            "hybrid_dp": {
                "feasible": hybrid.feasible,
                "peak_gb": hybrid.peak_hbm_bytes / (1024 ** 3),
                "slowdown": hybrid.slowdown_vs_base,
                "overhead_pct": hybrid.overhead_pct,
                "recomp_pct": 100.0 * hybrid.recompute_time_s / hybrid.base_time_s,
                "stall_pct": 100.0 * hybrid.dma_stall_time_s / hybrid.base_time_s,
            },
        })
    results["sweeps"] = sweeps
    return results


if __name__ == "__main__":
    res = run_benchmark_suite()
    print("=== 7B Bytes-per-FLOP Asymmetry (Flash vs Eager) ===")
    for L, d in res["asymmetry_7b"].items():
        print(
            f"L={L:>6}: FlashAct={d['flash_total_act_gb']:6.1f}GB  EagerAct={d['eager_total_act_gb']:8.1f}GB  "
            f"FlashAttnShare={d['flash_attn_flop_share_pct']:5.1f}% FLOPs / {d['flash_attn_byte_share_pct']:4.1f}% Bytes  "
            f"Norm/Flash B/FLOP={d['norm_to_flash_bpf_ratio']:,.0f}x"
        )
    print("\n=== HBM Cap Sweeps (Overhead % vs Zero-Checkpointing Base Step Time) ===")
    for s in res["sweeps"]:
        print(
            f"{s['label']:30s} (NoCkpt={s['no_ckpt_gb']:5.1f}G, Cap={s['cap_gb']:5.1f}G, ZStall={s['zero_stall_offload_pct']:5.1f}%): "
            f"FullCkpt={s['full_ckpt']['time_oh_pct']:+5.1f}% ({'OK' if s['full_ckpt']['feasible'] else 'OOM'}) | "
            f"SelDP={s['selective_dp']['time_oh_pct']:+5.1f}% ({'OK' if s['selective_dp']['feasible'] else 'OOM'}) | "
            f"SyncOff={s['sync_offload']['slowdown']:.2f}x | "
            f"AsyncOff={s['async_full_offload']['slowdown']:.2f}x ({'OK' if s['async_full_offload']['feasible'] else 'OOM'}) | "
            f"HybridDP={s['hybrid_dp']['overhead_pct']:+5.1f}% (recomp={s['hybrid_dp']['recomp_pct']:.1f}%, stall={s['hybrid_dp']['stall_pct']:.1f}%, {'OK' if s['hybrid_dp']['feasible'] else 'OOM'})"
        )
