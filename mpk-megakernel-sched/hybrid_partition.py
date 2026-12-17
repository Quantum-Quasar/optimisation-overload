"""Pathway D: Hybrid Sub-Megakernel Partitioning & Exhaustive Optimal Partition Search.

Tests whether splitting the 8-operator Transformer layer into 2-3 register-balanced
"mini-megakernels" (e.g., fusing RMSNorm+QKV+RoPE and O_Proj+AllReduce+RMSNorm+SwiGLU
separately from dynamic Attention) captures >85% of idealized MPK's speedup while
avoiding register-spill collapse and preserving dynamic ragged-batching support.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from hardware_models import (
    GPUSpec,
    H100_SXM5,
    LLAMA3_8B_TP1,
    LLAMA3_70B_TP8,
    ModelConfig,
    compute_occupancy_and_spill,
)
from sim_gpu import OP_NAMES, STANDALONE_OP_PROFILES, simulate_layer


def estimate_fused_group_resources(op_group: Tuple[int, ...]) -> Tuple[int, float]:
    """Estimate live register demand (regs/thread) and SMEM footprint (KB) for a fused op group.

    Physics of megakernel fusion pressure:
      - Standalone op (|G| == 1): uses its exact tuned standalone register & SMEM footprint.
      - Fusing homogeneous/adjacent ops (e.g., RMSNorm + GEMM + RoPE or GEMM + AllReduce + RMSNorm + SwiGLU):
        adds modest in-kernel task-queue scheduler state (+14 regs, +12 KB SMEM) plus
        small cross-op live-state union (+6 regs, +6 KB SMEM per additional distinct heavy op).
      - Fusing Attention (op 3) with GEMMs (ops 1, 4, 7) forces simultaneously keeping
        FlashAttention online-softmax/KV-tile state AND WGMMA GEMM accumulator/epilogue state
        live in the same megakernel binary (PTX/SASS register union across branches), adding
        a severe heterogeneous register pressure penalty (+48 regs, +36 KB SMEM) and pushing
        monolithic 8-op MPK into the 224-272 regs/thread, 212-228 KB SMEM spill regime.
    """
    if len(op_group) == 1:
        prof = STANDALONE_OP_PROFILES[OP_NAMES[op_group[0]]]
        return prof.regs_per_thread, prof.smem_kb

    base_regs = max(STANDALONE_OP_PROFILES[OP_NAMES[i]].regs_per_thread for i in op_group)
    base_smem = max(STANDALONE_OP_PROFILES[OP_NAMES[i]].smem_kb for i in op_group)

    has_attn = 3 in op_group
    gemm_ops = [i for i in op_group if i in (1, 4, 7)]
    has_collective = 5 in op_group

    # In-kernel persistent scheduler state (task queue pointers, barrier counters, warp role)
    sched_regs = 14
    sched_smem = 12.0

    # Additional union overhead for packing multiple heavy GEMM epilogues
    extra_gemm_regs = 8 * max(0, len(gemm_ops) - 1)
    extra_gemm_smem = 10.0 * max(0, len(gemm_ops) - 1)

    # Heterogeneous Attention + GEMM fusion penalty (online softmax + WGMMA accumulator union)
    hetero_regs = 0
    hetero_smem = 0.0
    if has_attn and len(gemm_ops) >= 1:
        hetero_regs += 44 + 14 * (len(gemm_ops) - 1)
        hetero_smem += 28.0 + 10.0 * (len(gemm_ops) - 1)

    # Collective (AllReduce) state union when fused with heavy compute
    coll_regs = 12 if (has_collective and (has_attn or len(gemm_ops) >= 2)) else 0
    coll_smem = 8.0 if (has_collective and (has_attn or len(gemm_ops) >= 2)) else 0.0

    # Lightweight elementwise ops (RMSNorm/RoPE) add minimal live registers
    elem_ops = [i for i in op_group if i in (0, 2, 6)]
    elem_regs = 4 * len(elem_ops)
    elem_smem = 4.0 * len(elem_ops)

    total_regs = base_regs + sched_regs + extra_gemm_regs + hetero_regs + coll_regs + elem_regs
    total_smem = min(228.0, base_smem + sched_smem + extra_gemm_smem + hetero_smem + coll_smem + elem_smem)
    return total_regs, total_smem


def all_contiguous_partitions(n: int = 8) -> List[List[Tuple[int, ...]]]:
    """Generate all 2^(n-1) contiguous partitions of range(n)."""
    partitions: List[List[Tuple[int, ...]]] = []
    for mask in range(1 << (n - 1)):
        groups: List[Tuple[int, ...]] = []
        start = 0
        for i in range(n - 1):
            if (mask >> i) & 1:
                groups.append(tuple(range(start, i + 1)))
                start = i + 1
        groups.append(tuple(range(start, n)))
        partitions.append(groups)
    return partitions


def evaluate_hybrid_strategies(
    gpu: GPUSpec = H100_SXM5,
    model: ModelConfig = LLAMA3_70B_TP8,
    num_tokens: int = 1,
    kv_len: int = 2048,
    is_prefill: bool = False,
    launch_overhead_us: float = 5.0,
) -> Dict[str, object]:
    """Evaluate Eager, Piecewise CG, Idealized MPK, Realistic MPK, Named Hybrids, and Optimal Partition."""
    eager = simulate_layer(
        mode="eager",
        gpu=gpu,
        model=model,
        num_tokens=num_tokens,
        kv_len=kv_len,
        is_prefill=is_prefill,
        launch_overhead_us=launch_overhead_us,
    )
    piecewise_cg = simulate_layer(
        mode="piecewise_cg",
        gpu=gpu,
        model=model,
        num_tokens=num_tokens,
        kv_len=kv_len,
        is_prefill=is_prefill,
        launch_overhead_us=launch_overhead_us,
    )
    # Idealized MPK (hypothetical zero-spill, high-occupancy 128 regs / 128 KB)
    mpk_ideal = simulate_layer(
        mode="mpk",
        gpu=gpu,
        model=model,
        num_tokens=num_tokens,
        kv_len=kv_len,
        is_prefill=is_prefill,
        launch_overhead_us=launch_overhead_us,
        mpk_regs_demand=128,
        mpk_smem_kb=128.0,
    )
    # Realistic Monolithic MPK using fused 8-op resource model
    mono_regs, mono_smem = estimate_fused_group_resources(tuple(range(8)))
    mpk_realistic = simulate_layer(
        mode="mpk",
        gpu=gpu,
        model=model,
        num_tokens=num_tokens,
        kv_len=kv_len,
        is_prefill=is_prefill,
        launch_overhead_us=launch_overhead_us,
        mpk_regs_demand=mono_regs,
        mpk_smem_kb=mono_smem,
    )

    # Named hybrid partitions
    named_partitions: Dict[str, List[Tuple[int, ...]]] = {
        "Hybrid-3 (Piecewise-Safe)": [(0, 1, 2), (3,), (4, 5, 6, 7)],
        "Hybrid-2 (Attn-Split)": [(0, 1, 2, 3), (4, 5, 6, 7)],
        "Hybrid-4 (Fine-Balanced)": [(0, 1, 2), (3,), (4, 5), (6, 7)],
    }

    ideal_gain = max(1e-6, eager.total_time_us - mpk_ideal.total_time_us)

    def summarize_partition(name: str, parts: List[Tuple[int, ...]]) -> Dict[str, object]:
        res_list = [estimate_fused_group_resources(g) for g in parts]
        sim = simulate_layer(
            mode="hybrid",
            gpu=gpu,
            model=model,
            num_tokens=num_tokens,
            kv_len=kv_len,
            is_prefill=is_prefill,
            launch_overhead_us=launch_overhead_us,
            custom_partitions=parts,
            partition_regs_smem=res_list,
        )
        max_regs = max(r for r, _ in res_list)
        max_smem = max(s for _, s in res_list)
        max_spills = max(
            compute_occupancy_and_spill(gpu, r, s, threads_per_cta=384).regs_spilled
            for r, s in res_list
        )
        gain_captured_pct = 100.0 * (eager.total_time_us - sim.total_time_us) / ideal_gain
        return {
            "name": name,
            "num_partitions": len(parts),
            "partitions": [[OP_NAMES[i] for i in g] for g in parts],
            "group_resources": [{"regs": r, "smem_kb": s} for r, s in res_list],
            "max_regs": max_regs,
            "max_smem_kb": max_smem,
            "max_regs_spilled": max_spills,
            "dynamic_attn_isolated": (3,) in parts,
            "time_us": round(sim.total_time_us, 3),
            "speedup_vs_eager": round(eager.total_time_us / sim.total_time_us, 3),
            "speedup_vs_realistic_mpk": round(mpk_realistic.total_time_us / sim.total_time_us, 3),
            "ideal_mpk_gain_captured_pct": round(gain_captured_pct, 2),
        }

    named_results = [summarize_partition(name, parts) for name, parts in named_partitions.items()]

    # Exhaustive search over all 128 contiguous partitions (unconstrained AND dynamic-Attn-isolated)
    best_overall: Optional[Dict[str, object]] = None
    best_attn_isolated: Optional[Dict[str, object]] = None
    for parts in all_contiguous_partitions(8):
        if len(parts) == 1:
            continue  # Skip monolithic MPK (already evaluated)
        s = summarize_partition("Exhaustive", parts)
        if best_overall is None or s["time_us"] < best_overall["time_us"]:
            best_overall = s
        if s["dynamic_attn_isolated"]:
            if best_attn_isolated is None or s["time_us"] < best_attn_isolated["time_us"]:
                best_attn_isolated = s

    assert best_overall is not None and best_attn_isolated is not None
    best_overall["name"] = "Optimal-Unconstrained-Partition"
    best_attn_isolated["name"] = "Optimal-DynamicAttn-Safe-Partition"

    return {
        "gpu": gpu.name,
        "model": model.name,
        "num_tokens": num_tokens,
        "kv_len": kv_len,
        "is_prefill": is_prefill,
        "baselines": {
            "eager_us": round(eager.total_time_us, 3),
            "piecewise_cg_us": round(piecewise_cg.total_time_us, 3),
            "mpk_ideal_us": round(mpk_ideal.total_time_us, 3),
            "mpk_realistic_us": round(mpk_realistic.total_time_us, 3),
            "mpk_realistic_regs": mono_regs,
            "mpk_realistic_smem_kb": mono_smem,
            "mpk_realistic_spills": mpk_realistic.spill_metrics.regs_spilled if mpk_realistic.spill_metrics else 0,
            "mpk_realistic_speedup_vs_eager": round(eager.total_time_us / mpk_realistic.total_time_us, 3),
            "mpk_ideal_speedup_vs_eager": round(eager.total_time_us / mpk_ideal.total_time_us, 3),
        },
        "named_hybrids": named_results,
        "best_overall_partition": best_overall,
        "best_dynamic_attn_safe_partition": best_attn_isolated,
    }
