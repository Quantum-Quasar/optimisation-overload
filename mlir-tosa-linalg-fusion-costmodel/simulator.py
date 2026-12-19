"""
Analytical Roofline + Memory-Reuse Cost Model for MLIR Linalg/TOSA Multi-Op Loop Fusion.

Compares:
  - Novel Algorithm 1: Roofline-RegPressure-DAG-CostModel (analytical latency + spill predictor)
  - Novel Algorithm 2: Pareto-Bounded-DP-Fusion-Partitioner (DP fusion boundary optimizer)
  - Dead End D1: Unfused-Op-By-Op-MLIR (materializes every intermediate to HBM)
  - Dead End D2: Greedy-Maximal-Fusion (blindly fuses chains, causing >255 reg spills)
  - Dead End D3: Traffic-Only-Fusion-Heuristic (minimizes HBM bytes, ignores reg/occupancy)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class HardwareSpec:
    peak_gflops: float = 67_000.0  # H100 FP32 vector/elementwise GFLOP/s
    hbm_bw_gbps: float = 3_350.0  # H100 HBM3 GB/s
    max_regs_per_thread: int = 255
    regs_per_sm: int = 65_536
    max_warps_per_sm: int = 64
    smem_per_sm_bytes: int = 228 * 1024
    launch_overhead_us: float = 3.5
    spill_bytes_per_reg_per_elem: float = 8.0  # 4B store + 4B reload per spilled reg


@dataclass(frozen=True)
class MlirOp:
    name: str
    flops: float
    in_bytes: float
    out_bytes: float
    regs_required: int
    smem_bytes: int = 0
    num_elements: int = 4 * 1024 * 1024  # 4M elements default


@dataclass(frozen=True)
class FusionEvalResult:
    method: str
    total_latency_us: float
    hbm_bytes_gb: float
    max_regs_per_thread: int
    spill_groups: int
    num_kernels: int
    speedup_vs_unfused: float
    regression_vs_unfused: bool


def warp_occupancy(regs_per_thread: int, hw: HardwareSpec) -> float:
    """Compute achievable SM warp occupancy given per-thread register count."""
    if regs_per_thread <= 0:
        return 1.0
    if regs_per_thread > hw.max_regs_per_thread:
        # Register spilling forces minimum-occupancy fallback (8 warps / 64 = 0.125)
        return 0.125
    # Register allocation granularity: 32 threads/warp, rounded to 256 regs per warp
    regs_per_warp = math.ceil((regs_per_thread * 32) / 256) * 256
    active_warps = min(hw.max_warps_per_sm, hw.regs_per_sm // regs_per_warp)
    return max(0.125, active_warps / hw.max_warps_per_sm)


def fused_group_regs(ops: List[MlirOp]) -> int:
    """
    Live-range register footprint when fusing a contiguous chain of MLIR ops.
    First op establishes base live state; each additional fused op adds live
    accumulators/constants with 0.85x register reuse factor.
    """
    if not ops:
        return 0
    total = float(ops[0].regs_required)
    for op in ops[1:]:
        total += 0.85 * op.regs_required
    return int(math.ceil(total))


def fused_group_smem(ops: List[MlirOp]) -> int:
    return sum(op.smem_bytes for op in ops)


def roofline_regpressure_cost_us(ops: List[MlirOp], hw: HardwareSpec) -> Tuple[float, float, int, bool]:
    """
    Novel Algorithm 1: Roofline-RegPressure-DAG-CostModel.

    Returns (latency_us, total_hbm_bytes, live_regs, has_spill).
    Accurately models:
      - Eliminated intermediate HBM read+write bytes inside the fused group
      - Warp occupancy scaling as a function of live register count
      - Local-memory spill traffic when live_regs > 255 or smem > 228 KB
    """
    if not ops:
        return 0.0, 0.0, 0, False

    total_flops = sum(op.flops for op in ops)
    # External HBM traffic: first op's inputs + last op's output + external residual inputs (15% of inner ops)
    hbm_bytes = ops[0].in_bytes + ops[-1].out_bytes
    for op in ops[1:]:
        # Side inputs (e.g. bias/residual) still read from HBM, while producer->consumer tensor stays in regs
        hbm_bytes += 0.20 * op.in_bytes

    live_regs = fused_group_regs(ops)
    smem = fused_group_smem(ops)
    occ = warp_occupancy(live_regs, hw)

    spilled_regs = max(0, live_regs - hw.max_regs_per_thread)
    has_spill = spilled_regs > 0 or smem > hw.smem_per_sm_bytes

    # Spill traffic hits L2/HBM at reduced effective bandwidth (0.35x HBM due to non-coalesced local mem)
    spill_bytes = 0.0
    if spilled_regs > 0:
        avg_elems = max(op.num_elements for op in ops)
        spill_bytes = spilled_regs * hw.spill_bytes_per_reg_per_elem * avg_elems
    if smem > hw.smem_per_sm_bytes:
        spill_bytes += float(smem - hw.smem_per_sm_bytes) * 512.0

    # Effective throughput degrades with low occupancy (latency hiding drops below 50% occ)
    occ_eff = min(1.0, occ / 0.50)
    eff_bw_gbps = hw.hbm_bw_gbps * (0.45 + 0.55 * occ_eff)
    eff_gflops = hw.peak_gflops * (0.40 + 0.60 * occ_eff)

    t_mem_us = (hbm_bytes / (eff_bw_gbps * 1e9)) * 1e6
    t_spill_us = (spill_bytes / (hw.hbm_bw_gbps * 0.35 * 1e9)) * 1e6
    t_comp_us = (total_flops / (eff_gflops * 1e9)) * 1e6

    latency_us = hw.launch_overhead_us + max(t_mem_us, t_comp_us) + t_spill_us
    return latency_us, hbm_bytes + spill_bytes, live_regs, has_spill


def traffic_only_group_bytes(ops: List[MlirOp]) -> float:
    """Naive cost model that only counts tensor HBM bytes and ignores register spills."""
    if not ops:
        return 0.0
    b = ops[0].in_bytes + ops[-1].out_bytes
    for op in ops[1:]:
        b += 0.20 * op.in_bytes
    return b


def pareto_dp_fusion_partition(
    ops: List[MlirOp],
    hw: HardwareSpec,
) -> List[List[MlirOp]]:
    """
    Novel Algorithm 2: Pareto-Bounded-DP-Fusion-Partitioner.

    Uses exact O(N^2) dynamic programming over the topological MLIR Linalg/TOSA chain
    using Roofline-RegPressure-DAG-CostModel, strictly prohibiting register-spill groups
    when non-spilling partitions exist and guaranteeing latency <= unfused baseline.
    """
    n = len(ops)
    dp = [float("inf")] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0.0

    for j in range(1, n + 1):
        for i in range(j):
            group = ops[i:j]
            cost, _, live_regs, has_spill = roofline_regpressure_cost_us(group, hw)
            # Hard guardrail against register-spill regressions when len(group) > 1
            if len(group) > 1 and has_spill:
                continue
            if dp[i] + cost < dp[j]:
                dp[j] = dp[i] + cost
                prev[j] = i

    groups: List[List[MlirOp]] = []
    cur = n
    while cur > 0:
        p = prev[cur]
        groups.append(ops[p:cur])
        cur = p
    groups.reverse()
    return groups


def evaluate_partition(
    method: str,
    groups: List[List[MlirOp]],
    hw: HardwareSpec,
    unfused_latency_us: float,
) -> FusionEvalResult:
    tot_lat = 0.0
    tot_bytes = 0.0
    max_regs = 0
    spill_groups = 0
    for g in groups:
        lat, b, regs, has_spill = roofline_regpressure_cost_us(g, hw)
        tot_lat += lat
        tot_bytes += b
        max_regs = max(max_regs, regs)
        if has_spill:
            spill_groups += 1
    return FusionEvalResult(
        method=method,
        total_latency_us=tot_lat,
        hbm_bytes_gb=tot_bytes / 1e9,
        max_regs_per_thread=max_regs,
        spill_groups=spill_groups,
        num_kernels=len(groups),
        speedup_vs_unfused=unfused_latency_us / max(tot_lat, 1e-9),
        regression_vs_unfused=tot_lat > unfused_latency_us + 1e-9,
    )


def build_mlir_workloads() -> Dict[str, List[MlirOp]]:
    """Representative TOSA/Linalg multi-op workloads with varying register pressure."""
    mb32 = 32 * 1024 * 1024  # 32 MB tensor (4M FP32 or 16M BF16)
    return {
        "Transformer-Heavy-Epilogue": [
            MlirOp("linalg.matmul_epilogue_bias", 0.32e9, mb32, mb32, regs_required=84),
            MlirOp("tosa.gelu_tanh", 0.16e9, mb32, mb32, regs_required=44),
            MlirOp("linalg.residual_add", 0.04e9, mb32, mb32, regs_required=24),
            MlirOp("linalg.rmsnorm_reduce", 0.24e9, mb32, mb32, regs_required=78),
            MlirOp("tosa.scale_shift", 0.08e9, mb32, mb32, regs_required=32),
            MlirOp("linalg.swiglu_gate", 0.20e9, mb32, mb32, regs_required=68),
            MlirOp("tosa.clamp_quantize", 0.08e9, mb32, mb32, regs_required=36),
            MlirOp("linalg.residual_add_2", 0.04e9, mb32, mb32, regs_required=24),
        ],
        "Attention-Softmax-Dropout-Norm": [
            MlirOp("linalg.qk_scale_mask", 0.16e9, mb32, mb32, regs_required=64),
            MlirOp("linalg.softmax_max", 0.20e9, mb32, mb32, regs_required=72),
            MlirOp("linalg.softmax_exp_sum", 0.24e9, mb32, mb32, regs_required=76),
            MlirOp("tosa.dropout_philox", 0.12e9, mb32, mb32, regs_required=56),
            MlirOp("linalg.proj_bias_add", 0.12e9, mb32, mb32, regs_required=48),
            MlirOp("linalg.layernorm_final", 0.24e9, mb32, mb32, regs_required=80),
        ],
    }


def run_benchmark_suite() -> Dict[str, Dict[str, FusionEvalResult]]:
    hw = HardwareSpec()
    workloads = build_mlir_workloads()
    out: Dict[str, Dict[str, FusionEvalResult]] = {}

    for wname, ops in workloads.items():
        unfused_groups = [[op] for op in ops]
        unfused_lat = sum(roofline_regpressure_cost_us(g, hw)[0] for g in unfused_groups)

        # Novel Algorithm 2: Pareto-Bounded-DP-Fusion-Partitioner (uses Novel Algorithm 1)
        dp_groups = pareto_dp_fusion_partition(ops, hw)

        # Dead End D2: Greedy-Maximal-Fusion (fuse entire chain into 1 kernel)
        greedy_groups = [list(ops)]

        # Dead End D3: Traffic-Only-Fusion-Heuristic (minimizes HBM tensor bytes -> also fuses all!)
        best_traffic_groups = [list(ops)]
        best_bytes = traffic_only_group_bytes(ops)
        for split in range(1, len(ops)):
            cand = traffic_only_group_bytes(ops[:split]) + traffic_only_group_bytes(ops[split:])
            if cand < best_bytes:
                best_bytes = cand
                best_traffic_groups = [ops[:split], ops[split:]]

        out[wname] = {
            "Pareto-Bounded-DP-Fusion-Partitioner": evaluate_partition(
                "Pareto-Bounded-DP-Fusion-Partitioner", dp_groups, hw, unfused_lat
            ),
            "Unfused-Op-By-Op-MLIR": evaluate_partition(
                "Unfused-Op-By-Op-MLIR", unfused_groups, hw, unfused_lat
            ),
            "Greedy-Maximal-Fusion": evaluate_partition(
                "Greedy-Maximal-Fusion", greedy_groups, hw, unfused_lat
            ),
            "Traffic-Only-Fusion-Heuristic": evaluate_partition(
                "Traffic-Only-Fusion-Heuristic", best_traffic_groups, hw, unfused_lat
            ),
        }
    return out


if __name__ == "__main__":
    suite = run_benchmark_suite()
    for wname, res in suite.items():
        print(f"=== {wname} ===")
        for m, r in res.items():
            print(
                f"  {m:38s} | lat={r.total_latency_us:7.2f}us | speedup={r.speedup_vs_unfused:4.2f}x "
                f"| max_regs={r.max_regs_per_thread:3d} | spills={r.spill_groups} | kernels={r.num_kernels}"
            )
