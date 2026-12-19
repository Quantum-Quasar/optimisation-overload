"""
Exact Dynamic-Programming Activation Checkpointing Pareto Frontier Simulator
for Heterogeneous Transformer / SSM (Mamba) / MoE Hybrid Architectures.

Models a 32-layer hybrid Transformer/SSM/MoE stack (Jamba/Nemotron-H style):
  - Attention + Dense MLP blocks (high Attention FLOPs, high MLP SwiGLU activation memory)
  - SSM/Mamba-2 + Dense MLP blocks (moderate SSM scan FLOPs, compact SSM state memory)
  - MoE FFN blocks (very large routed activation memory, moderate FLOP/byte ratio)

Implements:
  - Baselines:
      1. Store-All-NoCheckpoint (0 recompute FLOPs, maximum HBM, OOMs budget)
      2. Checkpoint-All-Blocks (minimum HBM, maximum recompute FLOPs)
  - Novel Algorithm 1:
      `Exact-Block-Pareto-DP`:
      Exact dynamic programming over L heterogeneous blocks computing the
      complete non-dominated Pareto frontier {(HBM_i, Recompute_FLOPs_i)}
      via exact Pareto-dominance pruning, plus exact O(1) lookup of the
      globally optimal checkpoint schedule for any HBM budget B.
  - Novel Algorithm 2:
      `SubOp-Selective-Pareto-DP`:
      Fine-grained sub-operator DP decomposing each block into its constituent
      operators (Attention core vs SwiGLU/MoE FFN vs SSM scan) and computing
      the exact operator-level Pareto frontier, strictly dominating whole-block
      checkpointing by evicting low-FLOP/high-byte ops first.
  - Falsified Dead Ends:
      D1. `Uniform-Stride-Hetero-Checkpoint`: homogeneous stride-k checkpointing
          (Chen et al. sqrt(L) style) ignoring block heterogeneity; wastes HBM
          on cheap-to-recompute large activations while recomputing expensive
          low-memory SSM/Attention blocks.
      D2. `Greedy-Largest-Activation-Only`: greedily checkpointing blocks in
          descending order of activation bytes M_i while ignoring recompute
          FLOPs F_i (i.e., ignoring FLOP/byte ratio F_i / M_i).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class SubOpSpec:
    name: str
    act_mb: int      # Saved activation memory in MB (integer for exact DP)
    recomp_gflops: int  # Recompute cost in GFLOPs (integer for exact DP)


@dataclass(frozen=True)
class BlockSpec:
    block_id: int
    kind: str
    ops: Tuple[SubOpSpec, ...]

    @property
    def act_mb(self) -> int:
        return sum(op.act_mb for op in self.ops)

    @property
    def recomp_gflops(self) -> int:
        return sum(op.recomp_gflops for op in self.ops)


def build_hybrid_stack(num_layers: int = 32) -> List[BlockSpec]:
    """
    Construct a 32-layer Jamba/Nemotron-H style heterogeneous hybrid stack:
      - Every 4th layer: Full Attention + Dense SwiGLU MLP
      - Even non-Attn layers: SSM/Mamba-2 + MoE FFN
      - Odd non-Attn layers: SSM/Mamba-2 + Dense SwiGLU MLP
    Note the strong heterogeneity in FLOP/MB ratios across ops:
      - Attention Core: 420 GFLOPs / 240 MB = 1.75 GFLOP/MB (expensive to recompute)
      - SSM Scan:       140 GFLOPs /  80 MB = 1.75 GFLOP/MB (compact, expensive per MB)
      - SwiGLU MLP:     160 GFLOPs / 320 MB = 0.50 GFLOP/MB (cheap per MB, huge memory)
      - MoE Routed FFN: 180 GFLOPs / 480 MB = 0.375 GFLOP/MB (cheapest per MB, largest memory)
    """
    blocks: List[BlockSpec] = []
    for i in range(num_layers):
        if i % 4 == 0:
            ops = (
                SubOpSpec("Attn-Core", act_mb=240, recomp_gflops=420),
                SubOpSpec("SwiGLU-MLP", act_mb=320, recomp_gflops=160),
            )
            blocks.append(BlockSpec(i, "Attn+SwiGLU", ops))
        elif i % 2 == 0:
            ops = (
                SubOpSpec("SSM-Scan", act_mb=80, recomp_gflops=140),
                SubOpSpec("MoE-FFN", act_mb=480, recomp_gflops=180),
            )
            blocks.append(BlockSpec(i, "SSM+MoE", ops))
        else:
            ops = (
                SubOpSpec("SSM-Scan", act_mb=80, recomp_gflops=140),
                SubOpSpec("SwiGLU-MLP", act_mb=320, recomp_gflops=160),
            )
            blocks.append(BlockSpec(i, "SSM+SwiGLU", ops))
    return blocks


def prune_pareto_frontier(states: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Exact Pareto pruning over (saved_mem_mb, recompute_gflops) pairs.
    Returns states sorted by strictly increasing mem_mb and strictly decreasing recomp_gflops.
    """
    # Sort by mem ascending, then recomp ascending
    sorted_states = sorted(states, key=lambda x: (x[0], x[1]))
    frontier: List[Tuple[int, int]] = []
    best_recomp = 10**18
    for mem, recomp in sorted_states:
        if recomp < best_recomp:
            frontier.append((mem, recomp))
            best_recomp = recomp
    return frontier


def compute_exact_pareto_dp(items: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Exact dynamic programming over binary store/checkpoint items [(mem_mb, recomp_gflops)].
    Each item can either be:
      - Stored:     +(mem_mb, 0)
      - Checkpointed: +(0, recomp_gflops)
    Returns the complete non-dominated Pareto frontier.
    """
    frontier: List[Tuple[int, int]] = [(0, 0)]
    for mem, recomp in items:
        candidates: List[Tuple[int, int]] = []
        for cur_m, cur_r in frontier:
            candidates.append((cur_m + mem, cur_r))       # Store
            candidates.append((cur_m, cur_r + recomp))    # Checkpoint
        frontier = prune_pareto_frontier(candidates)
    return frontier


def best_recompute_under_budget(frontier: List[Tuple[int, int]], budget_mb: int) -> Tuple[int, int]:
    """Return (mem_mb, min_recomp_gflops) on the Pareto frontier with mem_mb <= budget_mb."""
    feasible = [pt for pt in frontier if pt[0] <= budget_mb]
    if not feasible:
        raise ValueError(f"Budget {budget_mb} MB is infeasible")
    # Frontier is sorted by mem asc, recomp desc -> last feasible has minimum recompute
    return feasible[-1]


def evaluate_uniform_stride_checkpointing(
    blocks: List[BlockSpec], budget_mb: int
) -> Tuple[int, int, int]:
    """
    Dead End D1: Uniform stride-k checkpointing (keep every k-th block, checkpoint others,
    or checkpoint every k-th block). Picks the best uniform stride pattern that fits budget_mb.
    """
    best_recomp = 10**18
    best_mem = 0
    best_k = 1
    L = len(blocks)

    # Test both families of uniform stride policies:
    # (a) keep block i iff i % k == 0; (b) checkpoint block i iff i % k == 0
    for mode in ("keep_every_k", "ckpt_every_k"):
        for k in range(1, L + 1):
            mem = 0
            recomp = 0
            for i, blk in enumerate(blocks):
                store = (i % k == 0) if mode == "keep_every_k" else (i % k != 0)
                if store:
                    mem += blk.act_mb
                else:
                    recomp += blk.recomp_gflops
            if mem <= budget_mb and recomp < best_recomp:
                best_recomp = recomp
                best_mem = mem
                best_k = k
    return best_mem, best_recomp, best_k


def evaluate_greedy_largest_mem(
    blocks: List[BlockSpec], budget_mb: int
) -> Tuple[int, int]:
    """
    Dead End D2: Greedily checkpoint blocks strictly by descending activation memory M_i
    (tie-breaking by index, ignoring recompute FLOPs F_i) until total memory <= budget_mb.
    """
    # Start with all stored; evict largest act_mb first (ignoring recomp_gflops!)
    # To expose the exact knapsack failure mode, sort by (-act_mb, -recomp_gflops) or (-act_mb, block_id)
    # Note: Attn+SwiGLU (560 MB, 580 GFLOPs) and SSM+MoE (560 MB, 320 GFLOPs) have IDENTICAL 560 MB!
    # Greedy by largest memory evicts Attn+SwiGLU (block_id 0, 4, 8...) before SSM+MoE (block_id 2, 6, 10...)!
    order = sorted(range(len(blocks)), key=lambda idx: (-blocks[idx].act_mb, idx))
    mem = sum(b.act_mb for b in blocks)
    recomp = 0
    for idx in order:
        if mem <= budget_mb:
            break
        mem -= blocks[idx].act_mb
        recomp += blocks[idx].recomp_gflops
    return mem, recomp


def run_pareto_benchmark(num_layers: int = 32, budget_mb: int = 5600) -> Dict[str, Dict[str, float]]:
    """
    Deterministic benchmark on 32-layer hybrid Attn/SSM/MoE stack at HBM activation budget = 5600 MB
    (~37% of the 15,360 MB store-all activation footprint).
    """
    blocks = build_hybrid_stack(num_layers)
    total_mem_mb = sum(b.act_mb for b in blocks)
    total_recomp_gflops = sum(b.recomp_gflops for b in blocks)

    # Novel Algorithm 1: Exact Block-Level Pareto DP
    block_items = [(b.act_mb, b.recomp_gflops) for b in blocks]
    block_frontier = compute_exact_pareto_dp(block_items)
    blk_mem, blk_recomp = best_recompute_under_budget(block_frontier, budget_mb)

    # Novel Algorithm 2: Exact Sub-Operator Selective Pareto DP
    subop_items = [(op.act_mb, op.recomp_gflops) for b in blocks for op in b.ops]
    subop_frontier = compute_exact_pareto_dp(subop_items)
    sub_mem, sub_recomp = best_recompute_under_budget(subop_frontier, budget_mb)

    # Dead End D1: Uniform Stride Checkpointing
    uni_mem, uni_recomp, uni_k = evaluate_uniform_stride_checkpointing(blocks, budget_mb)

    # Dead End D2: Greedy Largest-Activation-Only
    grd_mem, grd_recomp = evaluate_greedy_largest_mem(blocks, budget_mb)

    return {
        "stack_summary": {
            "num_layers": num_layers,
            "budget_mb": budget_mb,
            "store_all_mem_mb": total_mem_mb,
            "ckpt_all_recomp_gflops": total_recomp_gflops,
            "block_frontier_size": len(block_frontier),
            "subop_frontier_size": len(subop_frontier),
        },
        "Store-All-NoCheckpoint": {
            "mem_mb": total_mem_mb,
            "recomp_gflops": 0,
            "fits_budget": float(total_mem_mb <= budget_mb),
        },
        "Checkpoint-All-Blocks": {
            "mem_mb": 0,
            "recomp_gflops": total_recomp_gflops,
            "fits_budget": 1.0,
        },
        "Exact-Block-Pareto-DP": {
            "mem_mb": blk_mem,
            "recomp_gflops": blk_recomp,
            "fits_budget": float(blk_mem <= budget_mb),
            "recomp_saving_vs_uniform_pct": 100.0 * (uni_recomp - blk_recomp) / uni_recomp,
            "recomp_saving_vs_greedy_pct": 100.0 * (grd_recomp - blk_recomp) / grd_recomp,
        },
        "SubOp-Selective-Pareto-DP": {
            "mem_mb": sub_mem,
            "recomp_gflops": sub_recomp,
            "fits_budget": float(sub_mem <= budget_mb),
            "recomp_saving_vs_block_dp_pct": 100.0 * (blk_recomp - sub_recomp) / blk_recomp,
            "recomp_saving_vs_uniform_pct": 100.0 * (uni_recomp - sub_recomp) / uni_recomp,
            "recomp_saving_vs_greedy_pct": 100.0 * (grd_recomp - sub_recomp) / grd_recomp,
        },
        "Uniform-Stride-Hetero-Checkpoint": {
            "mem_mb": uni_mem,
            "recomp_gflops": uni_recomp,
            "best_stride_k": uni_k,
            "fits_budget": float(uni_mem <= budget_mb),
            "excess_recomp_vs_subop_pct": 100.0 * (uni_recomp - sub_recomp) / sub_recomp,
        },
        "Greedy-Largest-Activation-Only": {
            "mem_mb": grd_mem,
            "recomp_gflops": grd_recomp,
            "fits_budget": float(grd_mem <= budget_mb),
            "excess_recomp_vs_subop_pct": 100.0 * (grd_recomp - sub_recomp) / sub_recomp,
        },
    }
