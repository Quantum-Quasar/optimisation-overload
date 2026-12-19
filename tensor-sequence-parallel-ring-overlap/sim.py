"""Deterministic simulator for Micro-Tiled Tensor+Sequence Parallel Ring Overlap (`TileOverlap-TPSP`).

Compares:
1. Monolithic Megatron TP-SP (`S = 1`, serialized AllGather -> GEMM and GEMM -> ReduceScatter)
2. Naive Over-Chunked TP (`S = 64` fixed micro-tiles, ignoring launch/barrier & small-M walls)
3. `TileOverlap-TPSP` (exact optimal micro-tile count `S*` pipelining NVLink ring collectives
   with GEMM chunks across 2 asynchronous streams)

Covers TP in {2, 4, 8}, hidden sizes H in {4096, 8192, 16384}, and sequence lengths
L in {4096, 16384, 65536}, anchored to H100 SXM NVLink 4.0 hardware parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class HardwareProfile:
    """GPU + interconnect performance profile (defaults: H100 SXM NVLink 4.0)."""

    name: str = "H100-SXM-NVLink4"
    nvlink_bw_gbps: float = 400.0        # Effective ring AllGather/ReduceScatter BW per GPU (GB/s)
    gemm_tflops: float = 750.0           # Effective BF16 Tensor Core GEMM throughput (TFLOP/s)
    mono_coll_launch_us: float = 12.0    # Monolithic NCCL collective launch + barrier latency (us)
    mono_gemm_launch_us: float = 5.0     # Monolithic cuBLAS GEMM launch latency (us)
    tile_comm_overhead_us: float = 6.0   # Per-tile persistent NVLink ring step sync/launch (us)
    tile_gemm_overhead_us: float = 4.0   # Per-tile GEMM kernel launch/epilogue latency (us)
    bytes_per_elem: int = 2              # BF16 = 2 bytes
    ffn_mult: int = 4                    # Standard Transformer MLP expansion 4H
    min_efficient_tokens: int = 64       # Below this tile M, Tensor Core occupancy degrades


H100_NVLINK4 = HardwareProfile()
PCIE5_PROFILE = HardwareProfile(
    name="H100-PCIe5-50GBs",
    nvlink_bw_gbps=50.0,
    gemm_tflops=750.0,
    mono_coll_launch_us=25.0,
    mono_gemm_launch_us=5.0,
    tile_comm_overhead_us=14.0,
    tile_gemm_overhead_us=4.0,
)


@dataclass(frozen=True)
class LayerWork:
    """Exact compute, communication, and activation memory quantities for one TP-SP linear stage."""

    L: int
    H: int
    TP: int
    act_bytes_total: int           # Full [L, H] BF16 activation tensor bytes
    act_bytes_sp_per_gpu: int      # Sequence-sharded [L/TP, H] bytes per GPU (exact 1/TP)
    ring_comm_bytes_per_gpu: float # ((TP - 1) / TP) * act_bytes_total
    gemm_flops_per_gpu: float      # 2 * L * H * (4H / TP)
    comm_bw_us: float              # Pure NVLink bandwidth time (us)
    gemm_fl_us: float              # Pure Tensor Core compute time (us)
    ridge_h_min: float             # Minimum H for zero-waste compute-bound comm hiding


@dataclass(frozen=True)
class ScheduleMetrics:
    """Timing, overlap efficiency, and memory metrics for one scheduling strategy."""

    strategy: str
    L: int
    H: int
    TP: int
    S: int
    stage_us: float                # Single stage (AllGather+GEMM) latency in us
    mlp_block_us: float            # Full MLP block (ColParallel AG+GEMM + RowParallel GEMM+RS) in us
    monolithic_block_us: float     # Reference monolithic MLP block latency in us
    speedup_vs_mono: float         # monolithic_block_us / mlp_block_us
    comm_hidden_pct: float         # Fraction of pure ring comm time hidden by overlap (%)
    act_mem_sp_mb: float           # Persistent SP activation memory per GPU (MB)
    act_mem_no_sp_mb: float        # Replicated non-SP activation memory per GPU (MB)
    ag_workspace_mb: float         # Transient AllGather staging buffer per GPU (MB)
    compute_bound_hidden: bool     # Whether per-tile comm <= per-tile gemm (zero steady-state bubble)
    analytical_parity_err_us: float


def compute_layer_work(L: int, H: int, TP: int, hw: HardwareProfile = H100_NVLINK4) -> LayerWork:
    """Compute exact bytes, FLOPs, pure bandwidth/compute times, and roofline ridge."""
    if TP < 2:
        raise ValueError(f"TP must be >= 2, got {TP}")
    if L % TP != 0:
        raise ValueError(f"Sequence length L={L} must be divisible by TP={TP}")

    act_bytes_total = L * H * hw.bytes_per_elem
    act_bytes_sp = act_bytes_total // TP
    ring_comm_bytes = act_bytes_total * ((TP - 1) / float(TP))
    gemm_flops = 2.0 * float(L) * float(H) * (float(hw.ffn_mult * H) / float(TP))

    # GB/s -> bytes/us is * 1e3; TFLOP/s -> FLOPs/us is * 1e6
    comm_bw_us = ring_comm_bytes / (hw.nvlink_bw_gbps * 1e3)
    gemm_fl_us = gemm_flops / (hw.gemm_tflops * 1e6)

    # Ridge condition: 4 * H * B_nv >= (TP - 1) * F_eff  (with F_eff in FLOP/s, B_nv in B/s)
    # Using hw.ffn_mult: ffn_mult * H >= (TP - 1) * (F_eff / B_nv)
    ai_hw = (hw.gemm_tflops * 1e12) / (hw.nvlink_bw_gbps * 1e9)
    ridge_h_min = ((TP - 1) * ai_hw) / float(hw.ffn_mult)

    return LayerWork(
        L=L,
        H=H,
        TP=TP,
        act_bytes_total=act_bytes_total,
        act_bytes_sp_per_gpu=act_bytes_sp,
        ring_comm_bytes_per_gpu=ring_comm_bytes,
        gemm_flops_per_gpu=gemm_flops,
        comm_bw_us=comm_bw_us,
        gemm_fl_us=gemm_fl_us,
        ridge_h_min=ridge_h_min,
    )


def small_m_efficiency(tile_tokens: float, min_eff_tokens: int = 64) -> float:
    """Smooth Tensor Core occupancy factor for small-M GEMM tiles.

    For tile_tokens >= 128, efficiency is ~1.0 (full Tensor Core wave occupancy).
    Below 64 tokens, wave quantization and low SM utilization inflate GEMM time.
    """
    if tile_tokens >= 128.0:
        return 1.0
    # Smoothly drops from 1.0 at 128 to ~0.73 at 64, ~0.50 at 32, ~0.29 at 16
    return float(tile_tokens) / (float(tile_tokens) + 0.55 * max(0.0, 128.0 - float(tile_tokens)))


def simulate_2stream_event_dag(
    S: int,
    tile_comm_us: float,
    tile_gemm_us: float,
    mode: str = "col_ag_gemm",
) -> float:
    """Deterministic 2-stream (NVLink Comm + Compute) event-driven DAG simulator.

    - `col_ag_gemm`: AllGather(s) -> GEMM(s) for s = 0..S-1.
    - `row_gemm_rs`: GEMM(s) -> ReduceScatter(s) for s = 0..S-1.
    Returns exact total makespan in microseconds.
    """
    if S < 1:
        raise ValueError(f"S must be >= 1, got {S}")
    stream_a = 0.0
    stream_b = 0.0
    for _ in range(S):
        if mode == "col_ag_gemm":
            stream_a += tile_comm_us
            stream_b = max(stream_b, stream_a) + tile_gemm_us
        elif mode == "row_gemm_rs":
            stream_a += tile_gemm_us
            stream_b = max(stream_b, stream_a) + tile_comm_us
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return stream_b


def closed_form_pipeline_us(S: int, tile_comm_us: float, tile_gemm_us: float) -> float:
    """Exact closed-form 2-stage pipeline makespan matching Theorem 1 in `proofs.lean`."""
    return tile_comm_us + tile_gemm_us + (S - 1) * max(tile_comm_us, tile_gemm_us)


def evaluate_stage_us(
    work: LayerWork,
    S: int,
    hw: HardwareProfile = H100_NVLINK4,
    include_small_m_penalty: bool = True,
) -> Tuple[float, float, float, float, bool]:
    """Evaluate single-stage makespan (us) for tile count `S`.

    Returns `(event_us, closed_form_us, tile_comm_us, tile_gemm_us, compute_bound)`.
    """
    if S == 1:
        tc = hw.mono_coll_launch_us + work.comm_bw_us
        tg = hw.mono_gemm_launch_us + work.gemm_fl_us
        mono = tc + tg
        return mono, mono, tc, tg, (tg >= tc)

    tile_tokens = float(work.L) / float(S)
    eff = small_m_efficiency(tile_tokens, hw.min_efficient_tokens) if include_small_m_penalty else 1.0
    tc = hw.tile_comm_overhead_us + (work.comm_bw_us / float(S))
    tg = hw.tile_gemm_overhead_us + (work.gemm_fl_us / (float(S) * eff))
    ev = simulate_2stream_event_dag(S, tc, tg, mode="col_ag_gemm")
    cf = closed_form_pipeline_us(S, tc, tg)
    return ev, cf, tc, tg, (tc <= tg)


def solve_optimal_tile_count(
    work: LayerWork,
    hw: HardwareProfile = H100_NVLINK4,
    include_small_m_penalty: bool = True,
    max_S: int = 128,
) -> Tuple[int, float]:
    """Solve for the exact optimal micro-tile count `S*` minimizing stage makespan.

    Also computes the continuous analytical estimate `S_cont = sqrt(W_hid / tau)`
    where `W_hid = min(comm_bw_us, gemm_fl_us)` and `tau` is the bottleneck per-tile overhead.
    """
    w_hid = min(work.comm_bw_us, work.gemm_fl_us)
    tau_dom = hw.tile_gemm_overhead_us if work.gemm_fl_us >= work.comm_bw_us else hw.tile_comm_overhead_us
    s_cont = math.sqrt(w_hid / max(tau_dom, 1e-9))

    # Search all valid integer tile counts S in [1, min(max_S, L // 16)]
    upper = min(max_S, max(1, work.L // 16))
    best_S = 1
    best_us = float("inf")
    for s in range(1, upper + 1):
        ev, _, _, _, _ = evaluate_stage_us(work, s, hw=hw, include_small_m_penalty=include_small_m_penalty)
        if ev < best_us:
            best_us = ev
            best_S = s
    return best_S, s_cont


def evaluate_policy(
    strategy: str,
    L: int,
    H: int,
    TP: int,
    S: int,
    hw: HardwareProfile = H100_NVLINK4,
    include_small_m_penalty: bool = True,
) -> ScheduleMetrics:
    """Evaluate one scheduling policy on a full Transformer MLP block (ColParallel + RowParallel)."""
    work = compute_layer_work(L, H, TP, hw=hw)
    mono_stage_us, _, _, _, _ = evaluate_stage_us(work, 1, hw=hw, include_small_m_penalty=False)
    mono_block_us = 2.0 * mono_stage_us

    ev_stage, cf_stage, tc, tg, comp_bound = evaluate_stage_us(
        work, S, hw=hw, include_small_m_penalty=include_small_m_penalty
    )
    # RowParallel (GEMM -> ReduceScatter) has identical symmetric volume/FLOPs to ColumnParallel
    ev_row = simulate_2stream_event_dag(S, tc, tg, mode="row_gemm_rs") if S > 1 else mono_stage_us
    block_us = ev_stage + ev_row

    # Effective exposed comm beyond pure compute + monolithic gemm launch
    pure_comp_stage = hw.mono_gemm_launch_us + work.gemm_fl_us
    exposed_comm = max(0.0, ev_stage - pure_comp_stage)
    hidden_pct = max(0.0, min(100.0, (1.0 - exposed_comm / max(work.comm_bw_us, 1e-9)) * 100.0))

    # Persistent activations in an MLP block (LN1 + LN2 + residual + dropout = 4 * [L, H])
    act_no_sp_mb = (4.0 * work.act_bytes_total) / (1024.0 ** 2)
    act_sp_mb = act_no_sp_mb / float(TP)

    # Transient AllGather workspace: full [L, H] for monolithic, 2-tile double buffer for micro-tiled
    ag_ws_bytes = work.act_bytes_total if S == 1 else (2.0 * work.act_bytes_total / float(S))
    ag_ws_mb = ag_ws_bytes / (1024.0 ** 2)

    return ScheduleMetrics(
        strategy=strategy,
        L=L,
        H=H,
        TP=TP,
        S=S,
        stage_us=ev_stage,
        mlp_block_us=block_us,
        monolithic_block_us=mono_block_us,
        speedup_vs_mono=mono_block_us / block_us,
        comm_hidden_pct=hidden_pct,
        act_mem_sp_mb=act_sp_mb,
        act_mem_no_sp_mb=act_no_sp_mb,
        ag_workspace_mb=ag_ws_mb,
        compute_bound_hidden=comp_bound,
        analytical_parity_err_us=abs(ev_stage - cf_stage),
    )


def run_benchmark_sweep(
    tp_list: Tuple[int, ...] = (2, 4, 8),
    h_list: Tuple[int, ...] = (4096, 8192, 16384),
    l_list: Tuple[int, ...] = (4096, 16384, 65536),
    naive_overchunk_S: int = 64,
    hw: HardwareProfile = H100_NVLINK4,
) -> List[Dict[str, ScheduleMetrics]]:
    """Run full deterministic sweep comparing Monolithic TP-SP, Naive Over-Chunked, and TileOverlap-TPSP."""
    rows: List[Dict[str, ScheduleMetrics]] = []
    for TP in tp_list:
        for H in h_list:
            for L in l_list:
                work = compute_layer_work(L, H, TP, hw=hw)
                s_opt, _ = solve_optimal_tile_count(work, hw=hw, include_small_m_penalty=True)
                rows.append({
                    "monolithic": evaluate_policy("monolithic_tpsp", L, H, TP, S=1, hw=hw),
                    "naive_overchunk": evaluate_policy(
                        f"naive_overchunk_S{naive_overchunk_S}", L, H, TP, S=naive_overchunk_S, hw=hw
                    ),
                    "tile_overlap": evaluate_policy("tile_overlap_tpsp", L, H, TP, S=s_opt, hw=hw),
                })
    return rows


def format_sweep_table(rows: List[Dict[str, ScheduleMetrics]]) -> str:
    header = (
        f"{'TP':>2} {'H':>5} {'L':>5} | {'Mono(us)':>9} | {'S*':>3} {'Opt(us)':>9} "
        f"{'Spd':>6} {'Hide%':>6} {'AG_WS':>6} | {'S64(us)':>9} {'S64Spd':>6}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        m = r["monolithic"]
        o = r["tile_overlap"]
        n = r["naive_overchunk"]
        lines.append(
            f"{m.TP:2d} {m.H:5d} {m.L:5d} | {m.mlp_block_us:9.1f} | {o.S:3d} {o.mlp_block_us:9.1f} "
            f"{o.speedup_vs_mono:5.2f}x {o.comm_hidden_pct:5.1f}% {o.ag_workspace_mb:5.1f}M | "
            f"{n.mlp_block_us:9.1f} {n.speedup_vs_mono:5.2f}x"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    sweep = run_benchmark_sweep()
    print(format_sweep_table(sweep))
    avg_spd = sum(r["tile_overlap"].speedup_vs_mono for r in sweep) / len(sweep)
    max_spd = max(r["tile_overlap"].speedup_vs_mono for r in sweep)
    max_hide = max(r["tile_overlap"].comm_hidden_pct for r in sweep)
    worst_s64 = min(r["naive_overchunk"].speedup_vs_mono for r in sweep)
    print(
        f"\nSummary (27 configs): mean speedup={avg_spd:.3f}x, max speedup={max_spd:.3f}x, "
        f"max comm hidden={max_hide:.1f}%, worst naive S=64 speedup={worst_s64:.3f}x"
    )
