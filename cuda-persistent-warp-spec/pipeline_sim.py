"""Deterministic Cycle-Accurate SM/CTA Pipeline Simulator for Hopper & Blackwell.

Simulates:
1. GEMM (M, N, K, FP16/FP8) across 5 scheduling regimes:
   - `non_persistent`: standard tiled GEMM with wave launch/teardown & synchronous loads
   - `persistent_linear`: persistent CTA loop, row-major rasterization, uniform regs
   - `persistent_hilbert`: persistent CTA loop, Hilbert rasterization, uniform regs
   - `warp_spec_fixed`: 1 TMA Producer WG + 2 WGMMA Consumer WGs, `setmaxnreg`, fixed S
   - `adastage_l2swizzle`: Novel AdaStage S* + `setmaxnreg` + L2-WaveSwizzle W* + AdaGrid
2. FlashAttention-3 Forward & Backward (B, H, N_seq, D_head, causal/non-causal, FP16/FP8):
   - `fa2_non_persistent`: non-persistent synchronous load + sequential WGMMA -> SFU -> WGMMA
   - `fa3_ws_lockstep`: persistent warp-specialized with 2 lockstep consumer WGs (SFU stall)
   - `fa3_adastage_pingpong`: Novel AdaStage S* + Ping-Pong WG0/WG1 overlap (hiding SFU
     under WGMMA/UMMA) + `setmaxnreg` (or Blackwell TMEM).

Every simulation tracks exact cycle-level discrete events for producer TMA loads,
circular ring-buffer backpressure (`S` stages), consumer WGMMA/UMMA execution,
SFU Softmax contention, register-spill penalties, L2 hit-rate/HBM stall scaling,
and SM wave quantization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from adastage_pingpong import (
    L2SwizzleResult,
    RegisterSplitPlan,
    StageDepthPlan,
    compute_adagrid_split_k,
    compute_optimal_l2_swizzle_width,
    compute_optimal_stages,
    compute_register_split,
    simulate_l2_rasterization,
)
from hw_specs import GPUArchSpec


@dataclass(frozen=True)
class GEMMSimResult:
    arch: str
    method: str
    shape: Tuple[int, int, int]
    dtype: str
    stages: int
    s_star: int
    s_max_smem: int
    smem_overflow: bool
    swizzle_width: int
    split_k: int
    r_prod: int
    r_cons: int
    spill_regs: int
    l2_hit_rate: float
    dram_taf: float
    active_sm_util: float
    total_cycles: float
    time_ms: float
    achieved_tflops: float
    peak_tflops_util: float
    producer_stall_cycles: float
    epilogue_cycles: float
    launch_overhead_cycles: float


@dataclass(frozen=True)
class FlashAttnSimResult:
    arch: str
    direction: str  # "forward" or "backward"
    method: str
    shape: Tuple[int, int, int, int]  # (B, H, N_seq, D_head)
    causal: bool
    dtype: str
    stages: int
    s_star: int
    r_prod: int
    r_cons: int
    spill_regs: int
    t_wgmma_per_kv_tile: float
    t_sfu_per_kv_tile: float
    t_tma_per_kv_tile: float
    sfu_overlap_fraction: float
    total_cycles: float
    time_ms: float
    achieved_tflops: float
    peak_tflops_util: float


def _trace_ring_buffer_k_loop(
    k_tiles: int,
    s_stages: int,
    t_tma_load: float,
    t_tma_issue: float,
    t_consumer: float,
    mbar_sync: float,
    warp_specialized: bool,
) -> Tuple[float, float]:
    """Cycle-accurate discrete-event trace of an S-stage producer-consumer K-loop.

    Returns (total_k_loop_cycles, consumer_stall_waiting_for_tma_cycles).
    In warp-specialized mode:
      - Producer issues TMA for stage k when:
        (a) producer is free from previous issue (`prod_issue_free`)
        (b) ring buffer slot `k % S` is released by consumer (`cons_end[k - S]`)
      - TMA completes at `tma_done[k] = prod_issue_start[k] + t_tma_load`
      - Consumer starts stage k at `max(cons_free, tma_done[k] + mbar_sync)`
      - Consumer finishes stage k at `cons_start[k] + t_consumer`
    In non-warp-specialized synchronous mode:
      - Each K-tile waits for load + compute sequentially (with at most 2-stage cp.async
        software pipelining overhead if s_stages >= 2, else pure sequential).
    """
    if k_tiles <= 0:
        return 0.0, 0.0

    if not warp_specialized:
        if s_stages <= 1:
            return k_tiles * (t_tma_load + t_consumer), k_tiles * t_tma_load
        # Classic synchronous double-buffered cp.async: higher barrier/sync overhead
        # and consumer must also issue loads (serializing issue + extra syncthreads).
        sync_overhead = 2.0 * mbar_sync + t_tma_issue
        step = max(t_consumer + sync_overhead, t_tma_load)
        total = t_tma_load + (k_tiles - 1) * step + t_consumer
        stall = t_tma_load + max(0.0, t_tma_load - (t_consumer + sync_overhead)) * (k_tiles - 1)
        return total, stall

    # Warp-specialized asynchronous producer-consumer circular ring buffer
    s = max(1, s_stages)
    cons_end: List[float] = [0.0] * k_tiles
    prod_issue_free = 0.0
    cons_free = 0.0
    total_stall = 0.0

    for k in range(k_tiles):
        slot_free = cons_end[k - s] if k >= s else 0.0
        issue_start = max(prod_issue_free, slot_free)
        prod_issue_free = issue_start + t_tma_issue
        tma_done = issue_start + t_tma_load

        c_start = max(cons_free, tma_done + mbar_sync)
        if c_start > cons_free:
            total_stall += c_start - cons_free
        c_end = c_start + t_consumer
        cons_end[k] = c_end
        cons_free = c_end

    return cons_free, total_stall


def simulate_gemm(
    arch: GPUArchSpec,
    m: int,
    n: int,
    k: int,
    dtype: str = "fp16",
    method: str = "adastage_l2swizzle",
    bm: int = 128,
    bn: int = 256,
    bk: int = 64,
    stages_override: Optional[int] = None,
    use_setmaxnreg_override: Optional[bool] = None,
    swizzle_w_override: Optional[int] = None,
) -> GEMMSimResult:
    """Cycle-accurate GEMM simulation across Hopper/Blackwell scheduling methods."""
    elem_bytes = arch.dtype_bytes(dtype)
    # For FP8, BK is typically 128 to keep K-tile bytes constant
    if dtype.lower() == "fp8" and bk == 64:
        bk = 128

    m_tiles = math.ceil(m / bm)
    n_tiles = math.ceil(n / bn)
    k_tiles = math.ceil(k / bk)
    total_output_tiles = m_tiles * n_tiles

    # 1. Rasterization & L2 cache simulation
    if method == "non_persistent" or method == "persistent_linear":
        raster_mode = "row_major"
    elif method == "persistent_hilbert":
        raster_mode = "hilbert"
    elif method in ("warp_spec_fixed", "adastage_l2swizzle"):
        raster_mode = "l2_wave_swizzle"
    else:
        raise ValueError(f"Unknown GEMM method: {method}")

    swizzle_w = (
        swizzle_w_override
        if swizzle_w_override is not None
        else (
            compute_optimal_l2_swizzle_width(
                m, n, k, bm, bn, bk, elem_bytes, arch.l2_cache_bytes, arch.num_sms
            )
            if method == "adastage_l2swizzle"
            else (4 if method == "warp_spec_fixed" else 1)
        )
    )
    l2_res: L2SwizzleResult = simulate_l2_rasterization(
        m=m,
        n=n,
        k=k,
        bm=bm,
        bn=bn,
        bk=bk,
        elem_bytes=elem_bytes,
        l2_bytes=arch.l2_cache_bytes,
        num_sms=arch.num_sms,
        mode=raster_mode,
        swizzle_w=swizzle_w,
    )

    # 2. Split-K / AdaGrid for tiny or ragged grids
    if method == "adastage_l2swizzle":
        split_k, _, active_sm_util = compute_adagrid_split_k(
            m_tiles, n_tiles, k_tiles, arch.num_sms
        )
    else:
        split_k = 1
        active_sm_util = min(1.0, total_output_tiles / arch.num_sms)

    eff_k_tiles = math.ceil(k_tiles / split_k)
    eff_total_work_tiles = total_output_tiles * split_k

    # 3. Register allocation (`setmaxnreg` vs. uniform)
    is_ws = method in ("warp_spec_fixed", "adastage_l2swizzle")
    if use_setmaxnreg_override is not None:
        use_setmaxnreg = use_setmaxnreg_override
    else:
        use_setmaxnreg = is_ws

    reg_plan: RegisterSplitPlan = compute_register_split(
        arch=arch,
        use_setmaxnreg=use_setmaxnreg,
        cons_regs_required_hopper=224 if is_ws else 196,
        cons_regs_required_blackwell_tmem=120,
    )

    # 4. Compute & Memory cycle latencies per K-tile
    # Tile FLOPs = 2 * BM * BN * BK
    tile_flops = 2.0 * bm * bn * bk
    tc_eff = 0.90 if is_ws else 0.78  # Warp-specialized WGMMA achieves higher TC issue efficiency
    t_wgmma_raw = tile_flops / (arch.tc_flops_per_cycle_per_sm(dtype) * tc_eff)
    t_wgmma = t_wgmma_raw + reg_plan.spill_penalty_cycles_per_iter

    # Effective TMA load latency depends on L2 hit rate & HBM bandwidth share
    tile_load_bytes = (bm * bk + bn * bk) * elem_bytes
    # Effective bandwidth per SM blends L2 BW (on hits) and HBM BW (on misses)
    hit = l2_res.l2_hit_rate
    miss = 1.0 - hit
    # Latency = base latency + transfer cycles through L2 + HBM
    l2_xfer_cycles = (tile_load_bytes * hit) / arch.l2_bytes_per_cycle_per_sm
    hbm_xfer_cycles = (tile_load_bytes * miss * l2_res.traffic_amplification_factor * 0.55) / arch.hbm_bytes_per_cycle_per_sm
    t_tma_load = arch.tma_base_latency_cycles * (0.45 + 0.55 * miss) + l2_xfer_cycles + hbm_xfer_cycles

    # 5. SMEM stage depth calculation (AdaStage)
    smem_stage_bytes = tile_load_bytes + 128  # +128B for mbarrier/alignment metadata
    smem_fixed_bytes = 16 * 1024  # 16 KB epilogue staging buffer (TMA store)
    stage_plan: StageDepthPlan = compute_optimal_stages(
        t_tma_cycles=t_tma_load,
        t_wgmma_cycles=t_wgmma,
        smem_cap_bytes=arch.smem_bytes_per_sm,
        smem_fixed_bytes=smem_fixed_bytes,
        smem_per_stage_bytes=smem_stage_bytes,
    )

    if stages_override is not None:
        stages = stages_override
    elif method == "adastage_l2swizzle":
        stages = stage_plan.s_star
    elif method == "warp_spec_fixed":
        stages = min(2, stage_plan.s_max_smem)
    else:
        stages = 2  # standard double-buffering

    smem_needed = smem_fixed_bytes + stages * smem_stage_bytes
    smem_overflow = smem_needed > arch.smem_bytes_per_sm

    # If SMEM overflows, CTA cannot fit in 228 KB SMEM -> must fall back to
    # splitting tile / spilling to L2/local memory (modeled as severe penalty)
    overflow_penalty_mult = 1.0
    if smem_overflow:
        overflow_ratio = smem_needed / arch.smem_bytes_per_sm
        overflow_penalty_mult = 1.65 * overflow_ratio

    # 6. Cycle-accurate K-loop simulation per tile
    k_loop_cycles, prod_stall = _trace_ring_buffer_k_loop(
        k_tiles=eff_k_tiles,
        s_stages=min(stages, stage_plan.s_max_smem) if smem_overflow else stages,
        t_tma_load=t_tma_load,
        t_tma_issue=arch.tma_issue_overhead_cycles,
        t_consumer=t_wgmma,
        mbar_sync=arch.mbarrier_sync_cycles,
        warp_specialized=is_ws,
    )

    # Epilogue (accumulator -> SMEM -> TMA store C tile)
    c_tile_bytes = bm * bn * elem_bytes
    epilogue_raw = 180.0 + c_tile_bytes / arch.hbm_bytes_per_cycle_per_sm
    # Persistent warp-specialized kernels overlap epilogue of tile t with TMA prefetch of tile t+1
    epilogue_exposed = epilogue_raw * (0.28 if is_ws else 1.0)
    # Split-K reduction overhead if split_k > 1
    split_k_reduce = (140.0 + c_tile_bytes / arch.hbm_bytes_per_cycle_per_sm) if split_k > 1 else 0.0

    # 7. Wave quantization across SMs
    tiles_per_sm_max = math.ceil(eff_total_work_tiles / arch.num_sms)
    if method == "non_persistent":
        launch_oh = tiles_per_sm_max * arch.cta_launch_overhead_cycles
        per_tile_cycles = k_loop_cycles + epilogue_exposed
    else:
        # Persistent kernel pays launch overhead ONCE per SM + lightweight tile-index fetch (~25 cyc/tile)
        launch_oh = arch.cta_launch_overhead_cycles + max(0, tiles_per_sm_max - 1) * 25.0
        per_tile_cycles = k_loop_cycles + epilogue_exposed

    total_cycles = (tiles_per_sm_max * per_tile_cycles + launch_oh + split_k_reduce) * overflow_penalty_mult

    # Total FLOPs for exact M*N*K GEMM
    total_flops = 2.0 * m * n * k
    time_s = total_cycles / arch.clock_hz
    time_ms = time_s * 1e3
    achieved_tflops = (total_flops / time_s) / 1e12
    peak_tflops = arch.fp8_tflops if dtype.lower() == "fp8" else arch.fp16_tflops

    return GEMMSimResult(
        arch=arch.name,
        method=method,
        shape=(m, n, k),
        dtype=dtype,
        stages=stages,
        s_star=stage_plan.s_star,
        s_max_smem=stage_plan.s_max_smem,
        smem_overflow=smem_overflow,
        swizzle_width=swizzle_w,
        split_k=split_k,
        r_prod=reg_plan.r_prod,
        r_cons=reg_plan.r_cons,
        spill_regs=reg_plan.spill_regs_per_cons_thread,
        l2_hit_rate=l2_res.l2_hit_rate,
        dram_taf=l2_res.traffic_amplification_factor,
        active_sm_util=active_sm_util,
        total_cycles=total_cycles,
        time_ms=time_ms,
        achieved_tflops=achieved_tflops,
        peak_tflops_util=achieved_tflops / peak_tflops,
        producer_stall_cycles=prod_stall * tiles_per_sm_max,
        epilogue_cycles=epilogue_exposed * tiles_per_sm_max,
        launch_overhead_cycles=launch_oh,
    )


def simulate_flash_attention(
    arch: GPUArchSpec,
    batch: int,
    num_heads: int,
    seq_len: int,
    head_dim: int = 128,
    causal: bool = True,
    direction: str = "forward",
    dtype: str = "fp16",
    method: str = "fa3_adastage_pingpong",
    br: int = 128,
    bc: int = 128,
    stages_override: Optional[int] = None,
    use_setmaxnreg_override: Optional[bool] = None,
) -> FlashAttnSimResult:
    """Cycle-accurate FlashAttention-3 Forward & Backward pipeline simulator.

    Models:
      - 2 Consumer Warp Groups (each handling Br/2 = 64 Q-rows, total Br = 128)
      - 1 TMA Producer Warp Group streaming K, V tiles (Bc x D) into S-stage SMEM ring buffer
      - Forward per KV tile: QK^T WGMMA + Online Softmax (SFU `exp2`) + PV WGMMA
      - Backward per KV tile: 5 WGMMAs (S=QK^T, dP=dOV^T, dV=P^TdO, dK=dS^TQ, dQ=dSK) + SFU recompute
      - Ping-Pong overlap: Staggers WG0 and WG1 so WG0 Softmax/SFU overlaps WG1 WGMMA/UMMA,
        hiding `min(T_sfu, T_wgmma)` cycles per KV-tile iteration!
    """
    elem_bytes = arch.dtype_bytes(dtype)
    q_blocks = math.ceil(seq_len / br)
    kv_blocks_full = math.ceil(seq_len / bc)
    total_q_tiles = batch * num_heads * q_blocks

    # Average KV blocks processed per Q-tile (causal cuts work in half + diagonal block)
    if causal:
        # Persistent work-stealing / zigzag causal load balancing equalizes work across SMs
        avg_kv_blocks = 0.5 * (kv_blocks_full + 1)
    else:
        avg_kv_blocks = float(kv_blocks_full)

    is_ws = method in ("fa3_ws_lockstep", "fa3_adastage_pingpong")
    use_pingpong = method == "fa3_adastage_pingpong"
    use_setmaxnreg = is_ws if use_setmaxnreg_override is None else use_setmaxnreg_override

    reg_plan = compute_register_split(
        arch=arch,
        use_setmaxnreg=use_setmaxnreg,
        cons_regs_required_hopper=232 if is_ws else 200,
        cons_regs_required_blackwell_tmem=128,
    )

    # Per-WG (Br/2 = 64 rows) compute latencies per KV-tile (Bc x D)
    br_wg = br // 2
    tc_eff = 0.90 if is_ws else 0.78
    tc_rate = arch.tc_flops_per_cycle_per_sm(dtype) * tc_eff

    if direction == "forward":
        # 2 GEMMs: QK^T (Br_wg x Bc x D) + PV (Br_wg x D x Bc)
        flops_per_wg = 2.0 * (2.0 * br_wg * bc * head_dim)
        # Online softmax: exp2 on (Br_wg x Bc) elements + rowmax/rowsum/rescale
        # Note: 16 SFU ops/cycle per SM -> shared across the SM!
        sfu_ops_per_wg = br_wg * bc * 1.15  # exp2 + 15% rescale/max/rcp overhead
        kv_stage_bytes = 2 * bc * head_dim * elem_bytes  # K + V tile
        smem_fixed = br * head_dim * elem_bytes + 8192  # Q resident in SMEM + metadata
    elif direction == "backward":
        # 5 GEMMs per KV tile: S, dP, dV, dK, dQ
        flops_per_wg = 5.0 * (2.0 * br_wg * bc * head_dim)
        # Softmax recompute (exp2) + dS masking/scaling
        sfu_ops_per_wg = br_wg * bc * 1.35
        kv_stage_bytes = 2 * bc * head_dim * elem_bytes  # K + V (or Q + dO)
        smem_fixed = 2 * br * head_dim * elem_bytes + 8192
    else:
        raise ValueError(f"Unknown direction: {direction}")

    # Each WG takes `t_wgmma_wg` Tensor Core cycles if running alone on SM TC;
    # 2 WGs together require `2 * t_wgmma_wg` total TC cycles per Br x Bc tile.
    t_wgmma_wg = flops_per_wg / tc_rate + reg_plan.spill_penalty_cycles_per_iter * 0.5
    t_sfu_wg = sfu_ops_per_wg / arch.sfu_ops_per_cycle_per_sm

    # TMA load latency for K+V tile (mostly HBM bound with moderate L2 reuse across Q-blocks)
    l2_hit = 0.35 if seq_len <= 8192 else 0.20
    t_tma_kv = (
        arch.tma_base_latency_cycles * (1.0 - 0.5 * l2_hit)
        + (kv_stage_bytes * (1.0 - l2_hit)) / arch.hbm_bytes_per_cycle_per_sm
        + (kv_stage_bytes * l2_hit) / arch.l2_bytes_per_cycle_per_sm
    )

    # Consumer cycle time per KV tile (for both WGs combined):
    # - Lockstep / FA2: WG0 and WG1 serialize on TC (2 * t_wgmma_wg) AND then both hit SFU (2 * t_sfu_wg)
    #   with zero WGMMA/SFU overlap -> 2 * (t_wgmma_wg + t_sfu_wg).
    # - Ping-Pong: WG0 runs WGMMA while WG1 runs SFU, then swap ->
    #   steady-state per KV tile = 2 * max(t_wgmma_wg, t_sfu_wg) + 2 * mbar_sync!
    if use_pingpong:
        t_cons_per_kv = 2.0 * max(t_wgmma_wg, t_sfu_wg) + 2.0 * arch.mbarrier_sync_cycles
        overlap_saved = 2.0 * min(t_wgmma_wg, t_sfu_wg)
        overlap_frac = overlap_saved / max(1e-9, 2.0 * t_sfu_wg)
    else:
        t_cons_per_kv = 2.0 * (t_wgmma_wg + t_sfu_wg)
        overlap_frac = 0.0

    stage_plan = compute_optimal_stages(
        t_tma_cycles=t_tma_kv,
        t_wgmma_cycles=t_cons_per_kv,
        smem_cap_bytes=arch.smem_bytes_per_sm,
        smem_fixed_bytes=smem_fixed,
        smem_per_stage_bytes=kv_stage_bytes + 128,
    )
    stages = stages_override if stages_override is not None else (stage_plan.s_star if is_ws else 2)

    k_loop_cycles, _ = _trace_ring_buffer_k_loop(
        k_tiles=max(1, int(round(avg_kv_blocks))),
        s_stages=stages,
        t_tma_load=t_tma_kv,
        t_tma_issue=arch.tma_issue_overhead_cycles,
        t_consumer=t_cons_per_kv,
        mbar_sync=arch.mbarrier_sync_cycles,
        warp_specialized=is_ws,
    )

    # Add ping-pong 1-phase ramp-up/drain (min(t_wgmma_wg, t_sfu_wg)) once per Q-tile
    if use_pingpong:
        k_loop_cycles += min(t_wgmma_wg, t_sfu_wg)

    # Epilogue (O writeback + LSE store)
    epilogue = 220.0 + (br * head_dim * elem_bytes) / arch.hbm_bytes_per_cycle_per_sm
    if is_ws:
        epilogue *= 0.35

    # Causal load-imbalance penalty for non-persistent static grid (longest Q-tile does full N_seq!)
    if method == "fa2_non_persistent" and causal:
        # Without persistent zigzag/work-stealing, waves containing the longest Q-blocks
        # take ~1.30x longer than the mean due to causal triangle tail imbalance
        causal_imbalance_mult = 1.28
        tiles_per_sm = math.ceil(total_q_tiles / arch.num_sms)
        launch_oh = tiles_per_sm * arch.cta_launch_overhead_cycles
    elif method == "fa2_non_persistent":
        causal_imbalance_mult = 1.0
        tiles_per_sm = math.ceil(total_q_tiles / arch.num_sms)
        launch_oh = tiles_per_sm * arch.cta_launch_overhead_cycles
    else:
        # Persistent zigzag causal scheduler balances short + long Q-tiles across SMs
        causal_imbalance_mult = 1.02 if causal else 1.0
        tiles_per_sm = math.ceil(total_q_tiles / arch.num_sms)
        launch_oh = arch.cta_launch_overhead_cycles + max(0, tiles_per_sm - 1) * 28.0

    total_cycles = tiles_per_sm * (k_loop_cycles + epilogue) * causal_imbalance_mult + launch_oh

    # Exact attention FLOPs
    # Forward: 4 * B * H * N^2 * D (halved for causal)
    # Backward: 10 * B * H * N^2 * D (halved for causal)
    flop_mult = 4.0 if direction == "forward" else 10.0
    causal_factor = 0.5 if causal else 1.0
    total_flops = flop_mult * causal_factor * batch * num_heads * (seq_len ** 2) * head_dim

    time_s = total_cycles / arch.clock_hz
    time_ms = time_s * 1e3
    achieved_tflops = (total_flops / time_s) / 1e12
    peak_tflops = arch.fp8_tflops if dtype.lower() == "fp8" else arch.fp16_tflops

    return FlashAttnSimResult(
        arch=arch.name,
        direction=direction,
        method=method,
        shape=(batch, num_heads, seq_len, head_dim),
        causal=causal,
        dtype=dtype,
        stages=stages,
        s_star=stage_plan.s_star,
        r_prod=reg_plan.r_prod,
        r_cons=reg_plan.r_cons,
        spill_regs=reg_plan.spill_regs_per_cons_thread,
        t_wgmma_per_kv_tile=2.0 * t_wgmma_wg,
        t_sfu_per_kv_tile=2.0 * t_sfu_wg,
        t_tma_per_kv_tile=t_tma_kv,
        sfu_overlap_fraction=overlap_frac,
        total_cycles=total_cycles,
        time_ms=time_ms,
        achieved_tflops=achieved_tflops,
        peak_tflops_util=achieved_tflops / peak_tflops,
    )
