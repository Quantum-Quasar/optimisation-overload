"""Hardware specifications, Transformer layer configs, and register/SMEM spill physics.

Grounded in NVIDIA Hopper H100 SXM5 and Blackwell B200 SXM microarchitectures,
including the exact Hopper 168-register warp-group cliff (384 threads/CTA -> 256 threads/CTA)
and the 255-register ISA spill wall with unified 256 KB L1/SMEM two-tier spill eviction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GPUSpec:
    """Physical microarchitectural parameters of a datacenter GPU."""

    name: str
    num_sms: int
    bf16_tflops: float  # Dense BF16 Tensor Core peak (TFLOPS)
    hbm_bw_gb_s: float  # Sustained HBM bandwidth (GB/s)
    l2_bw_gb_s: float  # Aggregate L2 bandwidth (GB/s)
    l2_size_mb: float  # L2 cache capacity (MB)
    smem_max_kb: int  # Max configurable SMEM per SM (KB)
    l1_smem_total_kb: int  # Combined L1 + SMEM SRAM per SM (KB)
    regs_per_sm: int  # 32-bit registers per SM
    max_regs_per_thread: int  # Hardware ISA limit (255 on Hopper/Blackwell)
    warp_size: int = 32
    reg_alloc_granularity: int = 256  # Registers allocated per warp granularity
    max_warps_per_sm: int = 64
    max_ctas_per_sm: int = 32
    nvlink_bw_gb_s: float = 450.0  # Unidirectional NVLink BW (GB/s)
    nvlink_latency_us: float = 4.5  # Base NVLink collective latency (us)
    clock_ghz: float = 1.83  # Boost clock (GHz)
    tmem_kb_per_sm: int = 0  # Dedicated Tensor Memory per SM (256 KB on Blackwell)
    tmem_reg_relief: int = 0  # Equivalent register-per-thread offload via TMEM

    @property
    def tflops_per_sm(self) -> float:
        return self.bf16_tflops / self.num_sms

    @property
    def hbm_bw_per_sm_gb_s(self) -> float:
        return self.hbm_bw_gb_s / self.num_sms

    @property
    def l2_bw_per_sm_gb_s(self) -> float:
        return self.l2_bw_gb_s / self.num_sms


H100_SXM5 = GPUSpec(
    name="H100-SXM5",
    num_sms=132,
    bf16_tflops=989.0,
    hbm_bw_gb_s=3350.0,
    l2_bw_gb_s=12000.0,
    l2_size_mb=50.0,
    smem_max_kb=228,
    l1_smem_total_kb=256,
    regs_per_sm=65536,
    max_regs_per_thread=255,
    nvlink_bw_gb_s=450.0,
    nvlink_latency_us=4.5,
    clock_ghz=1.83,
    tmem_kb_per_sm=0,
    tmem_reg_relief=0,
)

B200_SXM = GPUSpec(
    name="B200-SXM",
    num_sms=148,
    bf16_tflops=2250.0,
    hbm_bw_gb_s=8000.0,
    l2_bw_gb_s=24000.0,
    l2_size_mb=126.0,
    smem_max_kb=228,
    l1_smem_total_kb=256,
    regs_per_sm=65536,
    max_regs_per_thread=255,
    nvlink_bw_gb_s=900.0,
    nvlink_latency_us=3.5,
    clock_ghz=1.85,
    tmem_kb_per_sm=256,
    tmem_reg_relief=56,  # Blackwell TMEM holds MMA accumulators, offloading ~56 regs/thread
)


@dataclass(frozen=True)
class ModelConfig:
    """Transformer layer dimensions (GQA + SwiGLU)."""

    name: str
    d_model: int
    d_ff: int
    n_heads_q: int
    n_heads_kv: int
    head_dim: int
    tp_size: int = 1
    dtype_bytes: int = 2  # BF16

    @property
    def d_qkv_local(self) -> int:
        return ((self.n_heads_q + 2 * self.n_heads_kv) * self.head_dim) // self.tp_size

    @property
    def d_q_local(self) -> int:
        return (self.n_heads_q * self.head_dim) // self.tp_size

    @property
    def d_ff_local(self) -> int:
        return self.d_ff // self.tp_size

    @property
    def n_heads_q_local(self) -> int:
        return self.n_heads_q // self.tp_size

    @property
    def n_heads_kv_local(self) -> int:
        return max(1, self.n_heads_kv // self.tp_size)


LLAMA3_8B_TP1 = ModelConfig(
    name="Llama-3-8B (TP=1)",
    d_model=4096,
    d_ff=14336,
    n_heads_q=32,
    n_heads_kv=8,
    head_dim=128,
    tp_size=1,
)

LLAMA3_70B_TP8 = ModelConfig(
    name="Llama-3-70B (TP=8)",
    d_model=8192,
    d_ff=28672,
    n_heads_q=64,
    n_heads_kv=8,
    head_dim=128,
    tp_size=8,
)


@dataclass(frozen=True)
class OccupancyAndSpillMetrics:
    """Detailed SM occupancy, register spill, and slowdown breakdown."""

    regs_demand: int
    regs_allocated: int
    regs_spilled: int
    smem_kb: float
    residual_l1_kb: float
    active_ctas_per_sm: int
    active_warps_per_sm: int
    occupancy: float
    spill_footprint_kb_per_sm: float
    spill_l1_hit_rate: float
    compute_efficiency: float  # Effective fraction of Tensor Core peak [0, 1]
    bw_efficiency: float  # Effective fraction of HBM BW [0, 1]
    spill_bw_overhead_gb_s_per_sm: float  # Extra local-mem HBM/L2 traffic per SM
    effective_slowdown: float  # Combined multiplier >= 1.0 on tile execution time


def compute_occupancy_and_spill(
    gpu: GPUSpec,
    regs_demand: int,
    smem_kb: float,
    threads_per_cta: int = 384,
    max_rreg_cap: Optional[int] = None,
    spill_access_intensity: float = 0.45,
) -> OccupancyAndSpillMetrics:
    """Compute exact Hopper/Blackwell SM occupancy and two-tier register-spill penalty.

    Uses Hopper/Blackwell warp-specialized WGMMA CTA sizing (default 384 threads = 12 warps =
    3 warp-groups: 1 TMA producer + 2 WGMMA consumers).

    Key physical cliffs captured:
    1. 168-register warp-group cliff: 12 warps * ceil(168*32/256)*256 = 64,512 <= 65,536 regs.
       Above 168 regs/thread, 12 warps cannot fit in 65,536 registers without spilling or
       dropping a warp-group (384 -> 256 threads = 8 warps), cutting WGMMA/HBM concurrency.
    2. 255-register ISA spill wall: Above 255 regs/thread, hardware forces local-memory spills
       (`LDL`/`STL`).
    3. Unified 256 KB L1/SMEM eviction cliff: High SMEM usage (196-228 KB) shrinks residual L1
       to 28-60 KB; once active-thread spill footprint exceeds usable L1, spills thrash into
       L2 and HBM, causing sharp nonlinear latency and bandwidth collapse.
    4. Blackwell TMEM relief: B200 offloads ~56 accumulator regs/thread to 256 KB TMEM,
       shifting both the 168-reg and 255-reg cliffs rightward.
    """
    reg_cap = gpu.max_regs_per_thread if max_rreg_cap is None else min(gpu.max_regs_per_thread, max_rreg_cap)

    # Blackwell TMEM relieves MMA accumulator register pressure (for compute kernels > 96 regs)
    eff_demand = max(32, regs_demand - (gpu.tmem_reg_relief if regs_demand > 96 else 0))

    regs_allocated = min(eff_demand, reg_cap)
    regs_spilled = max(0, eff_demand - reg_cap)

    # Hardware warp-level register allocation (256-register granularity per warp)
    regs_per_warp = math.ceil((regs_allocated * gpu.warp_size) / gpu.reg_alloc_granularity) * gpu.reg_alloc_granularity
    max_warps_reg = gpu.regs_per_sm // regs_per_warp

    # Adaptive warp-group sizing: if requested threads_per_cta (e.g. 384 = 12 warps)
    # cannot fit in register file, kernel drops to 256 threads (8 warps) or 128 threads (4 warps)
    req_warps_cta = max(1, threads_per_cta // gpu.warp_size)
    if max_warps_reg >= req_warps_cta:
        warps_per_cta = req_warps_cta
    elif max_warps_reg >= 8:
        warps_per_cta = 8
    else:
        warps_per_cta = max(4, (max_warps_reg // 4) * 4)

    ctas_by_reg = max(1, max_warps_reg // warps_per_cta)

    if smem_kb <= 0:
        ctas_by_smem = gpu.max_ctas_per_sm
    elif smem_kb > gpu.smem_max_kb:
        ctas_by_smem = 1
    else:
        ctas_by_smem = max(1, int(gpu.smem_max_kb // smem_kb))

    ctas_by_warps = max(1, gpu.max_warps_per_sm // warps_per_cta)
    active_ctas = max(1, min(ctas_by_reg, ctas_by_smem, ctas_by_warps, gpu.max_ctas_per_sm))
    active_warps = min(gpu.max_warps_per_sm, active_ctas * warps_per_cta)
    occupancy = active_warps / gpu.max_warps_per_sm

    # Residual L1 cache from unified 256 KB L1/SMEM
    residual_l1_kb = max(16.0, float(gpu.l1_smem_total_kb) - min(float(gpu.smem_max_kb), smem_kb))

    active_threads = active_warps * gpu.warp_size
    spill_footprint_kb = (active_threads * regs_spilled * 4.0) / 1024.0
    smem_overflow_kb = max(0.0, smem_kb - gpu.smem_max_kb)

    # Two-tier L1 hit rate for register spills
    if regs_spilled == 0:
        spill_l1_hit_rate = 1.0
    else:
        usable_l1 = max(8.0, 0.45 * residual_l1_kb)
        ratio = spill_footprint_kb / usable_l1
        if ratio <= 0.75:
            spill_l1_hit_rate = 0.95 - 0.06 * ratio
        else:
            spill_l1_hit_rate = max(0.06, 0.90 * math.exp(-1.75 * (ratio - 0.75)))

    # Warp-specialized Hopper/Blackwell efficiency curve (active_warps out of 64):
    # - >= 16 warps (25% occ, e.g. 2x256 or 2x384): full latency hiding (~0.95)
    # - 12 warps (18.75% occ, 1x384 = 3 warp-groups): near-peak WGMMA (~0.91)
    # - 8 warps (12.5% occ, 1x256 = 2 warp-groups): loses 1 consumer WG (~0.74)
    # - <= 4 warps (6.25% occ): severe pipeline stall (~0.50)
    if active_warps >= 16:
        compute_eff = 0.95
        bw_eff = 0.94
    elif active_warps >= 12:
        compute_eff = 0.91
        bw_eff = 0.89
    elif active_warps >= 8:
        compute_eff = 0.74
        bw_eff = 0.72
    else:
        compute_eff = 0.50
        bw_eff = 0.46

    # Register-file bank conflicts and dual-issue loss when regs_allocated > 168
    if regs_allocated > 168:
        reg_bank_loss = 1.0 - 0.0022 * (regs_allocated - 168)
        compute_eff *= reg_bank_loss
        bw_eff *= reg_bank_loss

    # High SMEM contention (> 180 KB) cuts L1 prefetching & double-buffering headroom
    if smem_kb > 180.0:
        smem_loss = 1.0 - 0.0032 * (min(smem_kb, 228.0) - 180.0)
        compute_eff *= smem_loss
        bw_eff *= smem_loss

    # Spill slowdown (Tier 1 L1 LSU contention + Tier 2 L2/HBM miss cliff)
    spill_lsu_penalty = 0.0
    spill_bw_overhead = 0.0
    if regs_spilled > 0:
        spill_frac = regs_spilled / max(1.0, float(reg_cap))
        # Tier 1: LDL/STL instructions + LSU scoreboard stalls
        spill_lsu_penalty = spill_access_intensity * (1.2 * spill_frac + 2.4 * (spill_frac ** 1.3))
        # Tier 2: L1 eviction -> L2/HBM traffic & long-latency stalls
        miss_rate = 1.0 - spill_l1_hit_rate
        spill_bw_overhead = (
            gpu.hbm_bw_per_sm_gb_s * spill_access_intensity * miss_rate * (3.0 * spill_frac + 4.5 * (spill_frac ** 1.4))
        )
        spill_lsu_penalty += miss_rate * (4.0 * spill_frac + 7.5 * (spill_frac ** 1.5))

    if smem_overflow_kb > 0:
        spill_lsu_penalty += 0.04 * smem_overflow_kb
        spill_bw_overhead += 0.35 * smem_overflow_kb

    base_eff = 0.5 * (compute_eff / 0.95) + 0.5 * (bw_eff / 0.94)
    effective_slowdown = (1.0 / max(0.15, base_eff)) * (1.0 + spill_lsu_penalty)

    return OccupancyAndSpillMetrics(
        regs_demand=regs_demand,
        regs_allocated=regs_allocated,
        regs_spilled=regs_spilled,
        smem_kb=smem_kb,
        residual_l1_kb=residual_l1_kb,
        active_ctas_per_sm=active_ctas,
        active_warps_per_sm=active_warps,
        occupancy=occupancy,
        spill_footprint_kb_per_sm=spill_footprint_kb,
        spill_l1_hit_rate=spill_l1_hit_rate,
        compute_efficiency=compute_eff,
        bw_efficiency=bw_eff,
        spill_bw_overhead_gb_s_per_sm=spill_bw_overhead,
        effective_slowdown=effective_slowdown,
    )
