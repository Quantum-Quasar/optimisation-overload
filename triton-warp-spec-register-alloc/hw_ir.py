"""Hopper SM90 & Blackwell SM100 hardware specs, SSA interference graphs, and exact evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import heapq
import math
import numpy as np


@dataclass(frozen=True)
class ArchSpec:
    """Exact GPU Streaming Multiprocessor hardware specification."""
    name: str
    total_regs_per_sm: int = 65536
    max_regs_per_thread: int = 255
    reg_granularity: int = 8
    smem_kb_per_sm: int = 228
    tmem_cols_per_sm: int = 0
    tmem_lanes: int = 128
    max_warps_per_sm: int = 64
    max_ctas_per_sm: int = 4
    tmem_valid_alloc_cols: Tuple[int, ...] = (0, 32, 64, 128, 256, 512)


HOPPER_SM90 = ArchSpec(
    name="H100-SM90",
    total_regs_per_sm=65536,
    max_regs_per_thread=255,
    reg_granularity=8,
    smem_kb_per_sm=228,
    tmem_cols_per_sm=0,
    max_warps_per_sm=64,
    max_ctas_per_sm=4,
    tmem_valid_alloc_cols=(0,),
)

BLACKWELL_SM100 = ArchSpec(
    name="B200-SM100",
    total_regs_per_sm=65536,
    max_regs_per_thread=255,
    reg_granularity=8,
    smem_kb_per_sm=228,
    tmem_cols_per_sm=512,
    max_warps_per_sm=64,
    max_ctas_per_sm=4,
    tmem_valid_alloc_cols=(0, 32, 64, 128, 256, 512),
)


def align_tmem_cols_pow2(req_cols: int, arch: ArchSpec) -> Optional[int]:
    """Round requested TMEM columns up to hardware tcgen05 power-of-2 granularity."""
    if req_cols <= 0:
        return 0
    for c in arch.tmem_valid_alloc_cols:
        if c >= req_cols:
            return c
    return None


@dataclass(frozen=True)
class SSAInterval:
    """Single virtual register live-range interval [start, end) in Triton SSA IR."""
    vreg_id: int
    start: int
    end: int
    is_mma_accum: bool = False
    spill_weight: float = 1.0


@dataclass(frozen=True)
class WarpRoleIR:
    """One warp-specialized role inside a persistent megakernel CTA."""
    name: str
    num_warps: int
    intervals: Tuple[SSAInterval, ...]
    base_tmem_cols_per_accum_reg: float = 1.0
    min_regs: int = 24
    critical_loop_weight: float = 1.0

    @property
    def num_threads(self) -> int:
        return self.num_warps * 32


@dataclass(frozen=True)
class MegakernelIR:
    """Complete Triton warp-specialized persistent megakernel specification."""
    name: str
    arch: ArchSpec
    roles: Tuple[WarpRoleIR, ...]
    smem_kb_per_stage: int
    min_stages: int = 2
    max_stages: int = 4
    base_tile_cycles: float = 1000.0
    spill_cycles_per_reg: float = 38.0
    cta_occupancy_gain: Tuple[float, ...] = (0.0, 1.00, 1.52, 1.72, 1.80)

    @property
    def total_warps(self) -> int:
        return sum(r.num_warps for r in self.roles)

    @property
    def total_threads(self) -> int:
        return self.total_warps * 32


def exact_interval_coloring(
    intervals: Sequence[SSAInterval],
) -> Tuple[int, Dict[int, int]]:
    """Exact O(|V| log |V|) greedy-by-start coloring on interval (chordal) SSA graphs."""
    if not intervals:
        return 0, {}
    ordered = sorted(intervals, key=lambda iv: (iv.start, iv.end, iv.vreg_id))
    active: List[Tuple[int, int]] = []
    free_colors: List[int] = []
    coloring: Dict[int, int] = {}
    num_colors = 0

    for iv in ordered:
        while active and active[0][0] <= iv.start:
            _, c = heapq.heappop(active)
            heapq.heappush(free_colors, c)
        if free_colors:
            c = heapq.heappop(free_colors)
        else:
            c = num_colors
            num_colors += 1
        coloring[iv.vreg_id] = c
        heapq.heappush(active, (iv.end, c))

    return num_colors, coloring


def verify_coloring(
    intervals: Sequence[SSAInterval],
    coloring: Dict[int, int],
) -> Tuple[bool, int]:
    """Independent verifier checking zero adjacent conflicts on all overlapping pairs."""
    if len(coloring) != len(intervals):
        return False, -1
    conflicts = 0
    n = len(intervals)
    for i in range(n):
        a = intervals[i]
        ca = coloring[a.vreg_id]
        for j in range(i + 1, n):
            b = intervals[j]
            if a.start < b.end and b.start < a.end:
                if ca == coloring[b.vreg_id]:
                    conflicts += 1
    return (conflicts == 0), conflicts


def role_chromatic_after_tmem_offload(
    role: WarpRoleIR,
    offload_accum_regs: int,
) -> Tuple[int, int, Dict[int, int]]:
    """Compute exact RF chromatic number after offloading `offload_accum_regs` accumulators."""
    accum_ivs = [iv for iv in role.intervals if iv.is_mma_accum]
    accum_ivs_sorted = sorted(
        accum_ivs,
        key=lambda iv: (-iv.spill_weight, -(iv.end - iv.start), iv.vreg_id),
    )
    offload_ids = {iv.vreg_id for iv in accum_ivs_sorted[:max(0, offload_accum_regs)]}
    rf_ivs = [iv for iv in role.intervals if iv.vreg_id not in offload_ids]
    chi, coloring = exact_interval_coloring(rf_ivs)
    return chi, len(offload_ids), coloring


@dataclass(frozen=True)
class AllocationPlan:
    """Concrete warp-specialized resource allocation plan for a MegakernelIR."""
    method: str
    kernel_name: str
    arch_name: str
    ctas_per_sm: int
    smem_stages: int
    regs_per_role: Tuple[int, ...]
    tmem_offload_per_role: Tuple[int, ...]
    tmem_cols_per_cta_aligned: int
    tmem_cols_per_cta_raw: int
    rf_chi_per_role: Tuple[int, ...]
    spills_per_role: Tuple[int, ...]
    total_spilled_regs: int
    total_regs_used_per_sm: int
    total_smem_kb_per_sm: int
    total_tmem_cols_per_sm: int
    effective_cycles_per_tile: float
    normalized_throughput: float
    valid: bool
    violation_reason: str = ""


def evaluate_allocation(
    kernel: MegakernelIR,
    method: str,
    ctas_per_sm: int,
    smem_stages: int,
    regs_per_role: Sequence[int],
    tmem_offload_per_role: Sequence[int],
    enforce_tmem_alignment: bool = True,
) -> AllocationPlan:
    """Exact hardware constraint checker and cycle/throughput model."""
    arch = kernel.arch
    assert len(regs_per_role) == len(kernel.roles)
    assert len(tmem_offload_per_role) == len(kernel.roles)

    reasons: List[str] = []
    if ctas_per_sm < 1 or ctas_per_sm > arch.max_ctas_per_sm:
        reasons.append(f"Invalid CTA occupancy {ctas_per_sm}")
    if ctas_per_sm * kernel.total_warps > arch.max_warps_per_sm:
        reasons.append(
            f"Warp limit exceeded: {ctas_per_sm * kernel.total_warps} > {arch.max_warps_per_sm}"
        )

    regs_cta = 0
    for role, r_alloc in zip(kernel.roles, regs_per_role):
        if r_alloc < role.min_regs or r_alloc > arch.max_regs_per_thread:
            reasons.append(f"Role {role.name} regs {r_alloc} out of [{role.min_regs}, {arch.max_regs_per_thread}]")
        if r_alloc % arch.reg_granularity != 0 and r_alloc != 255:
            reasons.append(f"Role {role.name} regs {r_alloc} not multiple of {arch.reg_granularity}")
        hw_slot = 256 if r_alloc == 255 else r_alloc
        regs_cta += role.num_threads * hw_slot

    total_regs_sm = regs_cta * ctas_per_sm
    if total_regs_sm > arch.total_regs_per_sm:
        reasons.append(f"SM RF overflow: {total_regs_sm} > {arch.total_regs_per_sm}")

    smem_cta = smem_stages * kernel.smem_kb_per_stage
    total_smem_sm = smem_cta * ctas_per_sm
    if smem_stages < kernel.min_stages or smem_stages > kernel.max_stages:
        reasons.append(f"Invalid SMEM stages {smem_stages}")
    if total_smem_sm > arch.smem_kb_per_sm:
        reasons.append(f"SMEM overflow: {total_smem_sm} KB > {arch.smem_kb_per_sm} KB")

    rf_chis: List[int] = []
    spills: List[int] = []
    raw_tmem_cols_cta = 0.0
    spill_penalty_cycles = 0.0

    for role, r_alloc, off_k in zip(kernel.roles, regs_per_role, tmem_offload_per_role):
        if off_k > 0 and arch.tmem_cols_per_sm == 0:
            reasons.append(f"TMEM offload requested on non-TMEM arch {arch.name}")
        chi, actual_off, coloring = role_chromatic_after_tmem_offload(role, off_k)
        rf_ivs = [iv for iv in role.intervals if iv.vreg_id in coloring]
        ok_col, _ = verify_coloring(rf_ivs, coloring)
        if not ok_col:
            reasons.append(f"Coloring conflict in role {role.name}")

        rf_chis.append(chi)
        sp = max(0, chi - r_alloc)
        spills.append(sp)
        raw_tmem_cols_cta += actual_off * role.base_tmem_cols_per_accum_reg
        if sp > 0:
            thrash = 1.0 + 0.015 * max(0, sp - 16)
            spill_penalty_cycles += sp * kernel.spill_cycles_per_reg * role.critical_loop_weight * thrash

    raw_cols_int = int(math.ceil(raw_tmem_cols_cta))
    if enforce_tmem_alignment:
        aligned_cols = align_tmem_cols_pow2(raw_cols_int, arch)
        if aligned_cols is None:
            aligned_cols = arch.tmem_cols_per_sm + 1
            reasons.append(f"TMEM cols {raw_cols_int} exceeds SM capacity {arch.tmem_cols_per_sm}")
    else:
        aligned_cols = raw_cols_int

    total_tmem_sm = aligned_cols * ctas_per_sm
    if total_tmem_sm > arch.tmem_cols_per_sm:
        reasons.append(f"TMEM overflow: {total_tmem_sm} cols > {arch.tmem_cols_per_sm} cols")

    stage_stall = 1.0 + 0.08 * max(0, kernel.max_stages - smem_stages)
    eff_cycles = kernel.base_tile_cycles * stage_stall + spill_penalty_cycles
    occ_gain = kernel.cta_occupancy_gain[min(ctas_per_sm, len(kernel.cta_occupancy_gain) - 1)]
    norm_tput = occ_gain * (kernel.base_tile_cycles / eff_cycles) if not reasons else 0.0

    return AllocationPlan(
        method=method,
        kernel_name=kernel.name,
        arch_name=arch.name,
        ctas_per_sm=ctas_per_sm,
        smem_stages=smem_stages,
        regs_per_role=tuple(regs_per_role),
        tmem_offload_per_role=tuple(tmem_offload_per_role),
        tmem_cols_per_cta_aligned=aligned_cols,
        tmem_cols_per_cta_raw=raw_cols_int,
        rf_chi_per_role=tuple(rf_chis),
        spills_per_role=tuple(spills),
        total_spilled_regs=sum(spills),
        total_regs_used_per_sm=total_regs_sm,
        total_smem_kb_per_sm=total_smem_sm,
        total_tmem_cols_per_sm=total_tmem_sm,
        effective_cycles_per_tile=eff_cycles,
        normalized_throughput=norm_tput,
        valid=(len(reasons) == 0),
        violation_reason="; ".join(reasons),
    )


def _build_clique_intervals(
    n_general: int,
    n_accum: int,
    seed: int,
) -> Tuple[SSAInterval, ...]:
    """Construct realistic SSA live-range intervals with exact max-clique = n_general + n_accum."""
    rng = np.random.default_rng(seed)
    ivs: List[SSAInterval] = []
    vid = 0
    for _ in range(n_general):
        s = int(rng.integers(0, 11))
        e = int(rng.integers(90, 105))
        ivs.append(SSAInterval(vid, s, e, is_mma_accum=False, spill_weight=1.0))
        vid += 1
    for _ in range(n_accum):
        ivs.append(SSAInterval(vid, 10, 90, is_mma_accum=True, spill_weight=1.5))
        vid += 1
    for _ in range(max(4, n_general // 4)):
        ivs.append(SSAInterval(vid, 0, 5, is_mma_accum=False, spill_weight=0.2))
        vid += 1
    return tuple(ivs)


def build_benchmark_megakernels() -> List[MegakernelIR]:
    """Return 4 calibrated Hopper/Blackwell persistent megakernel IR benchmarks."""
    # 1. Hopper H100 FlashAttention-3 Persistent (3 warpgroups = 384 threads)
    k1 = MegakernelIR(
        name="H100-FA3-3WG",
        arch=HOPPER_SM90,
        roles=(
            WarpRoleIR("TMA_Producer", num_warps=4, intervals=_build_clique_intervals(36, 0, 101), critical_loop_weight=0.35),
            WarpRoleIR("MMA_Softmax_Cons", num_warps=8, intervals=_build_clique_intervals(104, 120, 102), critical_loop_weight=1.0),
        ),
        smem_kb_per_stage=52,
        min_stages=2,
        max_stages=4,
        base_tile_cycles=1000.0,
        spill_cycles_per_reg=36.0,
    )

    # 2. Hopper H100 512-thread Fused MoE+GEMM Megakernel (4 warpgroups = 512 threads)
    k2 = MegakernelIR(
        name="H100-MoE-Mega-4WG",
        arch=HOPPER_SM90,
        roles=(
            WarpRoleIR("TMA_Producer", num_warps=4, intervals=_build_clique_intervals(32, 0, 201), critical_loop_weight=0.3),
            WarpRoleIR("MMA_Consumer", num_warps=8, intervals=_build_clique_intervals(88, 80, 202), critical_loop_weight=1.0),
            WarpRoleIR("Epilogue_Router", num_warps=4, intervals=_build_clique_intervals(128, 0, 203), critical_loop_weight=0.6),
        ),
        smem_kb_per_stage=54,
        min_stages=2,
        max_stages=4,
        base_tile_cycles=1000.0,
        spill_cycles_per_reg=40.0,
    )

    # 3. Blackwell B200 512-thread Fused Decode+Attention+Sampling Megakernel
    k3 = MegakernelIR(
        name="B200-MegaFuse-Decode",
        arch=BLACKWELL_SM100,
        roles=(
            WarpRoleIR("TMA_UMMA_Issue", num_warps=4, intervals=_build_clique_intervals(32, 0, 301), critical_loop_weight=0.3),
            WarpRoleIR(
                "KIVI_Attn_Cons",
                num_warps=8,
                intervals=_build_clique_intervals(96, 128, 302),
                base_tmem_cols_per_accum_reg=2.0,
                critical_loop_weight=1.0,
            ),
            WarpRoleIR("TopP_XGram_Epi", num_warps=4, intervals=_build_clique_intervals(32, 0, 303), critical_loop_weight=0.5),
        ),
        smem_kb_per_stage=36,
        min_stages=2,
        max_stages=3,
        base_tile_cycles=1000.0,
        spill_cycles_per_reg=42.0,
    )

    # 4. Blackwell B200 FlashAttention-4 Persistent (512 threads, 64 general + 150 accum)
    #    Offloading 128 accum regs = 256 aligned TMEM cols -> 86 RF regs <= 88 -> 2 CTAs/SM, 0 spills (1.52x)!
    #    Dead End D3 (Unaligned-TMEM-Pack) offloads all 150 accum -> 300 cols -> rounds to 512 cols -> trapped at 1 CTA/SM (1.00x)!
    k4 = MegakernelIR(
        name="B200-FA4-Persistent",
        arch=BLACKWELL_SM100,
        roles=(
            WarpRoleIR("TMA_Producer", num_warps=4, intervals=_build_clique_intervals(32, 0, 401), critical_loop_weight=0.3),
            WarpRoleIR(
                "UMMA_Softmax_Cons",
                num_warps=8,
                intervals=_build_clique_intervals(64, 150, 402),
                base_tmem_cols_per_accum_reg=2.0,
                critical_loop_weight=1.0,
            ),
            WarpRoleIR("O_Epilogue", num_warps=4, intervals=_build_clique_intervals(48, 0, 403), critical_loop_weight=0.5),
        ),
        smem_kb_per_stage=36,
        min_stages=2,
        max_stages=3,
        base_tile_cycles=1000.0,
        spill_cycles_per_reg=42.0,
    )

    return [k1, k2, k3, k4]
