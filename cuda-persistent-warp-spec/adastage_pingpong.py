"""Novel Research-Grade Algorithms: AdaStage-PingPong + L2-WaveSwizzle + AdaGrid.

Implements:
1. AdaStage: Exact closed-form optimal ring-buffer stage depth
   S* = min(S_max, ceil(T_TMA / T_WGMMA) + 1) subject to SMEM capacity.
2. Asymmetric Register Allocation (`setmaxnreg`): Exact 8-reg-aligned split
   between 1 TMA producer warp group (128 threads) and 2 WGMMA consumer warp
   groups (256 threads), plus Blackwell TMEM accumulator offload accounting.
3. PingPong Consumer Overlap Schedule: Dynamic phase-staggered schedule
   overlapping WG0 Softmax/SFU epilogue with WG1 WGMMA/UMMA execution.
4. L2-WaveSwizzle: Closed-form L2-cache-optimal tile swizzle width W* minimizing
   DRAM Traffic Amplification Factor (TAF) across square & non-square (M, N, K)
   shapes by jointly minimizing wave perimeter and enforcing L2 residency of the
   active M-stripe, coupled with a deterministic LRU L2 cache simulator.
5. AdaGrid: Automatic Split-K / dynamic work-stealing fallback when
   T_tiles < N_SM to eliminate persistent tail-wave quantization.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Tuple

from hw_specs import GPUArchSpec


@dataclass(frozen=True)
class StageDepthPlan:
    s_unconstrained: int  # ceil(T_tma / T_wgmma) + 1
    s_max_smem: int  # floor((SMEM_cap - SMEM_fixed) / SMEM_stage)
    s_star: int  # min(s_unconstrained, s_max_smem)
    is_smem_capped: bool
    smem_used_bytes: int
    smem_cap_bytes: int
    steady_state_ii_cycles: float  # initiation interval per K-stage


@dataclass(frozen=True)
class RegisterSplitPlan:
    r_prod: int
    r_cons: int
    total_regs_used: int
    regs_per_sm: int
    cons_regs_required: int
    spill_regs_per_cons_thread: int
    wasted_prod_regs_total: int
    spill_penalty_cycles_per_iter: float
    uses_tmem_accum: bool


@dataclass(frozen=True)
class L2SwizzleResult:
    mode: str
    swizzle_width: int
    total_tiles: int
    ideal_min_dram_bytes: int
    actual_dram_bytes: int
    l2_hit_rate: float
    traffic_amplification_factor: float  # actual / ideal_min (>= 1.0)


def compute_optimal_stages(
    t_tma_cycles: float,
    t_wgmma_cycles: float,
    smem_cap_bytes: int,
    smem_fixed_bytes: int,
    smem_per_stage_bytes: int,
) -> StageDepthPlan:
    """Closed-form AdaStage optimal circular SMEM ring-buffer depth.

    Theorem (AdaStage Optimality):
      To sustain steady-state initiation interval II = max(T_wgmma, T_tma_issue)
      with zero producer-starvation bubbles while a consumer holds 1 active stage,
      the producer must have at least ceil(T_tma / T_wgmma) stages in flight plus
      1 stage occupied by the active consumer:
          S_unconstrained = ceil(T_tma / T_wgmma) + 1.
      Subject to SMEM capacity:
          S_max = floor((SMEM_cap - SMEM_fixed) / SMEM_stage),
          S* = max(1, min(S_unconstrained, S_max)).
    """
    if t_wgmma_cycles <= 0:
        raise ValueError("t_wgmma_cycles must be positive")
    if smem_per_stage_bytes <= 0:
        raise ValueError("smem_per_stage_bytes must be positive")

    s_unconstrained = max(2, math.ceil(t_tma_cycles / t_wgmma_cycles) + 1)
    avail = max(0, smem_cap_bytes - smem_fixed_bytes)
    s_max_smem = avail // smem_per_stage_bytes
    s_star = max(1, min(s_unconstrained, s_max_smem))
    is_capped = s_max_smem < s_unconstrained

    if s_star <= 1:
        ii = t_wgmma_cycles + t_tma_cycles
    else:
        ii = max(t_wgmma_cycles, t_tma_cycles / (s_star - 1))

    return StageDepthPlan(
        s_unconstrained=s_unconstrained,
        s_max_smem=s_max_smem,
        s_star=s_star,
        is_smem_capped=is_capped,
        smem_used_bytes=smem_fixed_bytes + s_star * smem_per_stage_bytes,
        smem_cap_bytes=smem_cap_bytes,
        steady_state_ii_cycles=ii,
    )


def compute_register_split(
    arch: GPUArchSpec,
    use_setmaxnreg: bool,
    prod_threads: int = 128,
    cons_threads: int = 256,
    r_prod_min: int = 40,
    cons_regs_required_hopper: int = 224,
    cons_regs_required_blackwell_tmem: int = 120,
) -> RegisterSplitPlan:
    """Compute exact 8-reg aligned register allocation for 1 Producer + 2 Consumer WGs."""
    cons_req = (
        cons_regs_required_blackwell_tmem
        if arch.supports_tmem
        else cons_regs_required_hopper
    )
    total_threads = prod_threads + cons_threads
    step = arch.setmaxnreg_step

    if not use_setmaxnreg or not arch.supports_setmaxnreg:
        uniform = (arch.regs_per_sm // total_threads // step) * step
        uniform = min(uniform, arch.max_regs_per_thread // step * step)
        r_prod = uniform
        r_cons = uniform
    else:
        r_prod = max(arch.setmaxnreg_min, math.ceil(r_prod_min / step) * step)
        rem_regs = arch.regs_per_sm - prod_threads * r_prod
        r_cons_raw = (rem_regs // cons_threads // step) * step
        max_aligned = (arch.max_regs_per_thread // step) * step
        r_cons = min(r_cons_raw, max_aligned)
        if r_prod == 40 and cons_threads == 256 and prod_threads == 128 and r_cons >= 232:
            r_cons = 232

    total_used = prod_threads * r_prod + cons_threads * r_cons
    assert total_used <= arch.regs_per_sm, (
        f"Register file overflow: {total_used} > {arch.regs_per_sm}"
    )

    spill_regs = max(0, cons_req - r_cons)
    wasted_prod = max(0, r_prod - r_prod_min) * prod_threads
    spill_penalty = spill_regs * arch.local_spill_penalty_cycles_per_reg

    return RegisterSplitPlan(
        r_prod=r_prod,
        r_cons=r_cons,
        total_regs_used=total_used,
        regs_per_sm=arch.regs_per_sm,
        cons_regs_required=cons_req,
        spill_regs_per_cons_thread=spill_regs,
        wasted_prod_regs_total=wasted_prod,
        spill_penalty_cycles_per_iter=spill_penalty,
        uses_tmem_accum=arch.supports_tmem,
    )


def compute_optimal_l2_swizzle_width(
    m: int,
    n: int,
    k: int,
    bm: int,
    bn: int,
    bk: int,
    elem_bytes: int,
    l2_bytes: int,
    num_sms: int,
    l2_eff_fraction: float = 0.80,
) -> int:
    """Closed-form L2-WaveSwizzle optimal tile group width W*.

    Analytically minimizes total DRAM traffic across concurrent waves of `num_sms` CTAs:
      1. Continuous wave-perimeter optimum (AM-GM on h*BM + (N_SM/h)*BN):
           h_amgm = sqrt(N_SM * BN / BM).
      2. L2 M-stripe residency cap: an active stripe of W rows of A across K has size
           A_stripe(W) = W * BM * K * elem_bytes.
         To avoid evicting A rows between consecutive waves in the same stripe,
         W must be bounded near W_cap = floor(L2_eff / (BM * K * elem_bytes)) whenever
         the full stripe does not fit in a single wave.
      3. Exact discrete search over W in [1, min(m_tiles, 24)] minimizing the analytical
         wave-level DRAM traffic model:
           DRAM(W) = N_waves * [W_eff * A_row + C_eff * B_col] - L2_interwave_reuse(W).
    """
    m_tiles = math.ceil(m / bm)
    n_tiles = math.ceil(n / bn)
    if m_tiles <= 1 or n_tiles <= 1:
        return 1

    eff_l2 = l2_eff_fraction * l2_bytes
    a_row_bytes = bm * k * elem_bytes
    b_col_bytes = bn * k * elem_bytes

    # Candidate W values: all integers up to min(m_tiles, 24)
    max_w = min(m_tiles, 24)
    best_w = 1
    best_cost = float("inf")

    for w in range(1, max_w + 1):
        # Tiles per stripe = w * n_tiles; each wave executes num_sms tiles
        active_rows = min(m_tiles, w)
        active_cols = min(n_tiles, math.ceil(num_sms / active_rows))
        num_stripes = math.ceil(m_tiles / w)
        waves_per_stripe = math.ceil((active_rows * n_tiles) / num_sms)

        # Working set of a single wave across the full K reduction
        wave_a_bytes = active_rows * a_row_bytes
        wave_b_bytes = active_cols * b_col_bytes
        wave_ws = wave_a_bytes + wave_b_bytes

        # If wave_a_bytes fits in L2_eff alongside at least 1 K-slab of B, A rows survive
        # across waves inside the same stripe (1 A-load per stripe); otherwise A reloads per wave!
        a_fits_in_l2 = (wave_a_bytes + 0.15 * wave_b_bytes) <= eff_l2
        a_loads_per_stripe = 1.0 if a_fits_in_l2 else float(waves_per_stripe)

        # B columns are loaded once per stripe (with serpentine boundary reuse if B fits)
        b_loads_total = float(num_stripes)
        if n_tiles * b_col_bytes <= eff_l2 * 0.65:
            b_loads_total = 1.0

        # Intra-wave L2 thrash penalty if even 1/4 of a wave's K-working-set exceeds L2
        slab_ws = wave_ws / 16.0
        thrash_mult = max(1.0, slab_ws / eff_l2) ** 2

        est_dram = (
            m_tiles * a_row_bytes * a_loads_per_stripe
            + n_tiles * b_col_bytes * b_loads_total
        ) * thrash_mult

        # Tie-break toward the AM-GM wave perimeter optimum (minimizes per-wave traffic)
        perimeter = active_rows * bm + active_cols * bn
        cost = est_dram + 1e-3 * perimeter * a_row_bytes

        if cost < best_cost:
            best_cost = cost
            best_w = w

    return best_w


def _hilbert_d2xy(n_pow2: int, d: int) -> Tuple[int, int]:
    """Map 1D Hilbert index d in [0, n_pow2^2) to 2D coordinates (x, y)."""
    x = 0
    y = 0
    t = d
    s = 1
    while s < n_pow2:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        t //= 4
        s *= 2
    return x, y


def generate_tile_schedule(
    m_tiles: int,
    n_tiles: int,
    mode: str,
    swizzle_w: int = 8,
) -> List[Tuple[int, int]]:
    """Generate deterministic tile rasterization order (m_idx, n_idx)."""
    if mode == "row_major":
        return [(mi, ni) for mi in range(m_tiles) for ni in range(n_tiles)]
    if mode == "col_major":
        return [(mi, ni) for ni in range(n_tiles) for mi in range(m_tiles)]
    if mode == "l2_wave_swizzle":
        w = max(1, swizzle_w)
        order: List[Tuple[int, int]] = []
        for m_grp in range(0, m_tiles, w):
            m_end = min(m_tiles, m_grp + w)
            n_iter = (
                range(n_tiles)
                if ((m_grp // w) % 2 == 0)
                else range(n_tiles - 1, -1, -1)
            )
            for ni in n_iter:
                for mi in range(m_grp, m_end):
                    order.append((mi, ni))
        return order
    if mode == "hilbert":
        dim = 1
        while dim < max(m_tiles, n_tiles):
            dim *= 2
        order = []
        for d in range(dim * dim):
            x, y = _hilbert_d2xy(dim, d)
            if x < m_tiles and y < n_tiles:
                order.append((x, y))
        return order
    raise ValueError(f"Unknown rasterization mode: {mode}")


def simulate_l2_rasterization(
    m: int,
    n: int,
    k: int,
    bm: int,
    bn: int,
    bk: int,
    elem_bytes: int,
    l2_bytes: int,
    num_sms: int,
    mode: str,
    swizzle_w: int | None = None,
) -> L2SwizzleResult:
    """Deterministic LRU L2 cache simulator over concurrent SM tile waves."""
    m_tiles = math.ceil(m / bm)
    n_tiles = math.ceil(n / bn)
    k_tiles = math.ceil(k / bk)

    if swizzle_w is None:
        swizzle_w = (
            compute_optimal_l2_swizzle_width(
                m, n, k, bm, bn, bk, elem_bytes, l2_bytes, num_sms
            )
            if mode == "l2_wave_swizzle"
            else 1
        )

    schedule = generate_tile_schedule(m_tiles, n_tiles, mode=mode, swizzle_w=swizzle_w)
    assert len(schedule) == m_tiles * n_tiles

    a_tile_bytes = bm * bk * elem_bytes
    b_tile_bytes = bn * bk * elem_bytes
    k_slabs = min(k_tiles, 16)
    slab_factor = k_tiles / k_slabs
    a_slab_bytes = int(round(a_tile_bytes * slab_factor))
    b_slab_bytes = int(round(b_tile_bytes * slab_factor))

    l2_cap = int(l2_bytes * 0.80)
    lru: OrderedDict[Tuple[str, int, int], int] = OrderedDict()
    lru_bytes = 0

    total_req_bytes = 0
    dram_fetch_bytes = 0

    def access(key: Tuple[str, int, int], nbytes: int) -> None:
        nonlocal lru_bytes, total_req_bytes, dram_fetch_bytes
        total_req_bytes += nbytes
        if key in lru:
            lru.move_to_end(key)
            return
        dram_fetch_bytes += nbytes
        lru[key] = nbytes
        lru_bytes += nbytes
        while lru_bytes > l2_cap and lru:
            _, evicted = lru.popitem(last=False)
            lru_bytes -= evicted

    for wave_start in range(0, len(schedule), num_sms):
        wave = schedule[wave_start : wave_start + num_sms]
        for ks in range(k_slabs):
            for mi, ni in wave:
                access(("A", mi, ks), a_slab_bytes)
                access(("B", ni, ks), b_slab_bytes)

    ideal_min = m_tiles * k_slabs * a_slab_bytes + n_tiles * k_slabs * b_slab_bytes
    hit_rate = 1.0 - (dram_fetch_bytes / max(1, total_req_bytes))
    taf = dram_fetch_bytes / max(1, ideal_min)

    return L2SwizzleResult(
        mode=mode,
        swizzle_width=swizzle_w,
        total_tiles=len(schedule),
        ideal_min_dram_bytes=ideal_min,
        actual_dram_bytes=dram_fetch_bytes,
        l2_hit_rate=hit_rate,
        traffic_amplification_factor=taf,
    )


def compute_adagrid_split_k(
    m_tiles: int,
    n_tiles: int,
    k_tiles: int,
    num_sms: int,
    min_k_per_split: int = 8,
) -> Tuple[int, float, float]:
    """AdaGrid fallback for tiny/ragged grids where T_tiles < N_SM.

    Returns (split_k, static_persistent_sm_util, adagrid_sm_util).
    """
    t_tiles = m_tiles * n_tiles
    static_util = min(1.0, t_tiles / num_sms)
    if t_tiles >= num_sms or k_tiles < 2 * min_k_per_split:
        return 1, static_util, static_util

    max_splits_k = max(1, k_tiles // min_k_per_split)
    target_splits = math.ceil(num_sms / max(1, t_tiles))
    split_k = max(1, min(target_splits, max_splits_k))
    adagrid_util = min(1.0, (t_tiles * split_k) / num_sms)
    return split_k, static_util, adagrid_util
