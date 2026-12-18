"""
Hardware-grounded MLIR/Triton tile & warp-schedule performance simulator
for NVIDIA Hopper H100-SXM5 (SM90) and Blackwell B200-SXM (SM100).

Covers three kernel families across a 70,000-configuration Cartesian schedule space:
  (BM, BN, BK, num_warps, num_stages, swizzle, split_k)
  1. GEMM (square, prefill rectangular, skinny decode)
  2. FlashAttention-3 (FA3 causal prefill & decode-adjacent)
  3. Ragged MoE Grouped GEMM (Zipfian/skewed per-expert token distributions)

Models sharp hardware cliffs faithfully:
  - 228 KB (233,472 B) SMEM capacity ceiling & SMEM occupancy quantization
  - 65,536-reg/SM register file ceiling, 255-reg/thread hard cap, and Hopper 168-reg spill cliff
  - Blackwell 256 KB TMEM (512 cols) accumulator offload & 256/512-col cliffs
  - WGMMA (SM90) / UMMA (SM100) 4-warp (128-thread) warp-group ISA requirement
  - Wave quantization tail-effect cliffs (T_cta vs N_SM * occ)
  - L2 cache working-set thrashing & swizzle-width reuse
  - Split-K reduction overhead & ragged MoE tile-padding waste
  - Deterministic non-linear microarchitectural residual (bank conflicts, TMA issue skew,
    L2 set-associativity) that pure analytical cost models cannot predict without measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class GPUHardwareSpec:
    name: str
    arch: str  # "SM90" or "SM100"
    num_sms: int
    smem_bytes_per_sm: int
    regs_per_sm: int
    max_regs_per_thread: int
    hopper_wg_reg_cliff: int  # 168 on SM90; 0 (disabled via TMEM) on SM100
    has_tmem: bool
    tmem_cols_per_sm: int  # 0 on SM90; 512 on SM100 (256 KB)
    l2_bytes: int
    peak_tflops_fp16: float
    peak_tflops_fp8: float
    hbm_bw_tb_s: float
    l2_bw_tb_s: float
    max_ctas_per_sm: int
    tma_latency_cycles: float
    clock_ghz: float


H100_SXM5 = GPUHardwareSpec(
    name="H100-SXM5",
    arch="SM90",
    num_sms=132,
    smem_bytes_per_sm=228 * 1024,  # 233,472 bytes
    regs_per_sm=65536,
    max_regs_per_thread=255,
    hopper_wg_reg_cliff=168,
    has_tmem=False,
    tmem_cols_per_sm=0,
    l2_bytes=50 * 1024 * 1024,  # 50 MB
    peak_tflops_fp16=989.0,
    peak_tflops_fp8=1979.0,
    hbm_bw_tb_s=3.35,
    l2_bw_tb_s=12.0,
    max_ctas_per_sm=8,
    tma_latency_cycles=420.0,
    clock_ghz=1.83,
)

B200_SXM = GPUHardwareSpec(
    name="B200-SXM",
    arch="SM100",
    num_sms=148,
    smem_bytes_per_sm=228 * 1024,  # 233,472 bytes
    regs_per_sm=65536,
    max_regs_per_thread=255,
    hopper_wg_reg_cliff=0,
    has_tmem=True,
    tmem_cols_per_sm=512,  # 256 KB TMEM
    l2_bytes=126 * 1024 * 1024,  # 126 MB
    peak_tflops_fp16=2250.0,
    peak_tflops_fp8=4500.0,
    hbm_bw_tb_s=8.0,
    l2_bw_tb_s=28.0,
    max_ctas_per_sm=8,
    tma_latency_cycles=460.0,
    clock_ghz=1.96,
)


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    kernel_type: str  # "gemm", "fa3", "moe"
    gpu: GPUHardwareSpec
    dtype: str  # "fp16" or "fp8"
    # GEMM / MoE dimensions
    M: int = 0
    N: int = 0
    K: int = 0
    # FA3 dimensions
    B: int = 1
    H: int = 32
    seq_q: int = 0
    seq_kv: int = 0
    head_dim: int = 128
    causal: bool = True
    # Ragged MoE expert token counts
    expert_tokens: Tuple[int, ...] = ()
    # Deterministic seed for microarchitectural residual
    residual_seed: int = 42

    @property
    def elem_bytes(self) -> int:
        return 2 if self.dtype == "fp16" else 1

    @property
    def peak_tflops(self) -> float:
        return self.gpu.peak_tflops_fp16 if self.dtype == "fp16" else self.gpu.peak_tflops_fp8

    @property
    def total_flops(self) -> float:
        if self.kernel_type == "gemm":
            return 2.0 * float(self.M) * float(self.N) * float(self.K)
        elif self.kernel_type == "fa3":
            factor = 0.5 if self.causal else 1.0
            return 4.0 * factor * float(self.B * self.H * self.seq_q * self.seq_kv * self.head_dim)
        elif self.kernel_type == "moe":
            total_tokens = sum(self.expert_tokens)
            return 2.0 * float(total_tokens) * float(self.N) * float(self.K)
        raise ValueError(f"Unknown kernel_type: {self.kernel_type}")


# Canonical 70,000-config Cartesian schedule space:
# 5 * 5 * 4 * 5 * 7 * 5 * 4 = 70,000 configurations
BM_VALUES = np.array([16, 64, 128, 256, 512], dtype=np.int32)
BN_VALUES = np.array([16, 64, 128, 256, 512], dtype=np.int32)
BK_VALUES = np.array([32, 64, 128, 256], dtype=np.int32)
WARPS_VALUES = np.array([2, 4, 8, 12, 16], dtype=np.int32)
STAGES_VALUES = np.array([2, 3, 4, 5, 6, 7, 8], dtype=np.int32)
SWIZZLE_VALUES = np.array([1, 2, 4, 8, 16], dtype=np.int32)
SPLITK_VALUES = np.array([1, 2, 4, 8], dtype=np.int32)

BASE_SUBSPACE_SIZE = int(
    len(BM_VALUES) * len(BN_VALUES) * len(BK_VALUES) * len(WARPS_VALUES) * len(STAGES_VALUES)
)
SCHED_SUBSPACE_SIZE = int(len(SWIZZLE_VALUES) * len(SPLITK_VALUES))


@dataclass(frozen=True)
class ScheduleSpace:
    """Vectorized representation of the 70,000-config MLIR/Triton schedule space."""

    bm: np.ndarray
    bn: np.ndarray
    bk: np.ndarray
    num_warps: np.ndarray
    num_stages: np.ndarray
    swizzle: np.ndarray
    split_k: np.ndarray

    @property
    def size(self) -> int:
        return int(self.bm.shape[0])

    def subset(self, indices: np.ndarray) -> "ScheduleSpace":
        return ScheduleSpace(
            bm=self.bm[indices],
            bn=self.bn[indices],
            bk=self.bk[indices],
            num_warps=self.num_warps[indices],
            num_stages=self.num_stages[indices],
            swizzle=self.swizzle[indices],
            split_k=self.split_k[indices],
        )

    def config_tuple(self, idx: int) -> Tuple[int, int, int, int, int, int, int]:
        return (
            int(self.bm[idx]),
            int(self.bn[idx]),
            int(self.bk[idx]),
            int(self.num_warps[idx]),
            int(self.num_stages[idx]),
            int(self.swizzle[idx]),
            int(self.split_k[idx]),
        )

    def find_index(
        self,
        bm: int,
        bn: int,
        bk: int,
        num_warps: int,
        num_stages: int,
        swizzle: int,
        split_k: int,
    ) -> int:
        mask = (
            (self.bm == bm)
            & (self.bn == bn)
            & (self.bk == bk)
            & (self.num_warps == num_warps)
            & (self.num_stages == num_stages)
            & (self.swizzle == swizzle)
            & (self.split_k == split_k)
        )
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            raise KeyError("Configuration not found in ScheduleSpace")
        return int(idxs[0])


_CACHED_SPACE: ScheduleSpace | None = None
_CACHED_BASE_SPACE: ScheduleSpace | None = None


def build_base_hw_subspace() -> ScheduleSpace:
    """
    Build the 3,500-element factored hardware subspace `(BM, BN, BK, warps, stages)`
    with dummy `swizzle=1, split_k=1` (used for O(N/20) factored cliff pruning).
    """
    global _CACHED_BASE_SPACE
    if _CACHED_BASE_SPACE is not None:
        return _CACHED_BASE_SPACE

    grids = np.meshgrid(
        BM_VALUES,
        BN_VALUES,
        BK_VALUES,
        WARPS_VALUES,
        STAGES_VALUES,
        indexing="ij",
    )
    ones = np.ones(BASE_SUBSPACE_SIZE, dtype=np.int32)
    _CACHED_BASE_SPACE = ScheduleSpace(
        bm=grids[0].ravel(),
        bn=grids[1].ravel(),
        bk=grids[2].ravel(),
        num_warps=grids[3].ravel(),
        num_stages=grids[4].ravel(),
        swizzle=ones,
        split_k=ones,
    )
    return _CACHED_BASE_SPACE


def build_schedule_space() -> ScheduleSpace:
    """Build the canonical 70,000-config Cartesian schedule space."""
    global _CACHED_SPACE
    if _CACHED_SPACE is not None:
        return _CACHED_SPACE

    grids = np.meshgrid(
        BM_VALUES,
        BN_VALUES,
        BK_VALUES,
        WARPS_VALUES,
        STAGES_VALUES,
        SWIZZLE_VALUES,
        SPLITK_VALUES,
        indexing="ij",
    )
    _CACHED_SPACE = ScheduleSpace(
        bm=grids[0].ravel(),
        bn=grids[1].ravel(),
        bk=grids[2].ravel(),
        num_warps=grids[3].ravel(),
        num_stages=grids[4].ravel(),
        swizzle=grids[5].ravel(),
        split_k=grids[6].ravel(),
    )
    return _CACHED_SPACE


def compute_hardware_resources(
    space: ScheduleSpace, workload: WorkloadSpec, check_splitk: bool = True
) -> Dict[str, np.ndarray]:
    """
    Exact analytical hardware resource usage & feasibility flags for every schedule.
    Purely deterministic hardware physics (zero unknown parameters).
    """
    gpu = workload.gpu
    eb = workload.elem_bytes

    bm = space.bm.astype(np.int64)
    bn = space.bn.astype(np.int64)
    bk = space.bk.astype(np.int64)
    warps = space.num_warps.astype(np.int64)
    stages = space.num_stages.astype(np.int64)
    split_k = space.split_k.astype(np.int64)

    threads = warps * 32

    # 1. Shared memory (SMEM) footprint in bytes
    if workload.kernel_type in ("gemm", "moe"):
        tile_stage_bytes = (bm * bk + bn * bk) * eb
        epilogue_bytes = np.minimum(bm * bn * 2, 32 * 1024)
        smem_bytes = stages * tile_stage_bytes + epilogue_bytes + 4096
    else:  # FA3
        d = workload.head_dim
        q_bytes = bm * d * eb
        kv_stage_bytes = 2 * bn * d * eb
        softmax_scratch = bm * 32 + 4096
        smem_bytes = q_bytes + stages * kv_stage_bytes + softmax_scratch

    smem_valid = smem_bytes <= gpu.smem_bytes_per_sm

    # 2. Register file & TMEM footprint
    if workload.kernel_type in ("gemm", "moe"):
        acc_elems = bm * bn
    else:
        acc_elems = bm * workload.head_dim + (bm * bn) // 2

    if gpu.has_tmem:
        # Blackwell SM100 double-buffered TMEM columns:
        tmem_cols = np.where(
            workload.kernel_type == "fa3",
            (bm * workload.head_dim) // 64,
            (bm * bn) // 64,
        )
        tmem_valid = tmem_cols <= gpu.tmem_cols_per_sm
        base_regs = 48 if workload.kernel_type != "fa3" else 72
        stage_regs = stages * 6 + (bk // 32) * 5
        regs_per_thread_raw = base_regs + stage_regs
    else:
        tmem_cols = np.zeros_like(bm)
        tmem_valid = np.ones_like(bm, dtype=bool)
        acc_regs = (acc_elems + threads - 1) // threads
        base_regs = 44 if workload.kernel_type != "fa3" else 64
        stage_regs = stages * 6 + (bk // 32) * 5
        regs_per_thread_raw = acc_regs + base_regs + stage_regs

    regs_per_thread = ((regs_per_thread_raw + 7) // 8) * 8
    cta_regs = regs_per_thread * threads

    reg_hard_valid = (regs_per_thread <= gpu.max_regs_per_thread) & (
        cta_regs <= gpu.regs_per_sm
    )

    if gpu.hopper_wg_reg_cliff > 0:
        hopper_168_cliff = (warps >= 12) & (regs_per_thread > gpu.hopper_wg_reg_cliff)
    else:
        hopper_168_cliff = np.zeros_like(bm, dtype=bool)

    # 3. Structural / WGMMA & UMMA ISA constraints:
    # SM90 WGMMA and SM100 UMMA strictly require >= 4 warps (128-thread warp group),
    # and >= 8 warps when output tile BM*BN >= 32,768.
    mma_warp_valid = (warps >= 4) & (~((bm * bn >= 32768) & (warps < 8)))
    if workload.kernel_type == "fa3":
        kernel_struct_valid = (bk <= workload.head_dim) & (bk >= 64)
    else:
        if check_splitk:
            kernel_struct_valid = (workload.K // split_k) >= bk
        else:
            kernel_struct_valid = workload.K >= bk

    safe_smem = np.maximum(smem_bytes, 1)
    safe_cta_regs = np.maximum(cta_regs, 1)
    occ_smem = gpu.smem_bytes_per_sm // safe_smem
    occ_rf = gpu.regs_per_sm // safe_cta_regs
    if gpu.has_tmem:
        safe_tmem = np.maximum(tmem_cols, 1)
        occ_tmem = gpu.tmem_cols_per_sm // safe_tmem
    else:
        occ_tmem = np.full_like(bm, gpu.max_ctas_per_sm)

    occ = np.minimum(np.minimum(occ_smem, occ_rf), np.minimum(occ_tmem, gpu.max_ctas_per_sm))
    occ = np.where(
        smem_valid & reg_hard_valid & tmem_valid & mma_warp_valid & kernel_struct_valid,
        np.maximum(occ, 0),
        0,
    )

    strictly_valid = (occ >= 1) & (~hopper_168_cliff)
    launchable = occ >= 1

    return {
        "smem_bytes": smem_bytes,
        "regs_per_thread": regs_per_thread,
        "cta_regs": cta_regs,
        "tmem_cols": tmem_cols,
        "occ": occ,
        "smem_valid": smem_valid,
        "reg_hard_valid": reg_hard_valid,
        "tmem_valid": tmem_valid,
        "hopper_168_cliff": hopper_168_cliff,
        "mma_warp_valid": mma_warp_valid,
        "kernel_struct_valid": kernel_struct_valid,
        "launchable": launchable,
        "strictly_valid": strictly_valid,
    }


def compute_analytical_components(
    space: ScheduleSpace,
    workload: WorkloadSpec,
    res: Dict[str, np.ndarray] | None = None,
) -> Dict[str, np.ndarray]:
    """
    Physics-based analytical roofline + wave-quantization + L2-reuse cost model.
    """
    if res is None:
        res = compute_hardware_resources(space, workload)

    gpu = workload.gpu
    eb = workload.elem_bytes
    bm = space.bm.astype(np.float64)
    bn = space.bn.astype(np.float64)
    bk = space.bk.astype(np.float64)
    warps = space.num_warps.astype(np.float64)
    stages = space.num_stages.astype(np.float64)
    swizzle = space.swizzle.astype(np.float64)
    split_k = space.split_k.astype(np.float64)
    occ = res["occ"].astype(np.float64)

    # 1. Output tile count & padding efficiency
    if workload.kernel_type == "gemm":
        m_tiles = np.ceil(workload.M / bm)
        n_tiles = np.ceil(workload.N / bn)
        t_out = m_tiles * n_tiles
        padding_eff = (workload.M / (m_tiles * bm)) * (workload.N / (n_tiles * bn))
        k_iters = np.ceil((workload.K / split_k) / bk)
    elif workload.kernel_type == "fa3":
        q_tiles = np.ceil(workload.seq_q / bm)
        t_out = float(workload.B * workload.H) * q_tiles
        padding_eff = workload.seq_q / (q_tiles * bm)
        kv_eff_len = workload.seq_kv * (0.5 if workload.causal else 1.0)
        k_iters = np.ceil((kv_eff_len / split_k) / bn)
    else:  # ragged MoE
        exp_arr = np.array(workload.expert_tokens, dtype=np.float64)
        total_tok = float(np.sum(exp_arr))
        m_tiles = np.empty_like(bm)
        pad_m = np.empty_like(bm)
        for bmv in BM_VALUES:
            mask = space.bm == bmv
            if np.any(mask):
                mt = np.ceil(exp_arr / float(bmv))
                m_tiles[mask] = float(np.sum(mt))
                pad_m[mask] = total_tok / float(np.sum(mt * float(bmv)))
        n_tiles = np.ceil(workload.N / bn)
        t_out = m_tiles * n_tiles
        padding_eff = pad_m * (workload.N / (n_tiles * bn))
        k_iters = np.ceil((workload.K / split_k) / bk)

    t_cta = t_out * split_k
    c_gpu = np.maximum(float(gpu.num_sms) * occ, 1.0)
    waves = np.ceil(t_cta / c_gpu)
    wave_eff = np.where(occ >= 1, t_cta / (waves * c_gpu), 0.0)

    # 2. Compute efficiency
    tc_tile_eff = (bm / (bm + 10.0)) * (bn / (bn + 10.0)) * (bk / (bk + 8.0))
    warp_eff = np.where(
        warps == 2,
        0.60,
        np.where(
            warps == 4,
            0.94,
            np.where(warps == 8, 1.00, np.where(warps == 12, 0.96, 0.88)),
        ),
    )
    if workload.kernel_type == "fa3":
        sfu_factor = 0.76 if gpu.arch == "SM90" else 0.54
        tc_tile_eff = tc_tile_eff * (sfu_factor + (1.0 - sfu_factor) * (bm / (bm + 64.0)))

    # 3. Pipeline latency hiding from num_stages
    if workload.kernel_type in ("gemm", "moe"):
        ops_per_kiter = 2.0 * bm * bn * bk
    else:
        ops_per_kiter = 4.0 * bm * bn * float(workload.head_dim)
    peak_ops_per_cyc_sm = (workload.peak_tflops * 1e12) / (gpu.num_sms * gpu.clock_ghz * 1e9)
    comp_cyc_per_kiter = ops_per_kiter / np.maximum(peak_ops_per_cyc_sm * tc_tile_eff * warp_eff, 1.0)
    effective_stall = np.maximum(
        0.0, gpu.tma_latency_cycles - np.maximum(stages - 1.0, 0.0) * comp_cyc_per_kiter * 1.15
    )
    stage_eff = comp_cyc_per_kiter / (comp_cyc_per_kiter + 0.35 * effective_stall)
    stage_sync_pen = 1.0 / (1.0 + 0.012 * np.maximum(stages - 3.0, 0.0))

    # 4. L2 cache reuse & swizzle efficiency
    if workload.kernel_type in ("gemm", "moe"):
        m_t = np.maximum(m_tiles, 1.0)
        n_t = np.maximum(n_tiles, 1.0)
        eff_w = np.minimum(swizzle, m_t)
        active_n_in_wave = np.minimum(np.ceil(c_gpu / np.maximum(eff_w, 1.0)), n_t)
        l2_working_set = (eff_w * bm * bk + active_n_in_wave * bn * bk) * eb * 4.0
        grid_footprint = (m_t * bm * bk + n_t * bn * bk) * eb * 2.0
        l2_overflow_ratio = l2_working_set / float(gpu.l2_bytes)
        opt_w = np.clip(np.sqrt(c_gpu * bn / np.maximum(bm, 1.0)), 1.0, np.maximum(m_t, 1.0))
        swizzle_mismatch = np.abs(np.log2(np.maximum(eff_w, 1.0)) - np.log2(np.maximum(opt_w, 1.0)))
        base_l2_hit = np.where(
            grid_footprint <= float(gpu.l2_bytes) * 0.85,
            0.88,
            np.clip(
                0.85 - 0.16 * swizzle_mismatch - 0.25 * np.maximum(l2_overflow_ratio - 0.65, 0.0),
                0.10,
                0.90,
            ),
        )
        l2_hit = np.where(swizzle > m_t * 2.0, base_l2_hit * 0.92, base_l2_hit)
    else:
        l2_hit = np.clip(0.76 - 0.06 * np.abs(np.log2(swizzle) - 1.0), 0.42, 0.82)

    # 5. Memory roofline bound
    if workload.kernel_type in ("gemm", "moe"):
        bytes_per_cta_kiter = (bm * bk + bn * bk) * eb
        splitk_epilogue_bytes = np.where(
            split_k > 1, bm * bn * 4.0 * 2.0 / np.maximum(k_iters, 1.0), 0.0
        )
        eff_hbm_bytes = bytes_per_cta_kiter * (1.0 - 0.68 * l2_hit) + splitk_epilogue_bytes
        ai_hbm = ops_per_kiter / np.maximum(eff_hbm_bytes, 1.0)
    else:
        bytes_per_cta_kiter = 2.0 * bn * float(workload.head_dim) * eb
        eff_hbm_bytes = bytes_per_cta_kiter * (1.0 - 0.55 * l2_hit)
        ai_hbm = ops_per_kiter / np.maximum(eff_hbm_bytes, 1.0)

    mem_bound_tflops = ai_hbm * gpu.hbm_bw_tb_s * padding_eff * wave_eff * stage_eff
    comp_bound_tflops = (
        workload.peak_tflops
        * tc_tile_eff
        * warp_eff
        * padding_eff
        * wave_eff
        * stage_eff
        * stage_sync_pen
    )

    splitk_overhead = 1.0 / (
        1.0 + 0.045 * (split_k - 1.0) + 0.015 * np.maximum(split_k - 2.0, 0.0) ** 1.3
    )

    inv_c = 1.0 / np.maximum(comp_bound_tflops, 1e-6)
    inv_m = 1.0 / np.maximum(mem_bound_tflops, 1e-6)
    max_inv = np.maximum(inv_c, inv_m)
    min_inv = np.minimum(inv_c, inv_m)
    raw_roofline = 1.0 / (max_inv * (1.0 + (min_inv / max_inv) ** 6.0) ** (1.0 / 6.0))
    physics_prior = raw_roofline * splitk_overhead

    cliff_mult = np.where(res["hopper_168_cliff"], 0.32, 1.0)
    physics_prior = np.where(res["launchable"], physics_prior * cliff_mult, 0.0)

    naive_ai = (2.0 * bm * bn * bk) / np.maximum((bm * bk + bn * bk) * eb, 1.0)
    flops_only = np.where(
        res["strictly_valid"],
        np.minimum(workload.peak_tflops * tc_tile_eff * warp_eff, naive_ai * gpu.hbm_bw_tb_s),
        0.0,
    )

    upper_bound = np.where(res["strictly_valid"], physics_prior * 1.15, 0.0)

    return {
        "physics_prior_tflops": physics_prior,
        "flops_only_tflops": flops_only,
        "upper_bound_tflops": upper_bound,
        "wave_eff": wave_eff,
        "l2_hit": l2_hit,
        "padding_eff": padding_eff,
        "stage_eff": stage_eff,
        "smem_ratio": res["smem_bytes"].astype(np.float64) / float(gpu.smem_bytes_per_sm),
        "t_out": t_out,
        "waves": waves,
    }


def _microarchitectural_residual(
    space: ScheduleSpace, workload: WorkloadSpec
) -> np.ndarray:
    """
    Deterministic, smooth, non-linear silicon residual multiplier in [0.85, 1.13].
    """
    rng = np.random.default_rng(workload.residual_seed)
    n_modes = 4
    centers = rng.uniform(0.0, 1.0, size=(n_modes, 7))
    weights = rng.choice([-1.0, 1.0], size=n_modes) * rng.uniform(0.05, 0.10, size=n_modes)
    weights[0] = abs(weights[0]) + 0.04
    weights[1] = -abs(weights[1]) - 0.03
    lengthscales = rng.uniform(0.28, 0.55, size=(n_modes, 7))

    feats = np.column_stack(
        [
            (np.log2(space.bm) - 4.0) / 5.0,
            (np.log2(space.bn) - 4.0) / 5.0,
            (np.log2(space.bk) - 5.0) / 3.0,
            (np.log2(space.num_warps) - 1.0) / 3.0,
            (space.num_stages - 2.0) / 6.0,
            np.log2(space.swizzle) / 4.0,
            np.log2(space.split_k) / 3.0,
        ]
    )

    residual = np.zeros(space.size, dtype=np.float64)
    for k in range(n_modes):
        diff = (feats - centers[k]) / lengthscales[k]
        dist2 = np.sum(diff * diff, axis=1)
        residual += weights[k] * np.exp(-0.5 * dist2)

    bank_harmonic = 0.025 * np.cos(0.5 * np.pi * (np.log2(space.bk) - np.log2(space.swizzle)))
    mult = np.clip(1.0 + residual + bank_harmonic, 0.85, 1.13)
    return mult


def evaluate_ground_truth_space(
    space: ScheduleSpace, workload: WorkloadSpec
) -> Dict[str, np.ndarray]:
    """
    Vectorized ground-truth oracle evaluation of the entire 70,000-config space.
    """
    res = compute_hardware_resources(space, workload)
    ana = compute_analytical_components(space, workload, res)
    micro_mult = _microarchitectural_residual(space, workload)

    true_tflops = np.where(
        res["launchable"],
        np.minimum(ana["physics_prior_tflops"] * micro_mult, workload.peak_tflops * 0.96),
        0.0,
    )
    return {
        "true_tflops": true_tflops,
        "physics_prior_tflops": ana["physics_prior_tflops"],
        "flops_only_tflops": ana["flops_only_tflops"],
        "upper_bound_tflops": ana["upper_bound_tflops"],
        "strictly_valid": res["strictly_valid"],
        "launchable": res["launchable"],
        "hopper_168_cliff": res["hopper_168_cliff"],
        "smem_valid": res["smem_valid"],
        "reg_hard_valid": res["reg_hard_valid"],
        "wave_eff": ana["wave_eff"],
        "l2_hit": ana["l2_hit"],
        "padding_eff": ana["padding_eff"],
        "smem_ratio": ana["smem_ratio"],
        "occ": res["occ"],
    }
