"""Deterministic cycle-level roofline simulator for Warp-Specialized TMA Ping-Pong GEMM.

Compares `TMAPingPong-GEMM` against:
- `Naive-SingleBuffer`: 1-stage blocking load-then-MMA (zero pipeline overlap).
- `Sync-DoubleBuffer`: 2-stage synchronous `cp.async` double-buffered GEMM without
  warp specialization or ping-pong epilogue overlap (uniform 168 regs/thread -> spills).
- `OverStaged-Spill`: excessive `S_buf = 8` circular buffer overflowing 228 KB SMEM
  (or forcing local-memory spill fallback).

Evaluated across 5 LLM GEMM shapes on Hopper H100 SXM5 (228 KB SMEM) and Blackwell B200 SXM.
"""

from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class ArchSpec:
    name: str
    num_sms: int
    clock_ghz: float
    peak_bf16_tflops: float
    hbm_bw_tbps: float
    smem_cap_kb: int            # 228 KB SMEM per SM on H100 & B200
    reg_file_per_sm: int        # 65,536 32-bit registers per SM
    hbm_latency_cycles: int     # Round-trip HBM load latency in SM cycles
    mma_efficiency: float       # Steady-state tensor-core pipeline efficiency
    epilogue_base_cycles: int   # FP32->BF16 + TMA store epilogue cycles per output tile
    has_tmem: bool              # Blackwell Tensor Memory offloads accumulator regs

    @property
    def flops_per_cycle_per_sm(self) -> float:
        # TFLOPS = 1e12 FLOP/s; clock = clock_ghz * 1e9 cyc/s
        return (self.peak_bf16_tflops * 1e3) / (self.num_sms * self.clock_ghz)

    @property
    def hbm_bytes_per_cycle_per_sm(self) -> float:
        # TB/s = 1e12 B/s; clock = clock_ghz * 1e9 cyc/s
        return (self.hbm_bw_tbps * 1e3) / (self.num_sms * self.clock_ghz)


def h100_spec() -> ArchSpec:
    return ArchSpec(
        name="H100-SXM5",
        num_sms=132,
        clock_ghz=1.83,
        peak_bf16_tflops=989.0,
        hbm_bw_tbps=3.35,
        smem_cap_kb=228,
        reg_file_per_sm=65536,
        hbm_latency_cycles=480,
        mma_efficiency=0.90,
        epilogue_base_cycles=640,
        has_tmem=False,
    )


def b200_spec() -> ArchSpec:
    return ArchSpec(
        name="B200-SXM",
        num_sms=148,
        clock_ghz=1.83,
        peak_bf16_tflops=2250.0,
        hbm_bw_tbps=8.00,
        smem_cap_kb=228,
        reg_file_per_sm=65536,
        hbm_latency_cycles=420,
        mma_efficiency=0.91,
        epilogue_base_cycles=520,
        has_tmem=True,
    )


@dataclass(frozen=True)
class GemmShape:
    name: str
    m: int
    n: int
    k: int

    @property
    def total_flops(self) -> float:
        return 2.0 * self.m * self.n * self.k


def standard_shapes() -> list[GemmShape]:
    return [
        GemmShape("4096x4096x4096", 4096, 4096, 4096),
        GemmShape("8192x8192x8192", 8192, 8192, 8192),
        GemmShape("2048x14336x4096", 2048, 14336, 4096),
        GemmShape("16384x8192x4096", 16384, 8192, 4096),
        GemmShape("128x8192x8192", 128, 8192, 8192),
    ]


@dataclass(frozen=True)
class KernelMetrics:
    strategy: str
    arch: str
    shape: str
    s_buf: int
    smem_used_kb: int
    smem_overflow: bool
    reg_spills_per_cons_thread: int
    total_cycles: int
    time_ms: float
    achieved_tflops: float
    peak_util_pct: float
    tma_stall_cycles_per_tile: float
    epilogue_hidden_pct: float


# Canonical BF16 tile dimensions: BM=128, BN=128, BK=64 -> 32 KB per A+B stage
BM, BN, BK = 128, 128, 64
STAGE_BYTES_KB = (BM * BK + BK * BN) * 2 // 1024  # 32 KB
EPI_AND_BARRIER_KB = 18  # 16 KB epilogue staging + 2 KB mbarrier metadata


def _tile_timings(arch: ArchSpec, shape: GemmShape) -> tuple[int, int, float, float, float]:
    """Return (tiles_per_sm, k_tiles, t_mma_cyc, t_tma_cyc, t_epi_cyc)."""
    m_tiles = math.ceil(shape.m / BM)
    n_tiles = math.ceil(shape.n / BN)
    k_tiles = math.ceil(shape.k / BK)
    total_out_tiles = m_tiles * n_tiles
    tiles_per_sm = math.ceil(total_out_tiles / arch.num_sms)

    tile_flops = 2.0 * BM * BN * BK
    t_mma_cyc = tile_flops / (arch.flops_per_cycle_per_sm * arch.mma_efficiency)

    # Effective HBM bandwidth transfer cycles for 32 KB stage (accounting for L2 reuse ~0.55)
    stage_bytes = STAGE_BYTES_KB * 1024
    # Larger M,N improves L2 hit rate across SMs
    l2_miss_factor = 0.65 if min(shape.m, shape.n) < 1024 else 0.42
    t_bw_cyc = (stage_bytes * l2_miss_factor) / arch.hbm_bytes_per_cycle_per_sm
    t_tma_cyc = arch.hbm_latency_cycles + t_bw_cyc
    t_epi_cyc = float(arch.epilogue_base_cycles)
    return tiles_per_sm, k_tiles, t_mma_cyc, t_tma_cyc, t_epi_cyc


def simulate_kernel(arch: ArchSpec, shape: GemmShape, strategy: str, s_buf: int | None = None) -> KernelMetrics:
    """Deterministic cycle-level simulation for one GEMM scheduling strategy."""
    tiles_per_sm, k_tiles, t_mma, t_tma, t_epi = _tile_timings(arch, shape)

    if strategy == "Naive-SingleBuffer":
        s = 1
        smem_kb = s * STAGE_BYTES_KB + EPI_AND_BARRIER_KB
        overflow = smem_kb > arch.smem_cap_kb
        reg_spills = 0 if arch.has_tmem else 24
        # Every K-tile blocks for TMA + sync barrier (40 cyc) + register spill overhead
        spill_cyc = reg_spills * 4.0
        tma_stall = t_tma + 40.0
        main_cyc = k_tiles * (t_mma + tma_stall + spill_cyc)
        total_cyc = int(math.ceil(tiles_per_sm * (main_cyc + t_epi)))
        epi_hidden = 0.0

    elif strategy == "Sync-DoubleBuffer":
        s = 2
        smem_kb = s * STAGE_BYTES_KB + EPI_AND_BARRIER_KB
        overflow = smem_kb > arch.smem_cap_kb
        # Uniform reg allocation (168 regs/thread vs 208 needed on Hopper -> 40 spills)
        reg_spills = 0 if arch.has_tmem else 40
        spill_cyc = reg_spills * 3.5
        # Only 1 stage in flight + cp.async issue overhead (45 cyc/tile) + no ping-pong epilogue
        t_load_sync = t_tma + 45.0
        tma_stall = max(0.0, t_load_sync - (s - 1) * t_mma)
        # Cold load for first K-tile + steady-state K-1 tiles + serial epilogue
        main_cyc = t_load_sync + (k_tiles - 1) * (t_mma + tma_stall + spill_cyc) + t_mma
        total_cyc = int(math.ceil(tiles_per_sm * (main_cyc + t_epi)))
        epi_hidden = 0.0

    elif strategy == "OverStaged-Spill":
        s = 8 if s_buf is None else s_buf
        smem_kb = s * STAGE_BYTES_KB + EPI_AND_BARRIER_KB
        overflow = smem_kb > arch.smem_cap_kb
        # Overflowing 228 KB SMEM forces fallback to local-memory staging / half occupancy
        reg_spills = 32 if arch.has_tmem else 64
        penalty_per_k = 420.0 + reg_spills * 5.0
        tma_stall = penalty_per_k
        main_cyc = t_tma + k_tiles * (t_mma + penalty_per_k)
        total_cyc = int(math.ceil(tiles_per_sm * (main_cyc + t_epi)))
        epi_hidden = 0.0

    elif strategy == "TMAPingPong-GEMM":
        # Analytically select minimal S_buf in [3..max_feasible] that hides TMA latency
        max_feasible = (arch.smem_cap_kb - EPI_AND_BARRIER_KB) // STAGE_BYTES_KB  # 6 on 228 KB
        needed = 1 + int(math.ceil(t_tma / max(1.0, t_mma)))
        s = max(3, min(max_feasible, needed)) if s_buf is None else s_buf
        smem_kb = s * STAGE_BYTES_KB + EPI_AND_BARRIER_KB
        overflow = smem_kb > arch.smem_cap_kb
        # Hopper/Blackwell setmaxnreg: 128*40 + 256*232 = 64512 <= 65536 -> 0 spills
        reg_spills = 0
        # Async TMA producer with S-1 stages in flight + lightweight mbarrier (12 cyc)
        tma_stall = max(0.0, t_tma - (s - 1) * t_mma)
        # Steady-state mainloop per output tile
        main_cyc = (k_tiles - 1) * (t_mma + tma_stall + 12.0) + t_mma
        # Persistent Ping-Pong: 1 initial cold TMA load + K-loops across tiles_per_sm,
        # hiding epilogue of tile i behind mainloop of tile i+1 (when tiles_per_sm >= 2)
        if tiles_per_sm >= 2:
            hidden_per_tile = min(t_epi, main_cyc)
            exposed_epi = t_epi + (tiles_per_sm - 1) * max(0.0, t_epi - main_cyc)
            epi_hidden = 100.0 * ((tiles_per_sm - 1) * hidden_per_tile) / (tiles_per_sm * t_epi)
        else:
            exposed_epi = t_epi
            epi_hidden = 0.0
        total_cyc = int(math.ceil(t_tma + tiles_per_sm * main_cyc + exposed_epi))

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    time_s = total_cyc / (arch.clock_ghz * 1e9)
    time_ms = time_s * 1e3
    achieved_tflops = (shape.total_flops / time_s) / 1e12
    peak_util_pct = 100.0 * achieved_tflops / arch.peak_bf16_tflops

    return KernelMetrics(
        strategy=f"{strategy}(S={s})" if strategy == "TMAPingPong-GEMM" else strategy,
        arch=arch.name,
        shape=shape.name,
        s_buf=s,
        smem_used_kb=smem_kb,
        smem_overflow=overflow,
        reg_spills_per_cons_thread=reg_spills,
        total_cycles=total_cyc,
        time_ms=round(time_ms, 4),
        achieved_tflops=round(achieved_tflops, 2),
        peak_util_pct=round(peak_util_pct, 2),
        tma_stall_cycles_per_tile=round(tma_stall, 1),
        epilogue_hidden_pct=round(epi_hidden, 2),
    )


def run_benchmark_matrix() -> dict:
    archs = [h100_spec(), b200_spec()]
    shapes = standard_shapes()
    strategies = ["Naive-SingleBuffer", "Sync-DoubleBuffer", "OverStaged-Spill", "TMAPingPong-GEMM"]
    out = {}
    for arch in archs:
        out[arch.name] = {}
        for sh in shapes:
            out[arch.name][sh.name] = [asdict(simulate_kernel(arch, sh, st)) for st in strategies]
    return out


def _print_matrix(mat: dict) -> None:
    for arch_name, shapes in mat.items():
        print(f"\n================ {arch_name} ================")
        for sh_name, rows in shapes.items():
            print(f"\n--- {sh_name} ---")
            print(f"{'Strategy':<24} {'S':>2} {'SMEM':>5} {'Ovf':>5} {'Spill':>5} {'TFLOPS':>8} {'Util%':>6} {'Stall':>6} {'EpiHid%':>8}")
            for r in rows:
                print(
                    f"{r['strategy']:<24} "
                    f"{r['s_buf']:2d} "
                    f"{r['smem_used_kb']:4d}K "
                    f"{str(r['smem_overflow']):>5} "
                    f"{r['reg_spills_per_cons_thread']:5d} "
                    f"{r['achieved_tflops']:8.1f} "
                    f"{r['peak_util_pct']:6.1f} "
                    f"{r['tma_stall_cycles_per_tile']:6.1f} "
                    f"{r['epilogue_hidden_pct']:8.1f}"
                )


if __name__ == "__main__":
    _print_matrix(run_benchmark_matrix())
