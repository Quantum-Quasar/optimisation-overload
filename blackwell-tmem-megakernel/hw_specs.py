"""
Exact hardware specifications for Hopper SM90 (H100-SXM5) and Blackwell SM100 (B200-SXM)
for persistent megakernel register, SMEM, TMEM, and cycle-accurate pipeline modeling.

Calibrated to prior verified labs:
  - `mpk-megakernel-sched/`: H100 warp-group cliff at 168 regs/thread, R*=184 crossover,
    3.4x-6.1x L1/HBM spill collapse on monolithic MPK (>255 regs), H100 4-way <=160 regs.
  - `cuda-persistent-warp-spec/`: H100 132 SMs / 228 KB SMEM / 50 MB L2;
    B200 148 SMs / 228 KB SMEM / 256 KB TMEM / 126 MB L2.
  - `kv-eviction-quant-lab/`: KIVI-2b+Quest (5.71x cap, 96.11% BW cut), KIVI-3b+Quest (4.21x).
  - `fused-topp-xgrammar/`: SUBTILE=128 + 8 KB SMEM compaction + 16-bin online log-hist.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPUArchSpec:
    """Immutable hardware specification for an NVIDIA SM architecture."""

    name: str
    arch: str
    num_sms: int
    clock_ghz: float
    hbm_bw_tb_s: float
    l2_size_mb: float
    l2_bw_tb_s: float
    smem_per_sm_kb: int
    regs_per_sm: int          # 32-bit registers per SM (65,536 = 256 KB)
    max_regs_per_thread: int  # Hardware cap (255)
    reg_alloc_granularity: int  # 8 registers per thread for setmaxnreg
    warp_size: int
    # Blackwell Tensor Memory (TMEM) — 0 on Hopper
    tmem_per_sm_kb: int
    tmem_lanes: int           # 128 lanes on SM100
    tmem_cols: int            # 512 columns on SM100 (128 * 512 * 4B = 256 KB)
    tmem_cell_bytes: int      # 4 bytes (32-bit FP32/INT32)
    tmem_alloc_granularity_cols: int  # 32 columns minimum slice
    # Peak compute & SFU
    fp16_tflops: float
    fp8_tflops: float
    sfu_ops_per_cycle_per_sm: int
    # Kernel launch & persistent overhead
    cuda_graph_launch_us: float
    eager_launch_us: float
    barrier_sync_cycles: int
    tma_base_latency_cycles: int
    # Register-spill latency model (cycles per spilled 32-bit register per access)
    l1_spill_cycles_per_reg: float
    hbm_spill_cycles_per_reg: float
    warp_group_reg_cliff: int  # 168 on Hopper (384 threads -> 65536/384 = 170.6 -> 168)

    @property
    def tmem_total_bytes(self) -> int:
        return self.tmem_lanes * self.tmem_cols * self.tmem_cell_bytes

    @property
    def smem_per_sm_bytes(self) -> int:
        return self.smem_per_sm_kb * 1024

    @property
    def hbm_bytes_per_cycle(self) -> float:
        """Aggregate GPU HBM bytes transferred per clock cycle."""
        return (self.hbm_bw_tb_s * 1e12) / (self.clock_ghz * 1e9)

    @property
    def hbm_bytes_per_cycle_per_sm(self) -> float:
        return self.hbm_bytes_per_cycle / self.num_sms

    @property
    def fp16_flops_per_cycle_per_sm(self) -> float:
        return (self.fp16_tflops * 1e12) / (self.clock_ghz * 1e9 * self.num_sms)

    @property
    def fp8_flops_per_cycle_per_sm(self) -> float:
        return (self.fp8_tflops * 1e12) / (self.clock_ghz * 1e9 * self.num_sms)

    @property
    def has_tmem(self) -> bool:
        return self.tmem_per_sm_kb > 0 and self.tmem_cols > 0


H100_SXM5 = GPUArchSpec(
    name="H100-SXM5",
    arch="SM90",
    num_sms=132,
    clock_ghz=1.83,
    hbm_bw_tb_s=3.35,
    l2_size_mb=50.0,
    l2_bw_tb_s=12.0,
    smem_per_sm_kb=228,
    regs_per_sm=65536,
    max_regs_per_thread=255,
    reg_alloc_granularity=8,
    warp_size=32,
    tmem_per_sm_kb=0,
    tmem_lanes=0,
    tmem_cols=0,
    tmem_cell_bytes=4,
    tmem_alloc_granularity_cols=0,
    fp16_tflops=989.0,
    fp8_tflops=1979.0,
    sfu_ops_per_cycle_per_sm=16,
    cuda_graph_launch_us=3.2,
    eager_launch_us=7.5,
    barrier_sync_cycles=28,
    tma_base_latency_cycles=260,
    l1_spill_cycles_per_reg=32.0,
    hbm_spill_cycles_per_reg=380.0,
    warp_group_reg_cliff=168,
)

B200_SXM = GPUArchSpec(
    name="B200-SXM",
    arch="SM100",
    num_sms=148,
    clock_ghz=1.83,
    hbm_bw_tb_s=8.00,
    l2_size_mb=126.0,
    l2_bw_tb_s=24.0,
    smem_per_sm_kb=228,
    regs_per_sm=65536,
    max_regs_per_thread=255,
    reg_alloc_granularity=8,
    warp_size=32,
    tmem_per_sm_kb=256,
    tmem_lanes=128,
    tmem_cols=512,
    tmem_cell_bytes=4,
    tmem_alloc_granularity_cols=32,
    fp16_tflops=2250.0,
    fp8_tflops=4500.0,
    sfu_ops_per_cycle_per_sm=16,
    cuda_graph_launch_us=2.8,
    eager_launch_us=6.8,
    barrier_sync_cycles=24,
    tma_base_latency_cycles=240,
    l1_spill_cycles_per_reg=28.0,
    hbm_spill_cycles_per_reg=320.0,
    warp_group_reg_cliff=168,
)


def align_up(value: int, granularity: int) -> int:
    """Round `value` up to a multiple of `granularity`."""
    if granularity <= 0:
        return value
    return ((value + granularity - 1) // granularity) * granularity


def align_down(value: int, granularity: int) -> int:
    """Round `value` down to a multiple of `granularity`."""
    if granularity <= 0:
        return value
    return (value // granularity) * granularity


def compute_spill_slowdown_factor(
    req_regs: int,
    alloc_regs: int,
    arch: GPUArchSpec,
    spill_access_rate: float = 0.22,
) -> float:
    """
    Compute the register-spill slowdown multiplier when `req_regs > alloc_regs`.

    Calibrated directly to Guardrail C1 (`mpk-megakernel-sched`):
      - 0 spills (`req_regs <= alloc_regs`) => 1.00x (zero penalty).
      - Moderate spills (`168 < req_regs <= 255` with `alloc_regs = 152..168`): L1 local-memory
        traffic causes ~1.35x-2.8x slowdown depending on spill depth.
      - Severe monolithic spills (`req_regs > 255` exceeding hardware cap & overflowing L1
        spill cache into L2/HBM): 3.4x-6.1x collapse.
    """
    if req_regs <= alloc_regs:
        return 1.0
    spilled = req_regs - alloc_regs
    l1_spills = min(spilled, 32)
    hbm_spills = max(0, spilled - 32)
    base_cyc_ref = 100.0
    l1_overhead = l1_spills * (arch.l1_spill_cycles_per_reg / 16.0) * spill_access_rate
    hbm_overhead = hbm_spills * (arch.hbm_spill_cycles_per_reg / 34.0) * spill_access_rate
    cap_penalty = 0.0
    if req_regs > arch.max_regs_per_thread:
        over_cap = req_regs - arch.max_regs_per_thread
        cap_penalty = 0.025 * over_cap * base_cyc_ref
    return 1.0 + (l1_overhead + hbm_overhead + cap_penalty) / base_cyc_ref
