"""Hardware specifications and workload definitions for H100-SXM5 and B200-SXM.

Models Hopper (H100-SXM5) and Blackwell (B200-SXM) SM architecture constraints:
  - Shared Memory (SMEM) capacity per SM (228 KB)
  - 32-bit Register File (RF) capacity per SM (65,536 regs, max 255 regs/thread)
  - Dedicated Tensor Memory (TMEM) on Blackwell B200 (256 KB/SM, 0 KB on H100)
  - Peak FP8 / BF16 Tensor Core throughput and HBM3 / HBM3e + L2 bandwidths
  - Triton / CUTLASS per-configuration compile + microbenchmark latency
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DType = Literal["fp8", "bf16"]
KernelKind = Literal["gemm", "fa3"]


@dataclass(frozen=True)
class GpuSpec:
    """Physical hardware parameters of an NVIDIA datacenter GPU."""

    name: str
    arch: Literal["hopper", "blackwell"]
    num_sms: int
    smem_per_sm_bytes: int
    regs_per_sm: int
    max_regs_per_thread: int
    tmem_per_sm_bytes: int
    peak_tflops_fp8: float
    peak_tflops_bf16: float
    hbm_bw_gbs: float
    l2_bw_gbs: float
    l2_size_bytes: int
    compile_time_s: float
    bench_time_s: float
    tma_setup_us: float

    @property
    def eval_time_s(self) -> float:
        """Total wall-clock time to compile + microbenchmark one candidate config."""
        return self.compile_time_s + self.bench_time_s

    def peak_tflops(self, dtype: DType) -> float:
        return self.peak_tflops_fp8 if dtype == "fp8" else self.peak_tflops_bf16

    def elem_bytes(self, dtype: DType) -> int:
        return 1 if dtype == "fp8" else 2


H100_SPEC = GpuSpec(
    name="H100-SXM5",
    arch="hopper",
    num_sms=132,
    smem_per_sm_bytes=228 * 1024,       # 233,472 B
    regs_per_sm=65536,
    max_regs_per_thread=255,
    tmem_per_sm_bytes=0,                # No dedicated TMEM on Hopper
    peak_tflops_fp8=1979.0,
    peak_tflops_bf16=989.5,
    hbm_bw_gbs=3350.0,                  # 3.35 TB/s HBM3
    l2_bw_gbs=12000.0,                  # 12.0 TB/s L2
    l2_size_bytes=50 * 1024 * 1024,     # 50 MB L2
    compile_time_s=0.42,
    bench_time_s=0.03,
    tma_setup_us=1.8,
)

B200_SPEC = GpuSpec(
    name="B200-SXM",
    arch="blackwell",
    num_sms=148,
    smem_per_sm_bytes=228 * 1024,       # 233,472 B
    regs_per_sm=65536,
    max_regs_per_thread=255,
    tmem_per_sm_bytes=256 * 1024,       # 262,144 B (65,536 FP32 cells)
    peak_tflops_fp8=4500.0,
    peak_tflops_bf16=2250.0,
    hbm_bw_gbs=8000.0,                  # 8.0 TB/s HBM3e
    l2_bw_gbs=24000.0,                  # 24.0 TB/s L2
    l2_size_bytes=126 * 1024 * 1024,    # 126 MB L2
    compile_time_s=0.45,
    bench_time_s=0.03,
    tma_setup_us=1.5,
)


@dataclass(frozen=True)
class GemmWorkload:
    """GEMM shape C[M, N] = A[M, K] @ B[K, N]."""

    name: str
    m: int
    n: int
    k: int
    dtype: DType
    regime: str  # e.g., "prefill_square", "skinny_decode", "wave_tail"

    @property
    def kernel_kind(self) -> KernelKind:
        return "gemm"

    @property
    def total_flops(self) -> float:
        return 2.0 * float(self.m) * float(self.n) * float(self.k)


@dataclass(frozen=True)
class Fa3Workload:
    """FlashAttention-3 workload: (B, H, L_q, L_kv, D)."""

    name: str
    batch: int
    heads: int
    seq_q: int
    seq_kv: int
    head_dim: int
    dtype: DType
    causal: bool
    regime: str  # e.g., "prefill", "long_context", "skinny_decode", "wave_tail"

    @property
    def kernel_kind(self) -> KernelKind:
        return "fa3"

    @property
    def total_flops(self) -> float:
        # 2 * QK^T + 2 * PV = 4 * B * H * L_q * L_kv * D (halved if causal & L_q == L_kv)
        causal_factor = 0.5 if (self.causal and self.seq_q == self.seq_kv) else 1.0
        return 4.0 * causal_factor * self.batch * self.heads * self.seq_q * self.seq_kv * self.head_dim


Workload = GemmWorkload | Fa3Workload


@dataclass(frozen=True)
class GemmTileConfig:
    """Candidate Triton / CUTLASS GEMM tile & warpgroup schedule."""

    bm: int
    bn: int
    bk: int
    num_stages: int
    num_warpgroups: int
    warp_specialized: bool
    split_k: int

    def to_feature_vec(self) -> tuple[float, ...]:
        import math

        return (
            math.log2(self.bm),
            math.log2(self.bn),
            math.log2(self.bk),
            float(self.num_stages),
            float(self.num_warpgroups),
            1.0 if self.warp_specialized else 0.0,
            math.log2(self.split_k),
        )


@dataclass(frozen=True)
class Fa3TileConfig:
    """Candidate FlashAttention-3 tile & warpgroup schedule."""

    bq: int
    bkv: int
    num_stages: int
    num_warpgroups: int
    warp_specialized: bool
    split_kv: int

    def to_feature_vec(self) -> tuple[float, ...]:
        import math

        return (
            math.log2(self.bq),
            math.log2(self.bkv),
            float(self.num_stages),
            float(self.num_warpgroups),
            1.0 if self.warp_specialized else 0.0,
            math.log2(self.split_kv),
        )


TileConfig = GemmTileConfig | Fa3TileConfig
