"""Exact H100-SXM5 & B200-SXM Hardware Roofline Model for Neural PDE Operators.

Models exact FLOPs, HBM3/HBM3e memory traffic, operational intensity (FLOP/B),
bottleneck regime (HBM_BOUND vs COMPUTE_BOUND), and kernel latency for:
  1. 2D & 3D cuFFT + IFFT pairs (with multi-pass axis decomposition & transposes)
  2. Spectral Mode Multiply (batched complex GEMM on truncated modes)
  3. Vanilla FNO Layer (FFT + Spectral GEMM + IFFT + 1x1 bypass)
  4. Factorized F-FNO Layer (d separable 1D FFTs + 1D spectral GEMMs)
  5. Local 3x3 (2D) / 3x3x3 (3D) Implicit-GEMM Convolution Layer
  6. Multigrid V-Cycle 5-pt / 7-pt Physical Stencil Sweep

Also computes exact crossover points:
  - Channel width C*(N, B, k_max, d) where FNO transitions from HBM-bound to compute-bound
  - Grid size N*(C, k_max, d) where FNO FFT traffic loses to local 3x3 conv
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GPUProfile:
    name: str
    hbm_gb: float
    hbm_bw_tb_s: float
    fp32_tflops: float
    tf32_tflops: float
    fp16_tflops: float
    l2_mb: float

    def peak_tflops(self, precision: str) -> float:
        if precision == "fp32":
            return self.fp32_tflops
        if precision == "tf32":
            return self.tf32_tflops
        if precision == "fp16":
            return self.fp16_tflops
        raise ValueError(f"Unsupported precision: {precision}")

    def ridge_point(self, precision: str) -> float:
        """Exact ridge point I* = Peak_TFLOPS / HBM_BW_TB_s (FLOP/Byte)."""
        return self.peak_tflops(precision) / self.hbm_bw_tb_s


H100_SXM5 = GPUProfile(
    name="H100-SXM5",
    hbm_gb=80.0,
    hbm_bw_tb_s=3.35,
    fp32_tflops=67.0,
    tf32_tflops=494.5,
    fp16_tflops=989.0,
    l2_mb=50.0,
)

B200_SXM = GPUProfile(
    name="B200-SXM",
    hbm_gb=192.0,
    hbm_bw_tb_s=8.00,
    fp32_tflops=90.0,
    tf32_tflops=1125.0,
    fp16_tflops=2250.0,
    l2_mb=96.0,
)

GPU_PROFILES: dict[str, GPUProfile] = {
    "H100-SXM5": H100_SXM5,
    "B200-SXM": B200_SXM,
}


def bytes_per_real(precision: str) -> int:
    if precision in ("fp32", "tf32"):
        return 4
    if precision == "fp16":
        return 2
    raise ValueError(f"Unsupported precision: {precision}")


@dataclass(frozen=True)
class RooflineResult:
    operator: str
    gpu: str
    precision: str
    dim: int
    n: int
    channels: int
    batch: int
    k_max: int
    flops: float
    hbm_bytes: float
    operational_intensity: float
    ridge_point: float
    regime: str  # "HBM_BOUND" or "COMPUTE_BOUND"
    time_ms: float
    achieved_tflops: float
    compute_utilization_pct: float
    fft_byte_share_pct: float


def _finalize_roofline(
    operator: str,
    gpu: GPUProfile,
    precision: str,
    dim: int,
    n: int,
    channels: int,
    batch: int,
    k_max: int,
    flops: float,
    hbm_bytes: float,
    fft_bytes: float = 0.0,
) -> RooflineResult:
    peak_tflops = gpu.peak_tflops(precision)
    ridge = gpu.ridge_point(precision)
    oi = flops / max(hbm_bytes, 1.0)
    t_compute_s = flops / (peak_tflops * 1e12)
    t_mem_s = hbm_bytes / (gpu.hbm_bw_tb_s * 1e12)
    t_s = max(t_compute_s, t_mem_s)
    regime = "HBM_BOUND" if t_mem_s >= t_compute_s else "COMPUTE_BOUND"
    achieved = (flops / t_s) / 1e12
    util_pct = 100.0 * achieved / peak_tflops
    fft_share = 100.0 * fft_bytes / max(hbm_bytes, 1.0)
    return RooflineResult(
        operator=operator,
        gpu=gpu.name,
        precision=precision,
        dim=dim,
        n=n,
        channels=channels,
        batch=batch,
        k_max=k_max,
        flops=flops,
        hbm_bytes=hbm_bytes,
        operational_intensity=oi,
        ridge_point=ridge,
        regime=regime,
        time_ms=t_s * 1e3,
        achieved_tflops=achieved,
        compute_utilization_pct=util_pct,
        fft_byte_share_pct=fft_share,
    )


def roofline_cufft_pair(
    gpu: GPUProfile,
    dim: int,
    n: int,
    channels: int,
    batch: int,
    precision: str = "fp16",
) -> RooflineResult:
    """Exact roofline for a d-D real-to-complex cuFFT + IRFFT pair on (B, C, N^d).

    FLOPs: Cooley-Tukey RFFT+IRFFT = 5 * d * B * C * N^d * log2(N).
    HBM Bytes:
      - When working set <= L2/2 (small grid & batch), cuFFT fuses passes in L2:
        1 read + 1 write per direction = 4 * B * C * N^d * b_real.
      - Otherwise (standard 2D/3D PDE grids), d-D cuFFT executes d axis passes
        with strided global-memory reads/writes / transposes per direction:
        2 * d passes * (read + write) = 4 * d * B * C * N^d * b_real.
    """
    b_real = bytes_per_real(precision)
    grid_pts = n ** dim
    tensor_bytes = batch * channels * grid_pts * b_real
    flops = 5.0 * dim * batch * channels * grid_pts * math.log2(n)

    # Multi-pass transpose traffic when activation tensor exceeds L2 cache capacity
    l2_bytes = gpu.l2_mb * 1024.0 * 1024.0
    n_passes_per_dir = 1 if (tensor_bytes * 2.0 <= l2_bytes and dim == 1) else dim
    # Each pass reads and writes the full tensor (2x tensor_bytes) for fwd + inv
    hbm_bytes = 4.0 * n_passes_per_dir * tensor_bytes

    return _finalize_roofline(
        operator=f"cuFFT_{dim}D_pair",
        gpu=gpu,
        precision=precision,
        dim=dim,
        n=n,
        channels=channels,
        batch=batch,
        k_max=0,
        flops=flops,
        hbm_bytes=hbm_bytes,
        fft_bytes=hbm_bytes,
    )


def roofline_fno_layer(
    gpu: GPUProfile,
    dim: int,
    n: int,
    channels: int,
    batch: int,
    k_max: int = 16,
    precision: str = "fp16",
    factorized: bool = False,
) -> RooflineResult:
    """Exact roofline for one Vanilla FNO or Factorized F-FNO layer:
      - Vanilla FNO: d-D RFFT + batched complex GEMM on 2^(d-1)*k_max^d modes
        + d-D IRFFT + 1x1 bypass conv.
      - Factorized F-FNO: d separable 1D RFFTs + d * k_max 1D spectral GEMMs
        + d separable 1D IRFFTs + 1x1 bypass conv.
    """
    b_real = bytes_per_real(precision)
    grid_pts = n ** dim
    tensor_bytes = batch * channels * grid_pts * b_real

    # 1. FFT + IFFT cost
    fft_flops = 5.0 * dim * batch * channels * grid_pts * math.log2(n)
    # Multi-pass HBM traffic: 2 directions * d axis passes * (read+write)
    fft_bytes = 4.0 * dim * tensor_bytes

    # 2. Spectral mode multiply (batched complex GEMM: 8 real FLOPs/complex MAC)
    if factorized:
        # Separable 1D axes: each axis has k_max modes over the remaining N^(d-1) slices
        # Total complex MACs = d * B * (N^(d-1) * k_max) * C^2
        # Wait: in F-FNO, each 1D axis transforms along 1 dim while keeping other d-1 dims spatial,
        # so effective batch per mode is B * N^(d-1) and weights are d * k_max * C^2!
        slices = n ** (dim - 1)
        spec_flops = 8.0 * dim * batch * slices * k_max * (channels ** 2)
        spec_w_bytes = 2.0 * b_real * dim * k_max * (channels ** 2)
        spec_act_bytes = 2.0 * b_real * 2.0 * dim * batch * slices * k_max * channels
    else:
        n_modes = (2 ** (dim - 1)) * (k_max ** dim)
        spec_flops = 8.0 * batch * n_modes * (channels ** 2)
        spec_w_bytes = 2.0 * b_real * n_modes * (channels ** 2)
        spec_act_bytes = 2.0 * b_real * 2.0 * batch * n_modes * channels
    spec_bytes = spec_w_bytes + spec_act_bytes

    # 3. Pointwise 1x1 bypass conv: 2 * B * N^d * C^2 FLOPs
    bypass_flops = 2.0 * batch * grid_pts * (channels ** 2)
    bypass_bytes = b_real * (2.0 * batch * grid_pts * channels + channels ** 2)

    total_flops = fft_flops + spec_flops + bypass_flops
    total_bytes = fft_bytes + spec_bytes + bypass_bytes

    op_name = f"FFNO_{dim}D_layer" if factorized else f"FNO_{dim}D_layer"
    return _finalize_roofline(
        operator=op_name,
        gpu=gpu,
        precision=precision,
        dim=dim,
        n=n,
        channels=channels,
        batch=batch,
        k_max=k_max,
        flops=total_flops,
        hbm_bytes=total_bytes,
        fft_bytes=fft_bytes,
    )


def roofline_local_conv_layer(
    gpu: GPUProfile,
    dim: int,
    n: int,
    channels: int,
    batch: int,
    kernel_size: int = 3,
    precision: str = "fp16",
) -> RooflineResult:
    """Exact implicit-GEMM roofline for a local 3x3 (2D) or 3x3x3 (3D) conv layer.

    Implicit GEMM (cuDNN / CUTLASS) tiles the input in shared memory/L2 so
    HBM traffic is 1 input read + 1 output write + 1 weight read.
    """
    b_real = bytes_per_real(precision)
    grid_pts = n ** dim
    k_vol = kernel_size ** dim
    flops = 2.0 * k_vol * batch * grid_pts * (channels ** 2)
    hbm_bytes = b_real * (2.0 * batch * grid_pts * channels + k_vol * (channels ** 2))
    return _finalize_roofline(
        operator=f"Conv{kernel_size}x_{dim}D_layer",
        gpu=gpu,
        precision=precision,
        dim=dim,
        n=n,
        channels=channels,
        batch=batch,
        k_max=0,
        flops=flops,
        hbm_bytes=hbm_bytes,
        fft_bytes=0.0,
    )


def roofline_multigrid_vcycle(
    gpu: GPUProfile,
    dim: int,
    n: int,
    batch: int = 1,
    nu_smooth: int = 2,
    precision: str = "fp32",
) -> RooflineResult:
    """Exact roofline for one full Geometric Multigrid V-cycle on a scalar PDE
    field (C=1) with 5-pt (2D) or 7-pt (3D) stencil and nu_smooth pre+post sweeps.

    Geometric series sum across levels: sum_{l=0}^L (2^{-d})^l <= 1 / (1 - 2^{-d}).
    """
    b_real = bytes_per_real(precision)
    grid_pts = n ** dim
    # Geometric sum across coarse levels (exact for power-of-2 grid down to 4)
    level_factor = 0.0
    curr = n
    while curr >= 4:
        level_factor += (curr / n) ** dim
        curr //= 2

    stencil_pts = 2 * dim + 1
    # Per level: 2*nu_smooth smoother sweeps + 1 residual + restriction + prolongation
    sweeps_equiv = 2 * nu_smooth + 2
    flops = batch * grid_pts * level_factor * sweeps_equiv * (2.0 * stencil_pts)
    # Each sweep reads u, f, a (3 fields) and writes u (1 field) = 4 scalar fields
    hbm_bytes = batch * grid_pts * level_factor * sweeps_equiv * 4.0 * b_real
    return _finalize_roofline(
        operator=f"MG_VCycle_{dim}D",
        gpu=gpu,
        precision=precision,
        dim=dim,
        n=n,
        channels=1,
        batch=batch,
        k_max=0,
        flops=flops,
        hbm_bytes=hbm_bytes,
        fft_bytes=0.0,
    )


def find_fno_compute_bound_channel_crossover(
    gpu: GPUProfile,
    dim: int,
    n: int,
    batch: int = 16,
    k_max: int = 16,
    precision: str = "fp16",
    c_max: int = 4096,
) -> int | None:
    """Find minimum channel width C* where a Vanilla FNO layer transitions from
    HBM_BOUND to COMPUTE_BOUND on the target GPU and precision.
    """
    for c in range(8, c_max + 1, 8):
        res = roofline_fno_layer(
            gpu, dim=dim, n=n, channels=c, batch=batch, k_max=k_max, precision=precision
        )
        if res.regime == "COMPUTE_BOUND":
            return c
    return None


def find_grid_crossover_fno_vs_conv(
    gpu: GPUProfile,
    dim: int,
    channels: int,
    batch: int = 16,
    k_max: int = 16,
    precision: str = "fp16",
    grid_sizes: tuple[int, ...] = (32, 64, 128, 256, 512, 1024),
) -> int | None:
    """Find smallest grid size N* where Vanilla FNO layer latency exceeds local
    3x3 (2D) / 3x3x3 (3D) conv layer latency (because FFT HBM traffic dominates).
    """
    for n in grid_sizes:
        fno_r = roofline_fno_layer(
            gpu, dim=dim, n=n, channels=channels, batch=batch, k_max=k_max, precision=precision
        )
        conv_r = roofline_local_conv_layer(
            gpu, dim=dim, n=n, channels=channels, batch=batch, precision=precision
        )
        if fno_r.time_ms > conv_r.time_ms:
            return n
    return None
