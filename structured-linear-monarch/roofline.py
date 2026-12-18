"""H100 / B200 Tensor Core roofline model and exact FLOPs-vs-HBM crossover analysis.

Models wall-clock latency across:
  - Matrix dimensions N in {512, 1024, 2048, 4096, 8192, 16384}
  - Batch sizes B in {1, 16, 128, 1024}
  - Monarch block sizes b in {sqrt(N), 64, 128}
  - Unfused (intermediate HBM materialization) vs. SRAM-fused kernels
  - Butterfly O(N log N) (tiny 2x2 blocks, SIMT fallback + log N HBM round-trips)
  - Kronecker A (x) B (same FLOPs as Monarch, O(N) weight footprint)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from operators import balanced_monarch_factors


@dataclass(frozen=True)
class GPUSpec:
    name: str
    peak_tc_tflops: float      # Dense BF16/FP16 Tensor Core peak (TFLOP/s)
    peak_simt_tflops: float    # Non-TC FP32/FP16 SIMT peak (TFLOP/s)
    hbm_bw_tb_s: float         # HBM bandwidth (TB/s)
    sram_bw_tb_s: float        # Aggregate SMEM/L1 bandwidth (TB/s)
    launch_us: float           # Kernel launch overhead (microseconds)
    dtype_bytes: int = 2       # BF16 / FP16 = 2 bytes

    @property
    def ridge_point(self) -> float:
        """Hardware arithmetic intensity ridge point (FLOP/byte) on Tensor Cores."""
        return self.peak_tc_tflops / self.hbm_bw_tb_s


H100_SXM = GPUSpec(
    name="H100-SXM5-BF16",
    peak_tc_tflops=989.0,
    peak_simt_tflops=67.0,
    hbm_bw_tb_s=3.35,
    sram_bw_tb_s=33.0,
    launch_us=4.0,
    dtype_bytes=2,
)

B200_SXM = GPUSpec(
    name="B200-SXM-BF16",
    peak_tc_tflops=2250.0,
    peak_simt_tflops=90.0,
    hbm_bw_tb_s=8.0,
    sram_bw_tb_s=80.0,
    launch_us=3.5,
    dtype_bytes=2,
)


@dataclass
class RooflineResult:
    operator: str
    gpu: str
    N: int
    B: int
    block_size: Optional[int]
    fusion: str
    flops: int
    hbm_bytes: int
    arithmetic_intensity: float
    tc_efficiency: float
    compute_us: float
    hbm_us: float
    launch_us: float
    total_us: float
    bottleneck: str  # "compute", "hbm", or "launch"


def _dense_tc_efficiency(B: int, N: int) -> float:
    """Realistic sustained cuBLAS BF16 Tensor Core efficiency for (B, N) x (N, N).

    Accounts for MMA tile quantization (m=16/64) at small B and wave quantization
    at small N, saturating at 0.85 for large GEMMs.
    """
    # Batch tile efficiency (WGMMA m=64)
    eff_b = B / (math.ceil(B / 64) * 64) if B < 64 else 1.0
    # Dimension saturation
    eff_n = min(1.0, N / 1024.0) ** 0.25
    return max(0.05, 0.85 * (0.35 + 0.65 * eff_b) * eff_n)


def _batched_gemm_tc_efficiency(B: int, k: int, n_batches: int) -> float:
    """Sustained Tensor Core efficiency for n_batches GEMMs of shape (B, k) x (k, k).

    Small inner block sizes (k < 64) incur WGMMA prologue/epilogue and K-tile
    underutilization; tiny k <= 16 drops sharply.
    """
    eff_b = B / (math.ceil(B / 64) * 64) if B < 64 else 1.0
    if k >= 128:
        eff_k = 0.82
    elif k >= 64:
        eff_k = 0.76
    elif k >= 32:
        eff_k = 0.58
    elif k >= 16:
        eff_k = 0.34
    else:
        eff_k = 0.12
    # Wave occupancy check
    eff_wave = min(1.0, (n_batches * max(1, B // 64)) / 64.0)
    return max(0.04, eff_k * (0.35 + 0.65 * eff_b) * (0.65 + 0.35 * eff_wave))


def model_dense_gemm(gpu: GPUSpec, N: int, B: int) -> RooflineResult:
    s = gpu.dtype_bytes
    flops = 2 * B * N * N
    # Read X (B*N), Read W (N*N), Write Y (B*N)
    hbm_bytes = (2 * B * N + N * N) * s
    ai = flops / hbm_bytes
    eta = _dense_tc_efficiency(B, N)

    compute_us = flops / (eta * gpu.peak_tc_tflops * 1e6)
    hbm_us = hbm_bytes / (gpu.hbm_bw_tb_s * 1e6)
    launch_us = gpu.launch_us
    total_us = max(compute_us, hbm_us) + launch_us

    if launch_us > max(compute_us, hbm_us):
        bottleneck = "launch"
    elif compute_us >= hbm_us:
        bottleneck = "compute"
    else:
        bottleneck = "hbm"

    return RooflineResult(
        operator="Dense-GEMM",
        gpu=gpu.name,
        N=N,
        B=B,
        block_size=None,
        fusion="single-kernel",
        flops=flops,
        hbm_bytes=hbm_bytes,
        arithmetic_intensity=ai,
        tc_efficiency=eta,
        compute_us=compute_us,
        hbm_us=hbm_us,
        launch_us=launch_us,
        total_us=total_us,
        bottleneck=bottleneck,
    )


def model_monarch(
    gpu: GPUSpec,
    N: int,
    B: int,
    block_size: Optional[int] = None,
    fusion: str = "unfused",
) -> RooflineResult:
    """Model Monarch M = P L P^T R with N = p * q.

    fusion modes:
      - 'unfused': 2 batched GEMM kernels + intermediate U materialized to HBM
                   (4*B*N activation HBM traffic, 2 kernel launches; assumes
                   epilogue/prologue fused transposes).
      - 'unfused_naive': 2 batched GEMMs + 2 explicit transpose kernels
                         (8*B*N activation HBM traffic, 4 kernel launches).
      - 'sram_fused': single Flash-style fused kernel keeping intermediate U
                      in SMEM/registers (2*B*N activation HBM traffic, 1 launch).
    """
    p, q = balanced_monarch_factors(N, block_size)
    s = gpu.dtype_bytes
    flops_r = 2 * B * N * q
    flops_l = 2 * B * N * p
    flops = flops_r + flops_l
    weight_bytes = N * (p + q) * s

    eta_r = _batched_gemm_tc_efficiency(B, q, p)
    eta_l = _batched_gemm_tc_efficiency(B, p, q)

    if fusion == "unfused":
        act_bytes = 4 * B * N * s
        n_launches = 2
        # Stage-by-stage roofline (each stage can independently hit HBM or TC)
        hbm_r = (2 * B * N + N * q) * s
        hbm_l = (2 * B * N + N * p) * s
        c_r = flops_r / (eta_r * gpu.peak_tc_tflops * 1e6)
        c_l = flops_l / (eta_l * gpu.peak_tc_tflops * 1e6)
        m_r = hbm_r / (gpu.hbm_bw_tb_s * 1e6)
        m_l = hbm_l / (gpu.hbm_bw_tb_s * 1e6)
        compute_us = c_r + c_l
        hbm_us = m_r + m_l
        exec_us = max(c_r, m_r) + max(c_l, m_l)
    elif fusion == "unfused_naive":
        act_bytes = 8 * B * N * s  # + 2 explicit transpose read+write passes
        n_launches = 4
        hbm_r = (2 * B * N + N * q) * s
        hbm_l = (2 * B * N + N * p) * s
        hbm_perm = 4 * B * N * s
        c_r = flops_r / (eta_r * gpu.peak_tc_tflops * 1e6)
        c_l = flops_l / (eta_l * gpu.peak_tc_tflops * 1e6)
        m_r = hbm_r / (gpu.hbm_bw_tb_s * 1e6)
        m_l = hbm_l / (gpu.hbm_bw_tb_s * 1e6)
        m_p = hbm_perm / (gpu.hbm_bw_tb_s * 1e6)
        compute_us = c_r + c_l
        hbm_us = m_r + m_l + m_p
        exec_us = max(c_r, m_r) + max(c_l, m_l) + m_p
    elif fusion == "sram_fused":
        act_bytes = 2 * B * N * s
        n_launches = 1
        # SRAM transfer of intermediate U (read+write in SMEM)
        sram_us = (2 * B * N * s) / (gpu.sram_bw_tb_s * 1e6)
        c_r = flops_r / (eta_r * gpu.peak_tc_tflops * 1e6)
        c_l = flops_l / (eta_l * gpu.peak_tc_tflops * 1e6)
        compute_us = c_r + c_l + sram_us
        hbm_us = (act_bytes + weight_bytes) / (gpu.hbm_bw_tb_s * 1e6)
        exec_us = max(compute_us, hbm_us)
    else:
        raise ValueError(f"Unknown fusion mode: {fusion}")

    hbm_bytes = act_bytes + weight_bytes
    ai = flops / hbm_bytes
    launch_us = n_launches * gpu.launch_us
    total_us = exec_us + launch_us
    eff_eta = flops / (compute_us * gpu.peak_tc_tflops * 1e6)

    if launch_us > exec_us:
        bottleneck = "launch"
    elif compute_us >= hbm_us:
        bottleneck = "compute"
    else:
        bottleneck = "hbm"

    return RooflineResult(
        operator=f"Monarch(b={q})",
        gpu=gpu.name,
        N=N,
        B=B,
        block_size=q,
        fusion=fusion,
        flops=flops,
        hbm_bytes=hbm_bytes,
        arithmetic_intensity=ai,
        tc_efficiency=eff_eta,
        compute_us=compute_us,
        hbm_us=hbm_us,
        launch_us=launch_us,
        total_us=total_us,
        bottleneck=bottleneck,
    )


def model_butterfly(
    gpu: GPUSpec,
    N: int,
    B: int,
    fusion: str = "unfused",
) -> RooflineResult:
    """Model Butterfly O(N log N) operator on GPU.

    Because each stage consists of N/2 tiny 2x2 blocks, Tensor Cores cannot be
    efficiently populated (2x2 << 16x8x16 MMA / 64xNx16 WGMMA), so execution
    falls back to SIMT cores (or ~2% TC efficiency). Unfused execution incurs
    log2(N) HBM round-trips and log2(N) kernel launches.
    """
    logN = int(math.log2(N))
    s = gpu.dtype_bytes
    flops = 4 * B * N * logN
    weight_bytes = 2 * N * logN * s

    # SIMT execution at ~70% of SIMT peak (far below TC peak)
    simt_eff_tflops = 0.70 * gpu.peak_simt_tflops
    tc_equiv_eta = simt_eff_tflops / gpu.peak_tc_tflops

    if fusion == "unfused":
        # Each of logN stages reads and writes B*N activations to HBM
        act_bytes = 2 * logN * B * N * s
        n_launches = logN
        hbm_bytes = act_bytes + weight_bytes
        compute_us = flops / (simt_eff_tflops * 1e6)
        hbm_us = hbm_bytes / (gpu.hbm_bw_tb_s * 1e6)
    elif fusion == "sram_fused":
        # Even if all logN stages fit in SMEM/registers, compute is still SIMT-bound
        # and incurs logN SMEM shuffles
        act_bytes = 2 * B * N * s
        n_launches = 1
        hbm_bytes = act_bytes + weight_bytes
        sram_us = (2 * logN * B * N * s) / (gpu.sram_bw_tb_s * 1e6)
        compute_us = flops / (simt_eff_tflops * 1e6) + sram_us
        hbm_us = hbm_bytes / (gpu.hbm_bw_tb_s * 1e6)
    else:
        raise ValueError(f"Unknown fusion mode: {fusion}")

    ai = flops / hbm_bytes
    launch_us = n_launches * gpu.launch_us
    exec_us = max(compute_us, hbm_us)
    total_us = exec_us + launch_us

    if launch_us > exec_us:
        bottleneck = "launch"
    elif compute_us >= hbm_us:
        bottleneck = "compute"
    else:
        bottleneck = "hbm"

    return RooflineResult(
        operator="Butterfly",
        gpu=gpu.name,
        N=N,
        B=B,
        block_size=2,
        fusion=fusion,
        flops=flops,
        hbm_bytes=hbm_bytes,
        arithmetic_intensity=ai,
        tc_efficiency=tc_equiv_eta,
        compute_us=compute_us,
        hbm_us=hbm_us,
        launch_us=launch_us,
        total_us=total_us,
        bottleneck=bottleneck,
    )


def model_kronecker(
    gpu: GPUSpec,
    N: int,
    B: int,
    block_size: Optional[int] = None,
    fusion: str = "sram_fused",
) -> RooflineResult:
    """Model Kronecker A (x) B: same FLOPs as Monarch, but O(p^2 + q^2) = O(N) weights."""
    p, q = balanced_monarch_factors(N, block_size)
    s = gpu.dtype_bytes
    flops = 2 * B * N * (p + q)
    weight_bytes = (p * p + q * q) * s
    eta_r = _batched_gemm_tc_efficiency(B * p, q, 1)
    eta_l = _batched_gemm_tc_efficiency(B * q, p, 1)
    c_r = (2 * B * N * q) / (eta_r * gpu.peak_tc_tflops * 1e6)
    c_l = (2 * B * N * p) / (eta_l * gpu.peak_tc_tflops * 1e6)

    if fusion == "unfused":
        act_bytes = 4 * B * N * s
        n_launches = 2
        compute_us = c_r + c_l
    elif fusion == "sram_fused":
        act_bytes = 2 * B * N * s
        n_launches = 1
        sram_us = (2 * B * N * s) / (gpu.sram_bw_tb_s * 1e6)
        compute_us = c_r + c_l + sram_us
    else:
        raise ValueError(f"Unknown fusion mode: {fusion}")

    hbm_bytes = act_bytes + weight_bytes
    ai = flops / hbm_bytes
    hbm_us = hbm_bytes / (gpu.hbm_bw_tb_s * 1e6)
    launch_us = n_launches * gpu.launch_us
    exec_us = max(compute_us, hbm_us)
    total_us = exec_us + launch_us
    eff_eta = flops / (compute_us * gpu.peak_tc_tflops * 1e6)

    bottleneck = "launch" if launch_us > exec_us else ("compute" if compute_us >= hbm_us else "hbm")
    return RooflineResult(
        operator=f"Kronecker(b={q})",
        gpu=gpu.name,
        N=N,
        B=B,
        block_size=q,
        fusion=fusion,
        flops=flops,
        hbm_bytes=hbm_bytes,
        arithmetic_intensity=ai,
        tc_efficiency=eff_eta,
        compute_us=compute_us,
        hbm_us=hbm_us,
        launch_us=launch_us,
        total_us=total_us,
        bottleneck=bottleneck,
    )


def analytical_large_batch_crossover_N(
    gpu: GPUSpec,
    fusion: str = "unfused",
    dense_tc_eff: float = 0.85,
) -> float:
    """Closed-form asymptotic (B -> inf) wall-clock crossover dimension N*.

    In BF16 (s=2 bytes), for square Monarch (p=q=sqrt(N)):
      - Dense GEMM is compute-bound: t_dense = 2 B N^2 / (eta_dense * F_peak)
      - Monarch is HBM-bound for N < (2 * AI_ridge)^2 (fused) or (4 * AI_ridge)^2 (unfused):
        t_monarch = c_act * B * N * s / BW_HBM
        where c_act = 2 (sram_fused), 4 (unfused 2-stage), 8 (unfused naive w/ transposes).
      - Setting t_monarch = t_dense yields:
        N* = (c_act * s / 2) * eta_dense * (F_peak / BW_HBM) = (c_act * s / 2) * eta_dense * AI_ridge.
    """
    c_act = {"sram_fused": 2, "unfused": 4, "unfused_naive": 8}[fusion]
    return (c_act * gpu.dtype_bytes / 2.0) * dense_tc_eff * gpu.ridge_point


def find_empirical_crossover_N(
    gpu: GPUSpec,
    B: int,
    fusion: str = "unfused",
    candidate_Ns: Optional[List[int]] = None,
) -> Optional[int]:
    """Return smallest N in candidate_Ns where balanced Monarch beats Dense GEMM in wall-clock time."""
    if candidate_Ns is None:
        candidate_Ns = [512, 1024, 2048, 4096, 8192, 16384]
    for N in candidate_Ns:
        t_dense = model_dense_gemm(gpu, N, B).total_us
        t_mon = model_monarch(gpu, N, B, block_size=None, fusion=fusion).total_us
        if t_mon < t_dense:
            return N
    return None


def find_continuous_crossover_N(
    gpu: GPUSpec,
    B: int,
    fusion: str = "unfused",
    max_N: int = 32768,
) -> Optional[int]:
    """Find smallest multiple-of-64 N where balanced Monarch beats Dense GEMM in wall-clock time."""
    for N in range(256, max_N + 1, 64):
        t_dense = model_dense_gemm(gpu, N, B).total_us
        t_mon = model_monarch(gpu, N, B, block_size=None, fusion=fusion).total_us
        if t_mon < t_dense:
            return N
    return None
