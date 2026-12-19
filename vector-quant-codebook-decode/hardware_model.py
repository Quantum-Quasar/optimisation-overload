"""Hardware roofline, codebook SRAM/L1d residency, and decode kernel latency models.

Models three concrete targets:
1. NVIDIA H100 SXM5 (80 GB HBM3, 64 KB active codebook SMEM budget)
2. NVIDIA B200 SXM (192 GB HBM3e, 64 KB active codebook SMEM budget)
3. AVX-512 Server CPU (DDR5, 32 KB L1d cache per core)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareTarget:
    """Roofline and cache-hierarchy specification for a decode target."""

    name: str
    is_gpu: bool
    hbm_bw_gbs: float           # Effective HBM / DRAM bandwidth (GB/s)
    l2_bw_gbs: float            # Effective L2 cache bandwidth (GB/s)
    sram_cap_bytes: int         # Strict L1d (CPU) or SMEM (GPU) codebook residency budget
    peak_fp16_tflops: float     # Effective FP16/BF16 GEMM compute throughput (TFLOPS)
    # Effective compute efficiency relative to peak FP16 Tensor Core / AMX:
    # Lower factor = higher dequant/gather ALU overhead at large batch B
    eff_int4_compute: float     # W4A16 bitwise unpack + GEMM efficiency
    eff_vq_sram_compute: float  # SRAM-resident E8P 8-bit codebook gather + add efficiency
    eff_aqlm_compute: float     # Large 16-bit codebook gather + bank-conflict efficiency
    eff_tmac_compute: float     # T-MAC activation-LUT GEMV efficiency
    # Per-layer fixed launch / kernel overhead (us)
    kernel_overhead_us: float


H100_SXM5 = HardwareTarget(
    name="H100-SXM5-80GB",
    is_gpu=True,
    hbm_bw_gbs=2850.0,
    l2_bw_gbs=5200.0,
    sram_cap_bytes=65536,       # 64 KB active codebook SMEM budget
    peak_fp16_tflops=750.0,
    eff_int4_compute=0.82,
    eff_vq_sram_compute=0.38,   # Codebook gather + residual add limits large-B Tensor Core pipe
    eff_aqlm_compute=0.14,      # 16-bit scatter/gather + bank conflicts
    eff_tmac_compute=0.18,      # LUT GEMV does not saturate Tensor Cores at large B
    kernel_overhead_us=4.0,
)

B200_SXM = HardwareTarget(
    name="B200-SXM-192GB",
    is_gpu=True,
    hbm_bw_gbs=6800.0,
    l2_bw_gbs=11000.0,
    sram_cap_bytes=65536,       # 64 KB active codebook SMEM budget
    peak_fp16_tflops=1700.0,
    eff_int4_compute=0.84,
    eff_vq_sram_compute=0.36,
    eff_aqlm_compute=0.13,
    eff_tmac_compute=0.16,
    kernel_overhead_us=3.5,
)

AVX512_CPU = HardwareTarget(
    name="AVX512-Server-CPU",
    is_gpu=False,
    hbm_bw_gbs=240.0,           # Effective DDR5 8-channel bandwidth
    l2_bw_gbs=950.0,
    sram_cap_bytes=32768,       # 32 KB L1d cache per core
    peak_fp16_tflops=8.0,       # Effective AVX-512 / AMX FP16 throughput
    eff_int4_compute=0.72,
    eff_vq_sram_compute=0.45,
    eff_aqlm_compute=0.12,
    eff_tmac_compute=0.68,      # T-MAC vpshufb LUT shines on AVX-512 at small B
    kernel_overhead_us=2.0,
)

ALL_TARGETS: tuple[HardwareTarget, ...] = (H100_SXM5, B200_SXM, AVX512_CPU)


def codebook_table_bytes(bitwidth: int, group_dim: int = 8, num_codebooks: int = 1, elem_bytes: int = 2) -> int:
    """Exact codebook table footprint in bytes: num_codebooks * 2^{b_c} * d_g * elem_bytes."""
    return num_codebooks * (1 << bitwidth) * group_dim * elem_bytes


def fits_sram_residency(
    bitwidth: int,
    sram_cap_bytes: int,
    group_dim: int = 8,
    num_codebooks: int = 1,
    elem_bytes: int = 2,
) -> bool:
    """True iff the codebook table fits strictly inside the target SRAM/L1d budget."""
    return codebook_table_bytes(bitwidth, group_dim, num_codebooks, elem_bytes) <= sram_cap_bytes


@dataclass(frozen=True)
class KernelLatency:
    """Analytical decode latency breakdown for one linear projection (M x K) at batch B."""

    method: str
    target_name: str
    batch_size: int
    bpw: float
    codebook_bytes: int
    sram_resident: bool
    mem_time_us: float
    compute_time_us: float
    hadamard_time_us: float
    total_time_us: float
    effective_bw_gbs: float
    used_fallback: bool


def evaluate_decode_kernel(
    method: str,
    target: HardwareTarget,
    batch_size: int,
    m_out: int = 14336,
    k_in: int = 4096,
) -> KernelLatency:
    """Roofline + cache-residency decode latency for linear layer (m_out x k_in)."""
    num_weights = m_out * k_in
    act_bytes = 2.0 * batch_size * (k_in + m_out)  # FP16 input + output activations
    flops = 2.0 * batch_size * num_weights

    # Default parameters per method
    used_fallback = False
    hadamard_us = 0.0
    if method == "fp16_dense":
        bpw = 16.0
        cb_bytes = 0
        sram_resident = True
        weight_bytes = num_weights * (bpw / 8.0)
        miss_bytes = 0.0
        eff_tflops = target.peak_fp16_tflops
    elif method == "w4a16_int4":
        # 4-bit weight + FP16 scale/zero per 128 weights = 4.25 bpw
        bpw = 4.25
        cb_bytes = 0
        sram_resident = True
        weight_bytes = num_weights * (bpw / 8.0)
        miss_bytes = 0.0
        eff_tflops = target.peak_fp16_tflops * target.eff_int4_compute
    elif method == "tmac_lut":
        # 2-bit weights + per-group scales (~2.125 bpw) + activation LUT build
        bpw = 2.125
        cb_bytes = 4096  # Small 16-entry LUT per 4-weight activation slice fits in registers/L1d
        sram_resident = True
        weight_bytes = num_weights * (bpw / 8.0)
        # Activation LUT build overhead grows linearly with B
        miss_bytes = 0.0
        eff_tflops = target.peak_fp16_tflops * target.eff_tmac_compute
    elif method == "aqlm_2x16":
        # AQLM 2x16-bit with d_g=16 (2.0 bpw) or d_g=8 (4.0 bpw); here d_g=8 -> 2048 KB table
        # Even at d_g=8, 2 codebooks x 65536 x 8 x 2B = 2048 KB >> 64 KB SMEM / 32 KB L1d
        bpw = 4.0
        cb_bytes = codebook_table_bytes(bitwidth=16, group_dim=8, num_codebooks=2, elem_bytes=2)
        sram_resident = cb_bytes <= target.sram_cap_bytes
        weight_bytes = num_weights * (bpw / 8.0)
        # Non-resident random 16-bit codebook gather: each 8-weight group performs 2 random
        # 64B cache-line fetches from L2/HBM (fraction leaking to HBM proportional to overflow)
        num_groups = num_weights / 8.0
        overflow_ratio = min(1.0, max(0.0, 1.0 - target.sram_cap_bytes / float(cb_bytes)))
        # Random 64B line fetch per lookup, 35% misses L2 to HBM on GPU / 50% on CPU
        hbm_miss_frac = 0.35 if target.is_gpu else 0.50
        miss_bytes = num_groups * 2.0 * 64.0 * overflow_ratio * hbm_miss_frac
        eff_tflops = target.peak_fp16_tflops * target.eff_aqlm_compute
    elif method in ("e8p_sram_vecq_nofallback", "e8p_sram_vecq"):
        # Structured E8P / 2-stage 8-bit residual codebook: 2 * 256 * 8 * 2B = 8 KB total
        # Strictly resident in 32 KB L1d and 64 KB SMEM; (8+8)/8 = 2.0 bpw + 0.004 channel scale
        bpw = 2.004
        cb_bytes = codebook_table_bytes(bitwidth=8, group_dim=8, num_codebooks=2, elem_bytes=2)
        sram_resident = cb_bytes <= target.sram_cap_bytes
        weight_bytes = num_weights * (bpw / 8.0)
        miss_bytes = 0.0
        eff_tflops = target.peak_fp16_tflops * target.eff_vq_sram_compute
        # Fused Walsh-Hadamard RHT on activations: O(B * K * log2(K)) ops (~12 * B * K)
        hadamard_flops = 12.0 * batch_size * k_in
        hadamard_us = (hadamard_flops / (target.peak_fp16_tflops * 0.25 * 1e12)) * 1e6
    else:
        raise ValueError(f"Unknown method: {method}")

    # Roofline time (microseconds)
    total_hbm_bytes = weight_bytes + act_bytes + miss_bytes + (cb_bytes if not sram_resident else 0.0)
    mem_time_us = (total_hbm_bytes / (target.hbm_bw_gbs * 1e9)) * 1e6
    compute_time_us = (flops / (eff_tflops * 1e12)) * 1e6
    total_us = target.kernel_overhead_us + max(mem_time_us, compute_time_us) + hadamard_us

    # Batch-aware fallback for E8P-SRAM-VecQ past crossover B*
    if method == "e8p_sram_vecq":
        w4 = evaluate_decode_kernel("w4a16_int4", target, batch_size, m_out=m_out, k_in=k_in)
        if w4.total_time_us < total_us:
            return KernelLatency(
                method="e8p_sram_vecq",
                target_name=target.name,
                batch_size=batch_size,
                bpw=w4.bpw,
                codebook_bytes=cb_bytes,
                sram_resident=sram_resident,
                mem_time_us=w4.mem_time_us,
                compute_time_us=w4.compute_time_us,
                hadamard_time_us=0.0,
                total_time_us=w4.total_time_us,
                effective_bw_gbs=w4.effective_bw_gbs,
                used_fallback=True,
            )

    eff_bw = (weight_bytes / (total_us * 1e-6)) / 1e9
    return KernelLatency(
        method=method,
        target_name=target.name,
        batch_size=batch_size,
        bpw=bpw,
        codebook_bytes=cb_bytes,
        sram_resident=sram_resident,
        mem_time_us=mem_time_us,
        compute_time_us=compute_time_us,
        hadamard_time_us=hadamard_us,
        total_time_us=total_us,
        effective_bw_gbs=eff_bw,
        used_fallback=used_fallback,
    )


def find_batch_crossover(
    target: HardwareTarget,
    m_out: int = 14336,
    k_in: int = 4096,
    max_batch: int = 512,
) -> int:
    """Exact smallest batch size B* where W4A16 beats pure E8P-SRAM-VecQ (no fallback)."""
    for b in range(1, max_batch + 1):
        vq = evaluate_decode_kernel("e8p_sram_vecq_nofallback", target, b, m_out=m_out, k_in=k_in)
        w4 = evaluate_decode_kernel("w4a16_int4", target, b, m_out=m_out, k_in=k_in)
        if w4.total_time_us <= vq.total_time_us:
            return b
    return max_batch
