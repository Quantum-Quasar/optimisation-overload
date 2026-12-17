"""Fused Online FWHT + OCP MXFP4 Quantization Triton Kernel Skeleton & CPU Reference.

Why fuse FWHT + MXFP4 quantization into a single kernel?
------------------------------------------------------
Unfused execution performs two memory-bound HBM passes over activations/gradients
(shape [M, K], BF16 = 2 bytes/elem):
  1. FWHT kernel:     reads 2*M*K bytes, writes 2*M*K bytes  (4*M*K bytes)
  2. MXFP4 quant:     reads 2*M*K bytes, writes 0.53*M*K     (2.53*M*K bytes)
  Total unfused HBM traffic: ~6.53 * M * K bytes.

Fusing block-32 Rademacher-FWHT + E8M0 scaling + FP4 E2M1 (RTNE or Philox SR)
+ 2-nibble uint8 packing into a single Triton program reduces HBM traffic to:
  - Read:  2.0 * M * K bytes (BF16 input)
  - Write: 0.5 * M * K bytes (packed FP4) + (1/32) * M * K bytes (E8M0 scales)
  Total fused HBM traffic: ~2.53 * M * K bytes (~2.58x HBM bandwidth reduction).

The kernel below is designed for Hopper/Blackwell GPUs (`BLOCK_K = 32` aligned to
OCP MXFP4 block size 32) and degrades gracefully when `triton` is not installed so
the CPU reference implementation and bit-packing layout can be unit-tested locally.
"""

from __future__ import annotations

import numpy as np

from mxfp4_sim import (
    FP4_E2M1_POS_LEVELS,
    MX_BLOCK_SIZE,
    decode_fp4_e2m1,
    make_rademacher_signs,
    quantize_dequantize_mxfp4,
    rht,
    unpack_mxfp4,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def fused_fwht_mxfp4_quant_kernel(
        x_ptr,          # [M, K] BF16/FP32 input tensor
        h_ptr,          # [32, 32] pre-scaled orthogonal Hadamard matrix (1/sqrt(32) * H_32)
        signs_ptr,      # [K] Rademacher signs in {-1.0, +1.0}
        out_q_ptr,      # [M, K // 2] uint8 packed FP4 E2M1 (lo | (hi << 4))
        out_s_ptr,      # [M, K // 32] uint8 E8M0 shared exponents
        M,
        K,
        stride_xm,
        stride_xk,
        stride_qm,
        stride_qk,
        stride_sm,
        stride_sk,
        prng_seed,      # uint64/int64 seed for Philox stochastic rounding
        USE_SR: tl.constexpr,
        USE_CEIL_SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,  # Must be 32 (OCP MXFP4 block size)
    ):
        """Fused tile-level Rademacher-FWHT + OCP MXFP4 quantizer (BLOCK_K = 32)."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_k = offs_k < K
        mask = mask_m[:, None] & mask_k[None, :]

        # 1. Load [BLOCK_M, 32] tile from HBM -> registers/SRAM
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        # 2. Apply Rademacher sign flips + block-32 Hadamard transform in SRAM/registers.
        #    Note: For BLOCK_K=32, a small [BLOCK_M, 32] @ [32, 32] matmul maps directly
        #    to Tensor Core / FMA pipelines without warp-shuffle register spills, while
        #    an unrolled 5-stage butterfly can replace H_32 on scalar/SIMD units.
        signs = tl.load(signs_ptr + offs_k, mask=mask_k, other=1.0).to(tl.float32)
        x = x * signs[None, :]

        h_offs = tl.arange(0, BLOCK_K)
        h_mat = tl.load(h_ptr + h_offs[:, None] * BLOCK_K + h_offs[None, :]).to(tl.float32)
        x_rot = tl.dot(x, h_mat)  # [BLOCK_M, 32]

        # 3. Compute per-row (block-32) amax and E8M0 shared exponent
        amax = tl.max(tl.abs(x_rot), axis=1)  # [BLOCK_M]
        is_zero = amax == 0.0
        safe_amax = tl.where(is_zero, 1.0, amax)
        if USE_CEIL_SCALE:
            # Zero-clipping scale: exp = ceil(log2(amax / 6.0))
            exp_f = tl.ceil(tl.log2(safe_amax / 6.0))
        else:
            # OCP MX v1.0 Sec 6.3 floor scale: exp = floor(log2(amax)) - 2
            exp_f = tl.floor(tl.log2(safe_amax)) - 2.0

        exp_i = tl.clamp(exp_f.to(tl.int32), -127, 127)
        exp_i = tl.where(is_zero, 0, exp_i)
        e8m0_code = (exp_i + 127).to(tl.uint8)
        scale = tl.exp2(exp_i.to(tl.float32))  # Exact power of 2
        inv_scale = tl.exp2((-exp_i).to(tl.float32))

        # 4. Scale and quantize to FP4 E2M1 (sign bit + 3-bit magnitude index)
        v = x_rot * inv_scale[:, None]
        sign_bit = (v < 0.0).to(tl.uint8)
        av = tl.minimum(tl.abs(v), 6.0)

        if USE_SR:
            # Hardware Philox PRNG uniform noise in [0, 1)
            elem_id = offs_m[:, None] * K + offs_k[None, :]
            u = tl.rand(prng_seed, elem_id)

            # Piecewise linear bracket probabilities across E2M1 intervals:
            # [0, 0.5), [0.5, 1.0), [1.0, 1.5), [1.5, 2.0), [2.0, 3.0), [3.0, 4.0), [4.0, 6.0]
            lo_idx = tl.zeros_like(sign_bit)
            lo_val = tl.zeros_like(av)
            width = tl.full_like(av, 0.5)

            lo_idx = tl.where(av >= 0.5, 1, lo_idx)
            lo_val = tl.where(av >= 0.5, 0.5, lo_val)
            lo_idx = tl.where(av >= 1.0, 2, lo_idx)
            lo_val = tl.where(av >= 1.0, 1.0, lo_val)
            lo_idx = tl.where(av >= 1.5, 3, lo_idx)
            lo_val = tl.where(av >= 1.5, 1.5, lo_val)
            lo_idx = tl.where(av >= 2.0, 4, lo_idx)
            lo_val = tl.where(av >= 2.0, 2.0, lo_val)
            width = tl.where(av >= 2.0, 1.0, width)
            lo_idx = tl.where(av >= 3.0, 5, lo_idx)
            lo_val = tl.where(av >= 3.0, 3.0, lo_val)
            lo_idx = tl.where(av >= 4.0, 6, lo_idx)
            lo_val = tl.where(av >= 4.0, 4.0, lo_val)
            width = tl.where(av >= 4.0, 2.0, width)

            prob_up = (av - lo_val) / width
            mag_idx = tl.where(u < prob_up, lo_idx + 1, lo_idx).to(tl.uint8)
        else:
            # Exact RTNE thresholds (even indices 0, 2, 4, 6 win ties)
            mag_idx = tl.zeros_like(sign_bit)
            mag_idx = tl.where(av > 0.25, 1, mag_idx)
            mag_idx = tl.where(av >= 0.75, 2, mag_idx)
            mag_idx = tl.where(av > 1.25, 3, mag_idx)
            mag_idx = tl.where(av >= 1.75, 4, mag_idx)
            mag_idx = tl.where(av > 2.50, 5, mag_idx)
            mag_idx = tl.where(av >= 3.50, 6, mag_idx)
            mag_idx = tl.where(av > 5.00, 7, mag_idx)

        codes = (sign_bit << 3) | mag_idx  # [BLOCK_M, 32] uint8 in 0..15

        # 5. Pack pairs of 4-bit nibbles into [BLOCK_M, 16] uint8 bytes
        codes_pairs = tl.reshape(codes, (BLOCK_M, BLOCK_K // 2, 2))
        lo_nib, hi_nib = tl.split(codes_pairs)
        packed = lo_nib | (hi_nib << 4)

        # 6. Store packed MXFP4 nibbles and E8M0 block scales to HBM
        offs_q = pid_k * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
        mask_q = mask_m[:, None] & (offs_q[None, :] < (K // 2))
        tl.store(
            out_q_ptr + offs_m[:, None] * stride_qm + offs_q[None, :] * stride_qk,
            packed,
            mask=mask_q,
        )
        tl.store(
            out_s_ptr + offs_m * stride_sm + pid_k * stride_sk,
            e8m0_code,
            mask=mask_m,
        )


def fused_fwht_mxfp4_reference(
    x: np.ndarray,
    signs: np.ndarray | None = None,
    use_sr: bool = True,
    scale_mode: str = "ceil_max",
    hadamard_block_size: int = MX_BLOCK_SIZE,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact CPU reference matching `fused_fwht_mxfp4_quant_kernel` layout.

    Args:
        x: Input matrix of shape (M, K), where K is a multiple of 32.
        signs: Optional Rademacher sign vector of shape (K,).
        use_sr: True for Stochastic Rounding, False for RTNE.
        scale_mode: "ceil_max" or "ocp_floor".
        hadamard_block_size: Block size for FWHT (default 32).
        seed: PRNG seed for SR.

    Returns:
        x_hat_rot: Dequantized rotated tensor (M, K) float32.
        packed: Packed uint8 MXFP4 nibbles of shape (M, K // 2).
        e8m0_scales: uint8 E8M0 shared exponents of shape (M, K // 32).
    """
    x32 = np.asarray(x, dtype=np.float32)
    if x32.ndim != 2 or x32.shape[1] % MX_BLOCK_SIZE != 0:
        raise ValueError(f"Expected 2D input with K % 32 == 0, got {x32.shape}")

    if signs is None:
        signs = make_rademacher_signs(x32.shape[1], seed=seed)

    x_rot = rht(x32, signs=signs, block_size=hadamard_block_size)
    rng = np.random.default_rng(seed) if use_sr else None
    x_hat_rot, packed, e8m0_scales = quantize_dequantize_mxfp4(
        x_rot,
        rounding="sr" if use_sr else "rtne",
        scale_mode=scale_mode,
        block_size=MX_BLOCK_SIZE,
        rng=rng,
        return_packed=True,
    )
    return x_hat_rot, packed, e8m0_scales


def dequantize_packed_mxfp4(packed: np.ndarray, e8m0_scales: np.ndarray) -> np.ndarray:
    """Reconstruct float32 tensor from packed uint8 nibbles and E8M0 block-32 scales."""
    codes = unpack_mxfp4(packed)
    vals = decode_fp4_e2m1(codes)
    m, k = vals.shape
    blocks = vals.reshape(m, k // MX_BLOCK_SIZE, MX_BLOCK_SIZE)
    exps = e8m0_scales.astype(np.int32) - 127
    scales = np.ldexp(np.ones_like(exps, dtype=np.float32), exps)[..., None]
    return (blocks * scales).reshape(m, k)
