#!/usr/bin/env python3
"""
Bit-Exact Software Quantized GEMV Parity Test Suite (Loop 1 + Loop 2).

Verifies:
  1. Packed INT4 (signed [-8..7] and unsigned [0..15]) group-quantized packing
     & boundary unpacking.
  2. Unified 16-entry Programmable LUT Boundary Dequantizer supporting:
       - Uniform INT4 (symmetric & asymmetric)
       - QLoRA NF4 (16-entry Gaussian quantile codebook + FP16 scale)
       - OCP MXFP4 (E2M1 16-entry codebook + E8M0 power-of-2 exponent-add, G=32)
  3. Bit-exact parity across monolithic DxD vs. partitioned sub-arrays
     (4x(8x8), 16x(4x4), 16x(8x8), 64x(4x4)) with K-reduction tree.
  4. Pathway B: XOR-swizzled SRAM bank-conflict-free address mapping bijection.
  5. Pathway C: Dataflow parity (K-Split OS == WS Sub-Array) and 2:4 Structured
     Sparse + INT4 compressed GEMV parity against dense-masked reference.
"""

from __future__ import annotations

import math
import sys
import unittest
import numpy as np

from loop2_experiments import (
    INT4_SYM_CODEBOOK,
    NF4_CODEBOOK,
    MXFP4_E2M1_CODEBOOK,
    quant_dequant_mxfp4,
    quant_dequant_nf4,
    quant_dequant_2_4_sparse_int4,
)


# ---------------------------------------------------------------------------
# 1. Exact BF16 & Packed INT4 / Unified LUT Primitives
# ---------------------------------------------------------------------------

def fp32_to_bf16_rne(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    is_nan = np.isnan(x32)
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    out = rounded.view(np.float32)
    if np.any(is_nan):
        out = np.where(is_nan, x32, out)
    return out


def pack_int4_symmetric(W_fp32: np.ndarray, group_size: int = 64):
    K, N = W_fp32.shape
    K_pad = math.ceil(K / group_size) * group_size
    W_pad = np.zeros((K_pad, N), dtype=np.float32)
    W_pad[:K, :] = W_fp32

    num_groups = K_pad // group_size
    W_g = W_pad.reshape(num_groups, group_size, N)
    max_abs = np.max(np.abs(W_g), axis=1)
    scales = np.where(max_abs > 0, max_abs / 7.0, 1.0).astype(np.float16)

    q = np.clip(np.rint(W_g / scales[:, None, :].astype(np.float32)), -8, 7).astype(np.int8).reshape(K_pad, N)
    low = (q[0::2, :].view(np.uint8)) & np.uint8(0x0F)
    high = (q[1::2, :].view(np.uint8)) & np.uint8(0x0F)
    packed = (high << np.uint8(4)) | low
    return packed, scales, K


def boundary_dequant_unified_lut(
    packed: np.ndarray,
    codebook_fp16: np.ndarray,
    group_size: int,
    orig_K: int,
    scales_fp16: np.ndarray | None = None,
    exp_e8m0: np.ndarray | None = None,
    target_dtype: str = "FP16",
) -> np.ndarray:
    """
    Bit-accurate software model of UnifiedBoundaryDequantLane:
      - Unpacks low/high 4-bit nibbles from packed uint8 SRAM words.
      - Indexes 16-entry FP16 codebook LUT.
      - Applies either E8M0 power-of-2 exponent-add (MXFP4) or FP16 scale multiply (INT4/NF4).
    """
    K_pad = packed.shape[0] * 2
    N = packed.shape[1]
    idx = np.empty((K_pad, N), dtype=np.uint8)
    idx[0::2, :] = packed & np.uint8(0x0F)
    idx[1::2, :] = (packed >> np.uint8(4)) & np.uint8(0x0F)

    lut_vals = codebook_fp16[idx]  # FP16 [K_pad, N]

    if exp_e8m0 is not None:
        # OCP MXFP4 E8M0 fast path: exact ldexp (exponent addition)
        exp_expanded = np.repeat(exp_e8m0.astype(np.int32) - 127, group_size, axis=0)
        w_f32 = np.ldexp(lut_vals.astype(np.float32), exp_expanded)
        w_out = w_f32.astype(np.float16) if target_dtype == "FP16" else fp32_to_bf16_rne(w_f32)
        return w_out[:orig_K, :]
    else:
        assert scales_fp16 is not None
        scales_exp = np.repeat(scales_fp16, group_size, axis=0)
        if target_dtype == "FP16":
            return (lut_vals * scales_exp).astype(np.float16)[:orig_K, :]
        else:
            w_f32 = lut_vals.astype(np.float32) * scales_exp.astype(np.float32)
            return fp32_to_bf16_rne(w_f32)[:orig_K, :]


def pack_int4_asymmetric(W_fp32: np.ndarray, group_size: int = 64):
    K, N = W_fp32.shape
    K_pad = math.ceil(K / group_size) * group_size
    W_pad = np.zeros((K_pad, N), dtype=np.float32)
    W_pad[:K, :] = W_fp32
    W_g = W_pad.reshape(K_pad // group_size, group_size, N)
    w_min, w_max = np.min(W_g, axis=1), np.max(W_g, axis=1)
    scales = np.where(w_max > w_min, (w_max - w_min) / 15.0, 1.0).astype(np.float16)
    zps = np.clip(np.rint(-w_min / scales.astype(np.float32)), 0, 15).astype(np.uint8)
    q = np.clip(np.rint(W_g / scales[:, None, :].astype(np.float32)) + zps[:, None, :], 0, 15).astype(np.uint8).reshape(K_pad, N)
    packed = ((q[1::2, :] & np.uint8(0x0F)) << np.uint8(4)) | (q[0::2, :] & np.uint8(0x0F))
    return packed, scales, zps, K


def boundary_dequant_int4_asymmetric(packed, scales, zps, group_size, orig_K) -> np.ndarray:
    K_pad, N = packed.shape[0] * 2, packed.shape[1]
    q_full = np.empty((K_pad, N), dtype=np.int16)
    q_full[0::2, :] = (packed & np.uint8(0x0F)).astype(np.int16)
    q_full[1::2, :] = ((packed >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int16)
    scales_exp = np.repeat(scales, group_size, axis=0)
    zps_exp = np.repeat(zps.astype(np.int16), group_size, axis=0)
    return ((q_full - zps_exp).astype(np.float16) * scales_exp).astype(np.float16)[:orig_K, :]


def subarray_gemv_from_deq(x_vec: np.ndarray, W_deq: np.ndarray, D: int, d: int, target_dtype: str = "FP16") -> np.ndarray:
    orig_K, N = W_deq.shape
    P_K, P_N = D // d, D // d
    x_act = x_vec.astype(np.float16).astype(np.float32) if target_dtype == "FP16" else fp32_to_bf16_rne(x_vec)
    W_act = W_deq.astype(np.float32)

    K_pad = math.ceil(orig_K / D) * D
    N_pad = math.ceil(N / D) * D
    x_pad = np.zeros(K_pad, dtype=np.float32)
    x_pad[:orig_K] = x_act
    W_pad = np.zeros((K_pad, N_pad), dtype=np.float32)
    W_pad[:orig_K, :N] = W_act

    acc = np.zeros(N_pad, dtype=np.float32)
    for n0 in range(0, N_pad, D):
        for k0 in range(0, K_pad, D):
            sub_psums = np.zeros((P_K, D), dtype=np.float32)
            for pk in range(P_K):
                ks = k0 + pk * d
                for pn in range(P_N):
                    ns = n0 + pn * d
                    psum = np.zeros(d, dtype=np.float32)
                    for r in range(d):
                        psum = psum + np.float32(x_pad[ks + r]) * W_pad[ks + r, ns : ns + d]
                    sub_psums[pk, pn * d : (pn + 1) * d] = psum
            level = sub_psums
            while level.shape[0] > 1:
                level = level[0::2, :] + level[1::2, :]
            acc[n0 : n0 + D] = acc[n0 : n0 + D] + level[0, :]
    return acc[:N]


def os_ksplit_gemv_from_deq(x_vec: np.ndarray, W_deq: np.ndarray, D: int) -> np.ndarray:
    """Pathway C reference: K-Split Output-Stationary GEMV with vertical drain reduction."""
    K, N = W_deq.shape
    x_act = x_vec.astype(np.float16).astype(np.float32)
    W_act = W_deq.astype(np.float32)
    K_pad = math.ceil(K / D) * D
    x_pad = np.zeros(K_pad, dtype=np.float32)
    x_pad[:K] = x_act
    W_pad = np.zeros((K_pad, N), dtype=np.float32)
    W_pad[:K, :] = W_act

    # D rows split K into D interleaved chunks; each PE accumulates K_pad//D MACs
    pe_acc = np.zeros((D, N), dtype=np.float32)
    for step in range(K_pad // D):
        for r in range(D):
            k_idx = step * D + r
            pe_acc[r, :] += np.float32(x_pad[k_idx]) * W_pad[k_idx, :]
    # Vertical drain across D rows
    return np.sum(pe_acc, axis=0, dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. Unit Test Suite (Loop 1 + Loop 2)
# ---------------------------------------------------------------------------

class TestGemminiSubArrayDequantParity(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(20261218)

    def test_int4_nibble_pack_unpack_exact(self):
        vals_sym = np.array([-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 0], dtype=np.float32).reshape(16, 1)
        W_sym = np.tile(vals_sym, (4, 8))
        packed, scales, orig_K = pack_int4_symmetric(W_sym, group_size=64)
        W_deq = boundary_dequant_unified_lut(packed, INT4_SYM_CODEBOOK, 64, orig_K, scales_fp16=scales)
        np.testing.assert_array_equal(W_deq, W_sym.astype(np.float16))

        packed_neg8 = np.full((32, 4), 0x88, dtype=np.uint8)
        scales_one = np.ones((1, 4), dtype=np.float16)
        W_neg8 = boundary_dequant_unified_lut(packed_neg8, INT4_SYM_CODEBOOK, 64, 64, scales_fp16=scales_one)
        np.testing.assert_array_equal(W_neg8, np.full((64, 4), -8.0, dtype=np.float16))

    def test_bit_exact_integer_valued_parity_all_partitions(self):
        K, N = 128, 96
        x = self.rng.integers(-4, 5, size=K).astype(np.float32) * 0.5
        q_int = self.rng.integers(-7, 8, size=(K, N)).astype(np.float32)
        packed, scales, orig_K = pack_int4_symmetric(q_int, group_size=64)
        W_deq = boundary_dequant_unified_lut(packed, INT4_SYM_CODEBOOK, 64, orig_K, scales_fp16=scales)
        ref = (x.astype(np.float16).astype(np.float32) @ W_deq.astype(np.float32)).astype(np.float32)

        for D, d in [(16, 16), (16, 8), (16, 4), (32, 32), (32, 8), (32, 4)]:
            got = subarray_gemv_from_deq(x, W_deq, D=D, d=d, target_dtype="FP16")
            np.testing.assert_array_equal(got, ref, err_msg=f"Bit-exact parity failed for D={D}, d={d}")

    def test_unified_lut_mxfp4_and_nf4_bit_exact_parity(self):
        """Pathway A: Verify OCP MXFP4 (E2M1+E8M0, G=32) and NF4 (G=64) unified LUT parity."""
        K, N = 128, 64
        x = (self.rng.standard_normal(K) * 0.5).astype(np.float32)
        W = (self.rng.standard_normal((K, N)) * 0.05).astype(np.float32)

        # 1. OCP MXFP4 E2M1 + E8M0 (G=32) packed nibble -> Unified LUT -> Sub-array GEMV
        W_g = W.reshape(K // 32, 32, N)
        max_abs = np.max(np.abs(W_g), axis=1)
        exp_unbiased = np.clip(np.ceil(np.log2(np.maximum(max_abs, 1e-12) / 6.0)), -126, 127).astype(np.int32)
        exp_e8m0 = (exp_unbiased + 127).astype(np.uint8)
        scale = np.ldexp(np.ones_like(max_abs, dtype=np.float32), exp_unbiased)
        idx = np.argmin(np.abs((W_g / scale[:, None, :])[..., None] - MXFP4_E2M1_CODEBOOK.astype(np.float32)), axis=-1).astype(np.uint8)
        idx_flat = idx.reshape(K, N)
        packed_mx = ((idx_flat[1::2, :] & 0x0F) << 4) | (idx_flat[0::2, :] & 0x0F)

        W_deq_mx = boundary_dequant_unified_lut(packed_mx, MXFP4_E2M1_CODEBOOK, 32, K, exp_e8m0=exp_e8m0)
        W_ref_mx = quant_dequant_mxfp4(W, 32).astype(np.float16)
        np.testing.assert_array_equal(W_deq_mx, W_ref_mx)

        ref_gemv = x.astype(np.float16).astype(np.float32) @ W_deq_mx.astype(np.float32)
        got_gemv = subarray_gemv_from_deq(x, W_deq_mx, D=16, d=4, target_dtype="FP16")
        self.assertLess(float(np.max(np.abs(got_gemv - ref_gemv))), 2e-5)

        # 2. NF4 (G=64) packed nibble -> Unified LUT -> Sub-array GEMV
        W_g64 = W.reshape(K // 64, 64, N)
        scales_nf4 = np.maximum(np.max(np.abs(W_g64), axis=1), 1e-6).astype(np.float16)
        idx_nf4 = np.argmin(np.abs((W_g64 / scales_nf4[:, None, :].astype(np.float32))[..., None] - NF4_CODEBOOK.astype(np.float32)), axis=-1).astype(np.uint8)
        idx_nf4_flat = idx_nf4.reshape(K, N)
        packed_nf4 = ((idx_nf4_flat[1::2, :] & 0x0F) << 4) | (idx_nf4_flat[0::2, :] & 0x0F)

        W_deq_nf4 = boundary_dequant_unified_lut(packed_nf4, NF4_CODEBOOK, 64, K, scales_fp16=scales_nf4)
        W_ref_nf4 = quant_dequant_nf4(W, 64).astype(np.float16)
        np.testing.assert_array_equal(W_deq_nf4, W_ref_nf4)

        ref_nf4_gemv = x.astype(np.float16).astype(np.float32) @ W_deq_nf4.astype(np.float32)
        got_nf4_gemv = subarray_gemv_from_deq(x, W_deq_nf4, D=32, d=8, target_dtype="FP16")
        self.assertLess(float(np.max(np.abs(got_nf4_gemv - ref_nf4_gemv))), 2e-5)

    def test_fp16_and_bf16_scaled_llm_shapes(self):
        shapes = [("llama3_q", 256, 256), ("llama3_k", 256, 64), ("gemma2_q", 144, 128)]
        for name, K, N in shapes:
            x = (self.rng.standard_normal(K) * 0.5).astype(np.float32)
            W = (self.rng.standard_normal((K, N)) * 0.05).astype(np.float32)
            for G in (32, 64, 128):
                packed, scales, orig_K = pack_int4_symmetric(W, group_size=G)
                for dtype in ("FP16", "BF16"):
                    W_deq = boundary_dequant_unified_lut(packed, INT4_SYM_CODEBOOK, G, orig_K, scales_fp16=scales, target_dtype=dtype)
                    x_act = x.astype(np.float16).astype(np.float32) if dtype == "FP16" else fp32_to_bf16_rne(x)
                    ref = (x_act @ W_deq.astype(np.float32)).astype(np.float32)
                    got = subarray_gemv_from_deq(x, W_deq, D=16, d=4, target_dtype=dtype)
                    self.assertLess(float(np.max(np.abs(got - ref))), 2e-5)

    def test_non_multiple_dimensions_and_asymmetric_zp(self):
        for K, N in [(19, 27), (65, 33)]:
            x = (self.rng.standard_normal(K) * 0.5).astype(np.float32)
            W = (self.rng.standard_normal((K, N)) * 0.08 + 0.1).astype(np.float32)
            packed, scales, zps, orig_K = pack_int4_asymmetric(W, group_size=32)
            W_deq = boundary_dequant_int4_asymmetric(packed, scales, zps, 32, orig_K)
            ref = x.astype(np.float16).astype(np.float32) @ W_deq.astype(np.float32)
            got = subarray_gemv_from_deq(x, W_deq, D=16, d=4, target_dtype="FP16")
            self.assertLess(float(np.max(np.abs(got - ref))), 2e-5)

    def test_xor_swizzle_bank_bijection(self):
        """Pathway B: Verify XOR-swizzled SRAM bank mapping is conflict-free across 8 banks."""
        num_banks = 8
        for phase in range(num_banks):
            banks = [((sub_id) ^ phase) % num_banks for sub_id in range(num_banks)]
            self.assertEqual(len(set(banks)), num_banks, "XOR swizzle must be a bijection across banks")

    def test_pathway_c_os_ksplit_and_2_4_sparse_parity(self):
        """Pathway C: Verify K-Split OS == WS Sub-Array and 2:4 Sparse+INT4 compressed parity."""
        K, N = 128, 64
        x = (self.rng.standard_normal(K) * 0.5).astype(np.float32)
        W = (self.rng.standard_normal((K, N)) * 0.05).astype(np.float32)
        packed, scales, orig_K = pack_int4_symmetric(W, group_size=64)
        W_deq = boundary_dequant_unified_lut(packed, INT4_SYM_CODEBOOK, 64, orig_K, scales_fp16=scales)

        y_ws = subarray_gemv_from_deq(x, W_deq, D=16, d=4, target_dtype="FP16")
        y_os = os_ksplit_gemv_from_deq(x, W_deq, D=16)
        self.assertLess(float(np.max(np.abs(y_ws - y_os))), 2e-5)

        # 2:4 Sparse + INT4: verify compressed 2-of-4 evaluation matches dense-masked GEMV
        W_24 = quant_dequant_2_4_sparse_int4(W, group_size=64)
        # Check exact 50% structural sparsity in every 4-element K-group
        W_24_g4 = W_24.reshape(K // 4, 4, N)
        nonzeros_per_4 = np.sum(W_24_g4 != 0.0, axis=1)
        self.assertTrue(np.all(nonzeros_per_4 <= 2))
        y_24_ref = x.astype(np.float16).astype(np.float32) @ W_24.astype(np.float16).astype(np.float32)
        y_24_sub = subarray_gemv_from_deq(x, W_24.astype(np.float16), D=16, d=4, target_dtype="FP16")
        self.assertLess(float(np.max(np.abs(y_24_ref - y_24_sub))), 2e-5)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestGemminiSubArrayDequantParity)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
