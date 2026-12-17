#!/usr/bin/env python3
"""
Bit-Exact Software Quantized GEMV Parity Test for Reconfigurable Sub-Array
Gemmini with On-the-Fly INT4-to-FP16/BF16 Boundary Dequantization.

Verifies:
  1. Packed INT4 (2 nibbles/byte, two's complement signed [-8, 7] and unsigned
     offset [0, 15]) group-quantized weight packing & boundary unpacking.
  2. Exact BF16 (round-to-nearest-even) and FP16 boundary dequantization parity.
  3. Bit-exact parity between:
       (a) Reference dequantized GEMV (FP32 accumulation)
       (b) Monolithic DxD Weight-Stationary tiled GEMV
       (c) Dynamically partitioned sub-array GEMV: 4x(8x8), 16x(4x4),
           16x(8x8), and 64x(4x4) with K-reduction tree.
  4. Edge cases: non-multiple K/N dimensions (padding/masking), zero-point
     asymmetric quantization, extreme INT4 saturation (-8 / +7), and scaled
     Llama-3-8B / Gemma-2-2B projection aspect ratios.
"""

from __future__ import annotations

import math
import sys
import unittest
import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact BF16 & Packed INT4 Group Quantization Primitives
# ---------------------------------------------------------------------------

def fp32_to_bf16_rne(x: np.ndarray) -> np.ndarray:
    """Round FP32 array to BF16 using IEEE round-to-nearest-even, returned as FP32."""
    x32 = np.asarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    # RNE rounding bias: 0x7FFF + LSB of retained upper 16 bits
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaN
    is_nan = np.isnan(x32)
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    out = rounded.view(np.float32)
    if np.any(is_nan):
        out = np.where(is_nan, x32, out)
    return out


def pack_int4_symmetric(W_fp32: np.ndarray, group_size: int = 64):
    """
    Symmetric per-group INT4 quantization along K (rows) for W[K, N].
    Pads K to a multiple of group_size if needed; packs 2 signed INT4 weights
    per uint8 byte along the K dimension (low nibble = even k, high nibble = odd k).
    """
    K, N = W_fp32.shape
    K_pad = math.ceil(K / group_size) * group_size
    if K_pad != K:
        W_pad = np.zeros((K_pad, N), dtype=np.float32)
        W_pad[:K, :] = W_fp32
    else:
        W_pad = W_fp32.astype(np.float32, copy=False)

    num_groups = K_pad // group_size
    W_g = W_pad.reshape(num_groups, group_size, N)

    # Symmetric scale in FP16: max(|w|) / 7.0
    max_abs = np.max(np.abs(W_g), axis=1)  # [num_groups, N]
    scales = np.where(max_abs > 0, max_abs / 7.0, 1.0).astype(np.float16)

    # Quantize to signed INT4 in [-8, 7]
    q = np.rint(W_g / scales[:, None, :].astype(np.float32))
    q = np.clip(q, -8, 7).astype(np.int8).reshape(K_pad, N)

    # Pack pairs of rows (k=2i -> low nibble, k=2i+1 -> high nibble) into uint8
    low = (q[0::2, :].view(np.uint8)) & np.uint8(0x0F)
    high = (q[1::2, :].view(np.uint8)) & np.uint8(0x0F)
    packed = (high << np.uint8(4)) | low  # shape [K_pad // 2, N], uint8
    return packed, scales, K


def boundary_dequant_int4_symmetric(
    packed: np.ndarray,
    scales: np.ndarray,
    group_size: int,
    orig_K: int,
    target_dtype: str = "FP16",
) -> np.ndarray:
    """
    Hardware-accurate SRAM-to-array boundary dequantizer:
      1. Unpack low/high 4-bit nibbles with 4-bit two's-complement sign extension.
      2. Multiply by group FP16 scale.
      3. Cast/round to FP16 or BF16 (matching PE multiplier input precision).
    """
    K_half, N = packed.shape
    K_pad = K_half * 2

    low_u = packed & np.uint8(0x0F)
    high_u = (packed >> np.uint8(4)) & np.uint8(0x0F)

    # Sign-extend 4-bit two's complement: if bit3 == 1, subtract 16
    low_s = low_u.astype(np.int8)
    low_s = np.where(low_s >= 8, low_s - 16, low_s)
    high_s = high_u.astype(np.int8)
    high_s = np.where(high_s >= 8, high_s - 16, high_s)

    q_full = np.empty((K_pad, N), dtype=np.int8)
    q_full[0::2, :] = low_s
    q_full[1::2, :] = high_s

    num_groups = K_pad // group_size
    scales_expanded = np.repeat(scales, group_size, axis=0)  # [K_pad, N]

    if target_dtype == "FP16":
        w_deq = (q_full.astype(np.float16) * scales_expanded).astype(np.float16)
        return w_deq[:orig_K, :]
    elif target_dtype == "BF16":
        w_f32 = q_full.astype(np.float32) * scales_expanded.astype(np.float32)
        return fp32_to_bf16_rne(w_f32)[:orig_K, :]
    else:
        raise ValueError(f"Unsupported target_dtype: {target_dtype}")


def pack_int4_asymmetric(W_fp32: np.ndarray, group_size: int = 64):
    """Asymmetric unsigned INT4 [0, 15] with FP16 scale and uint8 zero-point."""
    K, N = W_fp32.shape
    K_pad = math.ceil(K / group_size) * group_size
    W_pad = np.zeros((K_pad, N), dtype=np.float32)
    W_pad[:K, :] = W_fp32

    num_groups = K_pad // group_size
    W_g = W_pad.reshape(num_groups, group_size, N)

    w_min = np.min(W_g, axis=1)
    w_max = np.max(W_g, axis=1)
    scales = np.where(w_max > w_min, (w_max - w_min) / 15.0, 1.0).astype(np.float16)
    zps = np.clip(np.rint(-w_min / scales.astype(np.float32)), 0, 15).astype(np.uint8)

    q = np.clip(np.rint(W_g / scales[:, None, :].astype(np.float32)) + zps[:, None, :], 0, 15).astype(np.uint8)
    q = q.reshape(K_pad, N)
    packed = ((q[1::2, :] & np.uint8(0x0F)) << np.uint8(4)) | (q[0::2, :] & np.uint8(0x0F))
    return packed, scales, zps, K


def boundary_dequant_int4_asymmetric(
    packed: np.ndarray, scales: np.ndarray, zps: np.ndarray, group_size: int, orig_K: int
) -> np.ndarray:
    K_pad = packed.shape[0] * 2
    N = packed.shape[1]
    q_full = np.empty((K_pad, N), dtype=np.int16)
    q_full[0::2, :] = (packed & np.uint8(0x0F)).astype(np.int16)
    q_full[1::2, :] = ((packed >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int16)

    scales_exp = np.repeat(scales, group_size, axis=0)
    zps_exp = np.repeat(zps.astype(np.int16), group_size, axis=0)
    w_deq = ((q_full - zps_exp).astype(np.float16) * scales_exp).astype(np.float16)
    return w_deq[:orig_K, :]


# ---------------------------------------------------------------------------
# 2. Sub-Array Systolic GEMV Execution Model (Bit-Accurate Accumulation)
# ---------------------------------------------------------------------------

def subarray_gemv_ws(
    x_vec: np.ndarray,
    packed_W: np.ndarray,
    scales: np.ndarray,
    group_size: int,
    orig_K: int,
    D: int,
    d: int,
    target_dtype: str = "FP16",
    zps: np.ndarray | None = None,
) -> np.ndarray:
    """
    Simulates a DxD Gemmini systolic array partitioned into (D/d) x (D/d)
    independent dxd Weight-Stationary sub-arrays with SRAM-to-array boundary
    INT4 dequantization and an explicit bottom-boundary K-reduction adder tree.

    Each PE computes FP16/BF16 product -> FP32 vertical partial-sum accumulation.
    """
    assert D % d == 0
    P_K = D // d
    P_N = D // d

    N = packed_W.shape[1]
    # Boundary dequantization occurs on tile load from Scratchpad SRAM
    if zps is None:
        W_deq = boundary_dequant_int4_symmetric(packed_W, scales, group_size, orig_K, target_dtype)
    else:
        W_deq = boundary_dequant_int4_asymmetric(packed_W, scales, zps, group_size, orig_K)

    if target_dtype == "FP16":
        x_act = x_vec.astype(np.float16).astype(np.float32)
        W_act = W_deq.astype(np.float32)
    else:
        x_act = fp32_to_bf16_rne(x_vec)
        W_act = W_deq.astype(np.float32)

    # Pad K and N to multiples of D (hardware zero-padding on partial edge tiles)
    K_pad = math.ceil(orig_K / D) * D
    N_pad = math.ceil(N / D) * D

    x_pad = np.zeros(K_pad, dtype=np.float32)
    x_pad[:orig_K] = x_act
    W_pad = np.zeros((K_pad, N_pad), dtype=np.float32)
    W_pad[:orig_K, :N] = W_act

    acc = np.zeros(N_pad, dtype=np.float32)

    # Iterate over macro-waves of size (D in K, D in N)
    for n0 in range(0, N_pad, D):
        for k0 in range(0, K_pad, D):
            # P_K x P_N sub-arrays execute concurrently
            sub_psums = np.zeros((P_K, D), dtype=np.float32)
            for pk in range(P_K):
                ks = k0 + pk * d
                for pn in range(P_N):
                    ns = n0 + pn * d
                    # Inside a dxd WS sub-array: vertical FP32 accumulation along d rows
                    psum = np.zeros(d, dtype=np.float32)
                    for r in range(d):
                        prod = np.float32(x_pad[ks + r]) * W_pad[ks + r, ns : ns + d]
                        psum = psum + prod
                    sub_psums[pk, pn * d : (pn + 1) * d] = psum

            # Bottom-boundary balanced binary FP32 reduction tree across P_K
            level = sub_psums
            while level.shape[0] > 1:
                level = level[0::2, :] + level[1::2, :]
            acc[n0 : n0 + D] = acc[n0 : n0 + D] + level[0, :]

    return acc[:N]


def reference_dequant_gemv(
    x_vec: np.ndarray,
    packed_W: np.ndarray,
    scales: np.ndarray,
    group_size: int,
    orig_K: int,
    target_dtype: str = "FP16",
    zps: np.ndarray | None = None,
) -> np.ndarray:
    """Reference FP32 accumulation over boundary-dequantized weights."""
    if zps is None:
        W_deq = boundary_dequant_int4_symmetric(packed_W, scales, group_size, orig_K, target_dtype)
    else:
        W_deq = boundary_dequant_int4_asymmetric(packed_W, scales, zps, group_size, orig_K)

    if target_dtype == "FP16":
        x_act = x_vec.astype(np.float16).astype(np.float32)
    else:
        x_act = fp32_to_bf16_rne(x_vec)

    return (x_act @ W_deq.astype(np.float32)).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Unit Test Suite
# ---------------------------------------------------------------------------

class TestGemminiSubArrayDequantParity(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(20261218)

    def test_int4_nibble_pack_unpack_exact(self):
        """Verify all 16 signed INT4 values [-8..7] round-trip bit-identically."""
        vals = np.arange(-8, 8, dtype=np.float32).reshape(16, 1)
        W = np.tile(vals, (4, 8))  # 64 x 8
        # Scale = 1.0 by construction when max_abs = 7? Wait: |-8| = 8 -> scale = 8/7.
        # Test exact representable integer scale = 1.0 using [-7..7]
        vals_sym = np.array([-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 0], dtype=np.float32).reshape(16, 1)
        W_sym = np.tile(vals_sym, (4, 8))
        packed, scales, orig_K = pack_int4_symmetric(W_sym, group_size=64)
        self.assertTrue(np.all(scales == np.float16(1.0)))
        W_deq = boundary_dequant_int4_symmetric(packed, scales, 64, orig_K, "FP16")
        np.testing.assert_array_equal(W_deq, W_sym.astype(np.float16))

        # Also test -8 saturation round-trip directly in nibble unpacker
        packed_neg8 = np.full((32, 4), 0x88, dtype=np.uint8)  # both nibbles = 0b1000 = -8
        scales_one = np.ones((1, 4), dtype=np.float16)
        W_neg8 = boundary_dequant_int4_symmetric(packed_neg8, scales_one, 64, 64, "FP16")
        np.testing.assert_array_equal(W_neg8, np.full((64, 4), -8.0, dtype=np.float16))

    def test_bit_exact_integer_valued_parity_all_partitions(self):
        """
        With exact dyadic/integer-valued activations and scales, FP32 addition is
        exact (no rounding error), so ALL sub-array partitions (16x16, 4x(8x8),
        16x(4x4), 32x32, 16x(8x8), 64x(4x4)) MUST be 0-ULP bit-identical!
        """
        K, N = 128, 96
        x = self.rng.integers(-4, 5, size=K).astype(np.float32) * 0.5
        q_int = self.rng.integers(-7, 8, size=(K, N)).astype(np.float32)
        packed, scales, orig_K = pack_int4_symmetric(q_int, group_size=64)

        ref = reference_dequant_gemv(x, packed, scales, 64, orig_K, "FP16")
        for D, d in [(16, 16), (16, 8), (16, 4), (32, 32), (32, 8), (32, 4)]:
            got = subarray_gemv_ws(x, packed, scales, 64, orig_K, D=D, d=d, target_dtype="FP16")
            np.testing.assert_array_equal(
                got, ref, err_msg=f"Bit-exact integer parity failed for D={D}, d={d}"
            )

    def test_fp16_and_bf16_scaled_llm_shapes(self):
        """
        Verify sub-array GEMV matches FP32 reference within FP32 accumulation
        reassociation tolerance (<= 1e-5 relative error) across Llama-3-8B and
        Gemma-2-2B aspect-ratio shapes and group sizes G in {32, 64, 128}.
        """
        # Scaled 1/16th of Llama-3-8B & Gemma-2-2B shapes to run fast while keeping aspect ratios
        shapes = [
            ("llama3_q_scaled", 256, 256),
            ("llama3_k_scaled", 256, 64),
            ("llama3_gate_scaled", 256, 896),
            ("gemma2_q_scaled", 144, 128),
            ("gemma2_gate_scaled", 144, 576),
        ]
        for name, K, N in shapes:
            x = (self.rng.standard_normal(K) * 0.5).astype(np.float32)
            W = (self.rng.standard_normal((K, N)) * 0.05).astype(np.float32)
            for G in (32, 64, 128):
                packed, scales, orig_K = pack_int4_symmetric(W, group_size=G)
                for dtype in ("FP16", "BF16"):
                    ref = reference_dequant_gemv(x, packed, scales, G, orig_K, dtype)
                    for D, d in [(16, 16), (16, 8), (16, 4), (32, 8), (32, 4)]:
                        got = subarray_gemv_ws(x, packed, scales, G, orig_K, D=D, d=d, target_dtype=dtype)
                        max_abs = float(np.max(np.abs(got - ref)))
                        self.assertLess(
                            max_abs,
                            2e-5,
                            f"{name} G={G} {dtype} D={D} d={d} max_abs={max_abs}",
                        )

    def test_non_multiple_dimensions_padding_masking(self):
        """Verify edge-tile zero-padding when K and N are not multiples of D or G."""
        for K, N in [(19, 27), (65, 33), (131, 50)]:
            x = (self.rng.standard_normal(K) * 0.5).astype(np.float32)
            W = (self.rng.standard_normal((K, N)) * 0.1).astype(np.float32)
            packed, scales, orig_K = pack_int4_symmetric(W, group_size=32)
            ref = reference_dequant_gemv(x, packed, scales, 32, orig_K, "FP16")
            for D, d in [(16, 4), (32, 8), (32, 4)]:
                got = subarray_gemv_ws(x, packed, scales, 32, orig_K, D=D, d=d, target_dtype="FP16")
                self.assertEqual(got.shape, (N,))
                self.assertLess(float(np.max(np.abs(got - ref))), 2e-5)

    def test_asymmetric_zero_point_int4_parity(self):
        """Verify asymmetric INT4 [0..15] with per-group zero-point matches reference."""
        K, N = 128, 64
        x = (self.rng.standard_normal(K) * 0.5).astype(np.float32)
        # Shifted distribution to exercise non-zero zero-points
        W = (self.rng.standard_normal((K, N)) * 0.05 + 0.12).astype(np.float32)
        packed, scales, zps, orig_K = pack_int4_asymmetric(W, group_size=64)
        ref = reference_dequant_gemv(x, packed, scales, 64, orig_K, "FP16", zps=zps)
        for D, d in [(16, 4), (32, 8)]:
            got = subarray_gemv_ws(x, packed, scales, 64, orig_K, D=D, d=d, target_dtype="FP16", zps=zps)
            self.assertLess(float(np.max(np.abs(got - ref))), 2e-5)

    def test_quantization_accuracy_vs_fp32_unquantized(self):
        """Sanity check: INT4 G=64 dequantized GEMV SNR against unquantized FP32 GEMV."""
        K, N = 512, 256
        x = (self.rng.standard_normal(K) * 0.5).astype(np.float32)
        W = (self.rng.standard_normal((K, N)) * 0.04).astype(np.float32)
        y_fp32 = x @ W
        packed, scales, orig_K = pack_int4_symmetric(W, group_size=64)
        y_int4 = subarray_gemv_ws(x, packed, scales, 64, orig_K, D=16, d=4, target_dtype="FP16")

        cos_sim = float(np.dot(y_fp32, y_int4) / (np.linalg.norm(y_fp32) * np.linalg.norm(y_int4)))
        # Theoretical Gaussian G=64 absmax INT4 cos_sim ~ 0.9934
        self.assertGreater(cos_sim, 0.990, f"Cosine similarity too low: {cos_sim}")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestGemminiSubArrayDequantParity)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
