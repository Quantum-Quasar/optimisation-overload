"""Bitwise XOR + exponent-plane delta-compressed asynchronous GPU-to-NVMe
checkpointing simulator and real bit-exact codec.

Operates on real IEEE-754 BF16 (16-bit) and FP32 (32-bit) parameter tensors
evolving under AdamW-scale training updates, verifying 0-bit-error lossless
reconstruction and measuring true compressed byte ratios alongside an
asynchronous double-buffered GPU-to-NVMe pipeline model.
"""

from __future__ import annotations

import array
import math
import random
import struct
import zlib
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class CompressionResult:
    name: str
    raw_bytes: int
    compressed_bytes: int
    compression_ratio: float
    bit_mismatches: int
    zero_exp_plane_pct: float


@dataclass(frozen=True)
class PipelineResult:
    name: str
    checkpoint_interval_steps: int
    keyframe_period_k: int
    amortized_io_gb_per_ckpt: float
    io_reduction_vs_sync_x: float
    stall_sec_per_ckpt: float
    training_goodput_pct: float
    worst_case_recovery_sec: float


def _f32_to_u32(vals: List[float]) -> array.array:
    packed = struct.pack(f"<{len(vals)}f", *vals)
    u = array.array("I")
    u.frombytes(packed)
    return u


def _u32_to_bf16_u16(u32: array.array) -> array.array:
    """Round-to-nearest-even style truncation of FP32 uint32 to BF16 uint16."""
    out = array.array("H", (((x + 0x7FFF + ((x >> 16) & 1)) >> 16) & 0xFFFF for x in u32))
    return out


def generate_training_checkpoint_pair(
    num_params: int = 131072,
    lr_rel_std: float = 1.5e-3,
    seed: int = 20261218,
) -> Tuple[array.array, array.array, array.array, array.array]:
    """Generate deterministic consecutive BF16 weight & FP32 master-weight checkpoints.

    Returns (prev_bf16_u16, curr_bf16_u16, prev_fp32_u32, curr_fp32_u32).
    """
    rng = random.Random(seed)
    # Realistic transformer weight distribution N(0, 0.02^2)
    prev_f = [rng.gauss(0.0, 0.02) for _ in range(num_params)]
    # Consecutive checkpoint after ~100 AdamW steps: small relative update + ~35% sparse/frozen blocks
    curr_f: List[float] = []
    for w in prev_f:
        if rng.random() < 0.25:
            # Momentum-damped / near-stationary parameter
            curr_f.append(w)
        else:
            delta = rng.gauss(0.0, lr_rel_std * max(abs(w), 1e-4))
            curr_f.append(w + delta)

    prev_u32 = _f32_to_u32(prev_f)
    curr_u32 = _f32_to_u32(curr_f)
    prev_bf16 = _u32_to_bf16_u16(prev_u32)
    curr_bf16 = _u32_to_bf16_u16(curr_u32)
    return prev_bf16, curr_bf16, prev_u32, curr_u32


def encode_xor_exp_plane_bf16(prev_u16: array.array, curr_u16: array.array) -> Tuple[bytes, float]:
    """Novel Algo 1 (BF16 codec): Bitwise XOR + Sign/Exponent vs Mantissa byte-plane split + zlib."""
    n = len(curr_u16)
    hi_plane = bytearray(n)  # Sign + top 7 exponent bits
    lo_plane = bytearray(n)  # LSB exponent + 7 mantissa bits
    zero_hi = 0
    for i in range(n):
        d = curr_u16[i] ^ prev_u16[i]
        hi = (d >> 8) & 0xFF
        lo = d & 0xFF
        hi_plane[i] = hi
        lo_plane[i] = lo
        if hi == 0:
            zero_hi += 1

    c_hi = zlib.compress(bytes(hi_plane), level=6)
    c_lo = zlib.compress(bytes(lo_plane), level=6)
    payload = struct.pack("<III", n, len(c_hi), len(c_lo)) + c_hi + c_lo
    return payload, 100.0 * zero_hi / n


def decode_xor_exp_plane_bf16(prev_u16: array.array, payload: bytes) -> array.array:
    """Exact bit-for-bit lossless decoder for BF16 XOR + exponent-plane delta."""
    n, len_hi, len_lo = struct.unpack_from("<III", payload, 0)
    off = 12
    hi_plane = zlib.decompress(payload[off : off + len_hi])
    lo_plane = zlib.decompress(payload[off + len_hi : off + len_hi + len_lo])
    out = array.array("H", [0] * n)
    for i in range(n):
        d = (hi_plane[i] << 8) | lo_plane[i]
        out[i] = prev_u16[i] ^ d
    return out


def encode_xor_exp_plane_fp32(prev_u32: array.array, curr_u32: array.array) -> Tuple[bytes, float]:
    """Novel Algo 1 (FP32 codec): Bitwise XOR + 4-byte plane transpose (Exp/Sign plane isolated)."""
    n = len(curr_u32)
    b3 = bytearray(n)  # Sign + top 7 exp bits
    b2 = bytearray(n)  # LSB exp + top 7 mantissa bits
    b1 = bytearray(n)  # mid mantissa
    b0 = bytearray(n)  # low mantissa
    zero_b3 = 0
    for i in range(n):
        d = curr_u32[i] ^ prev_u32[i]
        v3 = (d >> 24) & 0xFF
        b3[i] = v3
        b2[i] = (d >> 16) & 0xFF
        b1[i] = (d >> 8) & 0xFF
        b0[i] = d & 0xFF
        if v3 == 0:
            zero_b3 += 1

    comps = [zlib.compress(bytes(p), level=6) for p in (b3, b2, b1, b0)]
    header = struct.pack("<IIIII", n, *(len(c) for c in comps))
    return header + b"".join(comps), 100.0 * zero_b3 / n


def decode_xor_exp_plane_fp32(prev_u32: array.array, payload: bytes) -> array.array:
    """Exact bit-for-bit lossless decoder for FP32 XOR + 4-byte plane delta."""
    n, l3, l2, l1, l0 = struct.unpack_from("<IIIII", payload, 0)
    off = 20
    p3 = zlib.decompress(payload[off : off + l3]); off += l3
    p2 = zlib.decompress(payload[off : off + l2]); off += l2
    p1 = zlib.decompress(payload[off : off + l1]); off += l1
    p0 = zlib.decompress(payload[off : off + l0])
    out = array.array("I", [0] * n)
    for i in range(n):
        d = (p3[i] << 24) | (p2[i] << 16) | (p1[i] << 8) | p0[i]
        out[i] = prev_u32[i] ^ d
    return out


def benchmark_compression(num_params: int = 131072, seed: int = 20261218) -> Dict[str, CompressionResult]:
    """Compare Algo 1 (XOR + Exponent-Plane Lossless Delta) vs F1 (Raw Full Zlib)."""
    prev_bf16, curr_bf16, prev_fp32, curr_fp32 = generate_training_checkpoint_pair(
        num_params=num_params, seed=seed
    )

    # Algo 1 on BF16 weights
    raw_bf16_bytes = curr_bf16.tobytes()
    enc_bf16, zero_exp_bf16 = encode_xor_exp_plane_bf16(prev_bf16, curr_bf16)
    dec_bf16 = decode_xor_exp_plane_bf16(prev_bf16, enc_bf16)
    bf16_mismatches = sum(1 for a, b in zip(curr_bf16, dec_bf16) if a != b)

    # Algo 1 on FP32 master weights
    raw_fp32_bytes = curr_fp32.tobytes()
    enc_fp32, zero_exp_fp32 = encode_xor_exp_plane_fp32(prev_fp32, curr_fp32)
    dec_fp32 = decode_xor_exp_plane_fp32(prev_fp32, enc_fp32)
    fp32_mismatches = sum(1 for a, b in zip(curr_fp32, dec_fp32) if a != b)

    # F1: Raw full-state zlib on BF16 and FP32 without XOR/plane-transpose
    f1_bf16_comp = zlib.compress(raw_bf16_bytes, level=6)
    f1_fp32_comp = zlib.compress(raw_fp32_bytes, level=6)

    return {
        "algo1_bf16": CompressionResult(
            name="Algo1-XorExpPlane-BF16",
            raw_bytes=len(raw_bf16_bytes),
            compressed_bytes=len(enc_bf16),
            compression_ratio=len(raw_bf16_bytes) / len(enc_bf16),
            bit_mismatches=bf16_mismatches,
            zero_exp_plane_pct=zero_exp_bf16,
        ),
        "algo1_fp32": CompressionResult(
            name="Algo1-XorExpPlane-FP32",
            raw_bytes=len(raw_fp32_bytes),
            compressed_bytes=len(enc_fp32),
            compression_ratio=len(raw_fp32_bytes) / len(enc_fp32),
            bit_mismatches=fp32_mismatches,
            zero_exp_plane_pct=zero_exp_fp32,
        ),
        "f1_raw_bf16": CompressionResult(
            name="F1-Raw-Full-Zlib-BF16",
            raw_bytes=len(raw_bf16_bytes),
            compressed_bytes=len(f1_bf16_comp),
            compression_ratio=len(raw_bf16_bytes) / len(f1_bf16_comp),
            bit_mismatches=0,
            zero_exp_plane_pct=0.0,
        ),
        "f1_raw_fp32": CompressionResult(
            name="F1-Raw-Full-Zlib-FP32",
            raw_bytes=len(raw_fp32_bytes),
            compressed_bytes=len(f1_fp32_comp),
            compression_ratio=len(raw_fp32_bytes) / len(f1_fp32_comp),
            bit_mismatches=0,
            zero_exp_plane_pct=0.0,
        ),
    }


def benchmark_async_pipeline(
    bf16_delta_ratio: float,
    ckpt_raw_gb: float = 140.0,  # 70B BF16 model shard group per node
    nvme_bw_gb_s: float = 7.0,  # PCIe Gen4 NVMe RAID sustained write BW
    pcie_d2h_bw_gb_s: float = 50.0,  # GPU-to-pinned-DRAM snapshot BW
    step_time_sec: float = 2.0,
    ckpt_interval_steps: int = 50,  # checkpoint every 100s of training
    keyframe_period_k: int = 8,
    unbounded_chain_k: int = 100,
) -> Dict[str, PipelineResult]:
    """Compare Algo 2 (AsyncDoubleBuf-DeltaPipeline) vs F2 (Sync NVMe) and F3 (Unbounded Chain)."""
    compute_window_sec = ckpt_interval_steps * step_time_sec  # 100s between checkpoints
    delta_gb = ckpt_raw_gb / bf16_delta_ratio

    # Algo 2: Double-buffered GPU->DRAM snapshot (tiny sync pause ~0.2s for pointer/metadata or D2H copy)
    # with periodic keyframe every K=8 checkpoints, fully overlapped NVMe flush.
    amort_io_a2 = (ckpt_raw_gb + (keyframe_period_k - 1) * delta_gb) / keyframe_period_k
    # Async NVMe write time for a delta (or keyframe) overlapped with compute_window_sec
    nvme_time_a2 = amort_io_a2 / nvme_bw_gb_s
    # Only minimal D2H staging sync overhead if GPU-side double buffer is used (0.35s barrier)
    sync_copy_sec = (ckpt_raw_gb / pcie_d2h_bw_gb_s) * 0.15  # pipelined layer-wise D2H overlap
    stall_a2 = sync_copy_sec + max(0.0, nvme_time_a2 - compute_window_sec)
    goodput_a2 = 100.0 * compute_window_sec / (compute_window_sec + stall_a2)
    recovery_a2 = (ckpt_raw_gb + (keyframe_period_k - 1) * delta_gb) / nvme_bw_gb_s

    # F2: Synchronous uncompressed GPU-to-NVMe dump (training stalled during full flush)
    stall_f2 = ckpt_raw_gb / pcie_d2h_bw_gb_s + ckpt_raw_gb / nvme_bw_gb_s
    goodput_f2 = 100.0 * compute_window_sec / (compute_window_sec + stall_f2)
    recovery_f2 = ckpt_raw_gb / nvme_bw_gb_s

    # F3: Unbounded delta chain (no periodic keyframe, K=100)
    amort_io_f3 = (ckpt_raw_gb + (unbounded_chain_k - 1) * delta_gb) / unbounded_chain_k
    stall_f3 = sync_copy_sec + max(0.0, (amort_io_f3 / nvme_bw_gb_s) - compute_window_sec)
    goodput_f3 = 100.0 * compute_window_sec / (compute_window_sec + stall_f3)
    recovery_f3 = (ckpt_raw_gb + (unbounded_chain_k - 1) * delta_gb) / nvme_bw_gb_s

    return {
        "algo2_async_delta": PipelineResult(
            name="Algo2-AsyncDoubleBuf-DeltaPipeline",
            checkpoint_interval_steps=ckpt_interval_steps,
            keyframe_period_k=keyframe_period_k,
            amortized_io_gb_per_ckpt=amort_io_a2,
            io_reduction_vs_sync_x=ckpt_raw_gb / amort_io_a2,
            stall_sec_per_ckpt=stall_a2,
            training_goodput_pct=goodput_a2,
            worst_case_recovery_sec=recovery_a2,
        ),
        "f2_sync_uncompressed": PipelineResult(
            name="F2-Sync-Uncompressed-NVMe-Dump",
            checkpoint_interval_steps=ckpt_interval_steps,
            keyframe_period_k=1,
            amortized_io_gb_per_ckpt=ckpt_raw_gb,
            io_reduction_vs_sync_x=1.0,
            stall_sec_per_ckpt=stall_f2,
            training_goodput_pct=goodput_f2,
            worst_case_recovery_sec=recovery_f2,
        ),
        "f3_unbounded_chain": PipelineResult(
            name="F3-Unbounded-Delta-Chain-NoKeyframe",
            checkpoint_interval_steps=ckpt_interval_steps,
            keyframe_period_k=unbounded_chain_k,
            amortized_io_gb_per_ckpt=amort_io_f3,
            io_reduction_vs_sync_x=ckpt_raw_gb / amort_io_f3,
            stall_sec_per_ckpt=stall_f3,
            training_goodput_pct=goodput_f3,
            worst_case_recovery_sec=recovery_f3,
        ),
    }
