"""32-Bank Shared Memory Conflict Simulator for NVIDIA CuTe Bitwise XOR Swizzle
(`Swizzle<B, M, S>` extracted from `NVIDIA/cutlass` `include/cute/swizzle.hpp`).

Compares:
1. Naive Row-Major Layout (1-way row write, 32-way bank conflict on transposed read!)
2. +1 Padded Layout (1-way row/col, wastes +3.125% SRAM & breaks 128-bit float4 vector alignment!)
3. CuTe XOR Swizzle<B, M, S> (1-way row & col, 0% SRAM overhead, 100% 128-bit vector aligned!)
4. Graveyard ablations: Overlapping-mask Swizzle (|S| < B -> NOT a bijection, data corruption!)
   and Under-swizzled B=2 Swizzle (still suffers 8-way bank conflicts on 32x32 FP32 transpose!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

NUM_BANKS = 32
BANK_WIDTH_BYTES = 4  # 32-bit (4-byte) NVIDIA shared memory bank width


class CuTeSwizzle:
    """Exact Python mirror of `cute::Swizzle<BBits, MBase, SShift>` from NVIDIA/cutlass."""

    def __init__(self, b_bits: int, m_base: int, s_shift: int) -> None:
        self.b_bits = b_bits
        self.m_base = m_base
        self.s_shift = s_shift
        self.bit_msk = (1 << b_bits) - 1
        self.yyy_msk = self.bit_msk << (m_base + max(0, s_shift))
        self.zzz_msk = self.bit_msk << (m_base - min(0, s_shift))

    def apply(self, offset: int) -> int:
        if self.s_shift >= 0:
            return offset ^ ((offset & self.yyy_msk) >> self.s_shift)
        return offset ^ ((offset & self.yyy_msk) << (-self.s_shift))

    def __call__(self, offset: int) -> int:
        return self.apply(offset)


def compute_bank_conflict_way(byte_addresses: List[int]) -> int:
    """Compute exact warp shared-memory bank conflict degree (1 = conflict-free, 32 = max).

    Two threads accessing the exact same 32-bit word broadcast (0 conflict);
    distinct 32-bit words mapping to the same bank `((addr // 4) % 32)` serialize.
    """
    bank_to_words: Dict[int, set] = {}
    for addr in byte_addresses:
        word_idx = addr // BANK_WIDTH_BYTES
        bank = word_idx % NUM_BANKS
        bank_to_words.setdefault(bank, set()).add(word_idx)
    return max((len(words) for words in bank_to_words.values()), default=1)


@dataclass
class TileLayoutResult:
    """Bank-conflict, SRAM footprint, alignment, and bijection report for one tile layout."""

    layout_name: str
    tile_desc: str
    is_bijection: bool
    is_involution: bool
    sram_bytes: int
    sram_overhead_pct: float
    aligned_128bit_rows_pct: float
    row_access_max_way: int
    col_access_max_way: int
    effective_transpose_speedup: float


def evaluate_fp32_32x32_layouts() -> List[TileLayoutResult]:
    """Evaluate 32x32 FP32 shared-memory tile (4B/elem, 1024 elements = 4096 B ideal)."""
    rows, cols, elem_bytes = 32, 32, 4
    ideal_bytes = rows * cols * elem_bytes

    results: List[TileLayoutResult] = []

    # 1. Naive Row-Major: addr(r, c) = (r * 32 + c) * 4
    def addr_naive(r: int, c: int) -> int:
        return (r * cols + c) * elem_bytes

    # 2. +1 Padded Row-Major: addr(r, c) = (r * 33 + c) * 4
    def addr_pad1(r: int, c: int) -> int:
        return (r * (cols + 1) + c) * elem_bytes

    # 3. CuTe Swizzle<5, 0, 5>: offset' = offset ^ ((offset & 0x3E0) >> 5)
    sw505 = CuTeSwizzle(5, 0, 5)
    def addr_sw505(r: int, c: int) -> int:
        return sw505(r * cols + c) * elem_bytes

    # 4. Graveyard: Under-swizzled Swizzle<2, 0, 5> (only XORs 2 bits instead of 5)
    sw205 = CuTeSwizzle(2, 0, 5)
    def addr_sw205(r: int, c: int) -> int:
        return sw205(r * cols + c) * elem_bytes

    # 5. Graveyard: Overlapping-mask Swizzle<5, 0, 3> (|S| < B -> NOT a bijection!)
    sw503_bad = CuTeSwizzle(5, 0, 3)
    def addr_sw503_bad(r: int, c: int) -> int:
        return sw503_bad(r * cols + c) * elem_bytes

    specs = [
        ("Naive Row-Major (stride=32)", addr_naive, ideal_bytes, None),
        ("+1 Padded Layout (stride=33)", addr_pad1, rows * (cols + 1) * elem_bytes, None),
        ("CuTe XOR Swizzle<5,0,5> [Ours]", addr_sw505, ideal_bytes, sw505),
        ("Under-Swizzled <2,0,5> (Graveyard)", addr_sw205, ideal_bytes, sw205),
        ("Overlap-Mask <5,0,3> (Graveyard)", addr_sw503_bad, ideal_bytes, sw503_bad),
    ]

    for name, fn, sram_b, sw_obj in specs:
        all_addrs = [fn(r, c) for r in range(rows) for c in range(cols)]
        is_bij = len(set(all_addrs)) == rows * cols
        is_inv = True if sw_obj is None else all(sw_obj(sw_obj(x)) == x for x in range(rows * cols))

        # Check 128-bit (16-byte = 4 FP32) row-start alignment
        aligned_rows = sum(1 for r in range(rows) if (fn(r, 0) % 16) == 0)
        aligned_pct = 100.0 * aligned_rows / rows

        row_max = max(compute_bank_conflict_way([fn(r, c) for c in range(cols)]) for r in range(rows))
        col_max = max(compute_bank_conflict_way([fn(r, c) for r in range(rows)]) for c in range(cols))

        # Speedup on transposed MMA read relative to naive 32-way conflict
        speedup = 32.0 / float(col_max) if is_bij else 0.0
        results.append(
            TileLayoutResult(
                layout_name=name,
                tile_desc="32x32 FP32 (4B)",
                is_bijection=is_bij,
                is_involution=is_inv,
                sram_bytes=sram_b,
                sram_overhead_pct=100.0 * (sram_b - ideal_bytes) / ideal_bytes,
                aligned_128bit_rows_pct=aligned_pct,
                row_access_max_way=row_max,
                col_access_max_way=col_max,
                effective_transpose_speedup=speedup,
            )
        )
    return results


def evaluate_bf16_wgmma_swizzle333() -> Dict[str, object]:
    """Evaluate Hopper/Blackwell 128B-wide BF16 WGMMA tile (8 rows x 64 BF16 = 8x128B)
    using CuTe `Swizzle<3, 3, 3>` (8-element 128-bit chunks).
    """
    rows, cols_bf16 = 8, 64
    sw333 = CuTeSwizzle(3, 3, 3)

    # Verify bijection & involution over all 512 BF16 elements
    mapped = [sw333(x) for x in range(rows * cols_bf16)]
    is_bij = len(set(mapped)) == rows * cols_bf16
    is_inv = all(sw333(sw333(x)) == x for x in range(rows * cols_bf16))

    # Verify every 128-bit chunk (8 BF16 elements = 16 bytes) remains contiguous & 16B aligned
    all_128b_contiguous = True
    for r in range(rows):
        for chunk in range(8):
            base = r * cols_bf16 + chunk * 8
            sw_base = sw333(base)
            if (sw_base * 2) % 16 != 0:
                all_128b_contiguous = False
            for k in range(8):
                if sw333(base + k) != sw_base + k:
                    all_128b_contiguous = False

    # Check 8-row transposed ldmatrix (8 threads reading 16B chunk `chunk` across rows 0..7):
    # Each 16B chunk spans 4 consecutive 32-bit banks -> 8 rows * 4 banks = all 32 banks!
    naive_col_way = max(
        compute_bank_conflict_way([(r * cols_bf16 + chunk * 8 + k * 2) * 2 for r in range(rows) for k in range(4)])
        for chunk in range(8)
    )
    swizzle_col_way = max(
        compute_bank_conflict_way([sw333(r * cols_bf16 + chunk * 8 + k * 2) * 2 for r in range(rows) for k in range(4)])
        for chunk in range(8)
    )
    swizzle_row_way = max(
        compute_bank_conflict_way([sw333(r * cols_bf16 + k * 2) * 2 for k in range(32)])
        for r in range(rows)
    )

    return {
        "tile": "8x64 BF16 (128B WGMMA, Swizzle<3,3,3>)",
        "is_bijection": is_bij,
        "is_involution": is_inv,
        "all_128b_contiguous": all_128b_contiguous,
        "naive_col_way": naive_col_way,
        "swizzle_row_way": swizzle_row_way,
        "swizzle_col_way": swizzle_col_way,
        "speedup": naive_col_way / float(swizzle_col_way),
    }


if __name__ == "__main__":
    print("=== 32x32 FP32 Shared-Memory Tile (32 Banks x 4B) ===")
    for r in evaluate_fp32_32x32_layouts():
        print(
            f"  {r.layout_name:34s} | bij={str(r.is_bijection):5s} | inv={str(r.is_involution):5s} "
            f"| SRAM={r.sram_bytes:4d}B (+{r.sram_overhead_pct:4.2f}%) | 128b-align={r.aligned_128bit_rows_pct:5.1f}% "
            f"| row={r.row_access_max_way:2d}-way | col={r.col_access_max_way:2d}-way | speedup={r.effective_transpose_speedup:4.1f}x"
        )

    w = evaluate_bf16_wgmma_swizzle333()
    print(
        f"\n=== {w['tile']} ===\n"
        f"  bijection={w['is_bijection']} | involution={w['is_involution']} | 128b-contiguous={w['all_128b_contiguous']} "
        f"| naive_col={w['naive_col_way']}-way -> swizzle_row={w['swizzle_row_way']}-way, swizzle_col={w['swizzle_col_way']}-way "
        f"({w['speedup']:.1f}x speedup)"
    )
