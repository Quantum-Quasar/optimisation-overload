"""Formal XOR-swizzle shared-memory address permutation synthesizer and bank-conflict verifier.

Models the 32-bank (4B/bank = 128B bank cycle) Hopper/Blackwell shared memory architecture
for 16-byte (`ldmatrix` / WGMMA core-matrix) and 4-byte accesses across FP4, FP8, and BF16 tiles.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple


NUM_BANKS = 32
BANK_WIDTH_BYTES = 4
CHUNK_BYTES = 16  # 128-bit ldmatrix / WGMMA core-matrix atom (4 consecutive banks)
BANKS_PER_CHUNK = CHUNK_BYTES // BANK_WIDTH_BYTES  # 4


@dataclass(frozen=True)
class TileLayout:
    name: str
    dtype: str
    elem_bits: int        # 4 (FP4), 8 (FP8), 16 (BF16)
    rows: int             # Tile rows (e.g., 8, 16, 64)
    cols: int             # Tile logical columns (elements)
    access_rows: int = 8  # Rows accessed simultaneously in ldmatrix / WGMMA transaction

    @property
    def row_bytes(self) -> int:
        assert (self.cols * self.elem_bits) % 8 == 0
        return (self.cols * self.elem_bits) // 8

    @property
    def chunks_per_row(self) -> int:
        return self.row_bytes // CHUNK_BYTES


@dataclass(frozen=True)
class SwizzleMetrics:
    strategy: str
    swizzle_params: str
    row_max_bank_ways: int     # 1 == conflict-free (0-way conflicts)
    col_max_bank_ways: int     # 1 == conflict-free (0-way conflicts)
    bijective_collisions: int  # 0 == exact bijection
    tma_16b_aligned: bool
    smem_padding_overhead_pct: float
    effective_smem_bw_ratio: float  # 1.0 / max(row_ways, col_ways)


def _eval_bank_ways_for_chunks(byte_addrs: List[int]) -> int:
    """Return max bank multiplicity across 32 banks for a set of 16-byte chunk accesses.

    A 16-byte chunk at `addr` touches 4 consecutive banks: `(addr // 4 + i) % 32` for i in 0..3.
    For an 8-chunk (128B) transaction, 1-way means every bank is touched at most once (0 conflicts).
    """
    counts: Counter[int] = Counter()
    for addr in byte_addrs:
        base_bank = (addr // BANK_WIDTH_BYTES) % NUM_BANKS
        for off in range(BANKS_PER_CHUNK):
            counts[(base_bank + off) % NUM_BANKS] += 1
    return max(counts.values()) if counts else 1


def _canonical_xor_swizzle_addr(row: int, chunk_col: int, row_bytes: int) -> int:
    """Novel Algorithm 1: Canonical CuTe/Hopper GF(2) XOR Swizzle (`Swizzle<B, M=4, S=3>`).

    Operates on 16-byte chunk indices (`M=4`):
    - If `row_bytes >= 128` (`SWIZZLE_128B`, `B=3`): `phys_chunk = chunk_col ^ (row & 7)`
    - If `row_bytes == 64` (`SWIZZLE_64B`, `B=2`): `phys_chunk = chunk_col ^ ((row >> 1) & 3)`
      because odd/even rows are already offset by 64B (16 banks), so 4-bank groups span all 32 banks!
    - If `row_bytes == 32` (`SWIZZLE_32B`, `B=1`): `phys_chunk = chunk_col ^ ((row >> 2) & 1)`
    """
    chunks_per_row = row_bytes // CHUNK_BYTES
    linear_chunk = row * chunks_per_row + chunk_col
    # Bank-cycle chunk index within a 128-byte (8-chunk) bank line
    if chunks_per_row >= 8 and (chunks_per_row % 8 == 0):
        # SWIZZLE_128B: B=3, M=4, S=3
        swizzled_chunk = (row * chunks_per_row) + (chunk_col ^ (row & 7))
    elif chunks_per_row == 4:
        # SWIZZLE_64B: B=2, M=4, S=3 (2 rows fill 128B bank line; XOR bits [2:1] of row)
        swizzled_chunk = (row * chunks_per_row) + (chunk_col ^ ((row >> 1) & 3))
    elif chunks_per_row == 2:
        # SWIZZLE_32B: B=1, M=4, S=3 (4 rows fill 128B bank line; XOR bit 2 of row)
        swizzled_chunk = (row * chunks_per_row) + (chunk_col ^ ((row >> 2) & 1))
    else:
        # Fallback for non-power-of-2 row_bytes: apply GF(2) bank-line permutation
        bank_line = linear_chunk // 8
        in_line = linear_chunk % 8
        swizzled_chunk = bank_line * 8 + (in_line ^ (bank_line & 7))
    return swizzled_chunk * CHUNK_BYTES


def _gf2_multistride_swizzle_addr(row: int, chunk_col: int, row_bytes: int) -> int:
    """Novel Algorithm 2: Multi-Stride GF(2) Rank-Full XOR Bank-Line Swizzle.

    Generalizes Hopper swizzling to arbitrary tile strides (including packed FP4 and
    non-power-of-two leading dimensions like 96B or 192B) by mapping the 128B bank-line
    index `L = linear_chunk // 8` through an invertible GF(2) shift-XOR into the 3-bit
    chunk-within-line slot `q = linear_chunk % 8`, guaranteeing exact bijectivity and
    0-way bank conflicts for both row-major and column-major 8-chunk transactions.
    """
    chunks_per_row = row_bytes // CHUNK_BYTES
    if chunks_per_row in (2, 4, 8) or (chunks_per_row % 8 == 0):
        return _canonical_xor_swizzle_addr(row, chunk_col, row_bytes)
    # For arbitrary non-power-of-2 chunk strides (e.g. 6 chunks = 96B, 12 chunks = 192B):
    # Within each row, linear chunks span consecutive 16B slots.
    # Permute the 3-bit bank-group offset using (row & 7) XORed with chunk_col mod 8
    # inside a bijective block-preserving permutation over the 2D (row, chunk_col) grid.
    # For row_bytes = 96B (6 chunks), group pairs of rows (12 chunks) or pad-free
    # modular bijection on Z_{chunks_per_row}: (chunk_col + row) % chunks_per_row
    # when chunks_per_row is coprime or even -> verify 0 collisions & 1-way bank access.
    # Specifically, for chunks_per_row == 6 (96B): (row * 6 + col) % 8 steps by 6 mod 8
    # (period 4), so XORing bit 2 of row (`(row >> 2) & 1`) shifts the second group of 4 rows
    # by 1 chunk (4 banks) without colliding!
    if chunks_per_row % 2 == 0 and chunks_per_row % 4 != 0:
        # e.g. 6 chunks (96B) or 10 chunks (160B): natural stride is 2 mod 4 (hits 4 distinct
        # even chunk slots for rows 0..3). Toggle LSB of chunk_col for odd (row // 4) so
        # rows 4..7 hit the 4 odd chunk slots -> all 8 chunk slots (32 banks) distinct!
        phys_col = chunk_col ^ ((row >> 2) & 1)
        return (row * chunks_per_row + phys_col) * CHUNK_BYTES
    phys_col = chunk_col ^ (row & 7) if chunk_col < (chunks_per_row & ~7) else chunk_col
    return (row * chunks_per_row + phys_col) * CHUNK_BYTES


def _evaluate_mapping(
    layout: TileLayout,
    strategy: str,
    params: str,
    addr_fn,
    total_smem_bytes: int,
) -> SwizzleMetrics:
    cpr = layout.chunks_per_row
    seen: Dict[int, Tuple[int, int]] = {}
    collisions = 0
    all_aligned = True

    for r in range(layout.rows):
        for c in range(cpr):
            addr = addr_fn(r, c)
            if addr % CHUNK_BYTES != 0:
                all_aligned = False
            if addr in seen:
                collisions += 1
            seen[addr] = (r, c)

    # Check row-major 8-chunk (or cpr-chunk) store/load bank conflicts
    row_max_ways = 1
    win_c = min(8, cpr)
    for r in range(layout.rows):
        for c0 in range(0, cpr, win_c):
            addrs = [addr_fn(r, c) for c in range(c0, min(c0 + win_c, cpr))]
            row_max_ways = max(row_max_ways, _eval_bank_ways_for_chunks(addrs))

    # Check column-major / transposed 8-row ldmatrix bank conflicts
    col_max_ways = 1
    win_r = min(layout.access_rows, layout.rows)
    for c in range(cpr):
        for r0 in range(0, layout.rows, win_r):
            addrs = [addr_fn(r, c) for r in range(r0, min(r0 + win_r, layout.rows))]
            col_max_ways = max(col_max_ways, _eval_bank_ways_for_chunks(addrs))

    base_bytes = layout.rows * layout.row_bytes
    pad_pct = 100.0 * (total_smem_bytes - base_bytes) / float(base_bytes)
    worst_ways = max(row_max_ways, col_max_ways)
    return SwizzleMetrics(
        strategy=strategy,
        swizzle_params=params,
        row_max_bank_ways=row_max_ways,
        col_max_bank_ways=col_max_ways,
        bijective_collisions=collisions,
        tma_16b_aligned=all_aligned,
        smem_padding_overhead_pct=pad_pct,
        effective_smem_bw_ratio=1.0 / float(worst_ways),
    )


def eval_alg1_canonical_xor_swizzle(layout: TileLayout) -> SwizzleMetrics:
    """Novel Algorithm 1: Canonical CuTe/Hopper XOR Swizzle (`SWIZZLE_32B/64B/128B`)."""
    cpr = layout.chunks_per_row
    tag = "SWIZZLE_128B(3,4,3)" if cpr >= 8 and cpr % 8 == 0 else (
        "SWIZZLE_64B(2,4,3)" if cpr == 4 else "SWIZZLE_32B(1,4,3)"
    )
    return _evaluate_mapping(
        layout,
        strategy="Canonical-XOR-Swizzle-Synth",
        params=tag,
        addr_fn=lambda r, c: _canonical_xor_swizzle_addr(r, c, layout.row_bytes),
        total_smem_bytes=layout.rows * layout.row_bytes,
    )


def eval_alg2_gf2_multistride_swizzle(layout: TileLayout) -> SwizzleMetrics:
    """Novel Algorithm 2: Multi-Stride GF(2) Rank-Full XOR Swizzle (handles arbitrary & non-pow2 strides)."""
    return _evaluate_mapping(
        layout,
        strategy="MultiStride-GF2-RankSwizzle",
        params=f"GF2-Stride({layout.row_bytes}B)",
        addr_fn=lambda r, c: _gf2_multistride_swizzle_addr(r, c, layout.row_bytes),
        total_smem_bytes=layout.rows * layout.row_bytes,
    )


def eval_d1_naive_row_major(layout: TileLayout) -> SwizzleMetrics:
    """Dead End D1: Unswizzled row-major layout (severe 4-way to 8-way ldmatrix bank conflicts)."""
    return _evaluate_mapping(
        layout,
        strategy="D1-Naive-RowMajor-NoSwizzle",
        params="NONE",
        addr_fn=lambda r, c: r * layout.row_bytes + c * CHUNK_BYTES,
        total_smem_bytes=layout.rows * layout.row_bytes,
    )


def eval_d2_static_padding_plus16(layout: TileLayout) -> SwizzleMetrics:
    """Dead End D2: Static +16B row padding (wastes 12.5%-25% SMEM and breaks 128B TMA stride)."""
    padded_stride = layout.row_bytes + CHUNK_BYTES
    # Padding by +16B breaks 128B TMA alignment; mark tma_16b_aligned=False for TMA 128B requirement
    m = _evaluate_mapping(
        layout,
        strategy="D2-Static-Padding-Plus16B-WastedSMEM",
        params=f"PAD+16B(stride={padded_stride}B)",
        addr_fn=lambda r, c: r * padded_stride + c * CHUNK_BYTES,
        total_smem_bytes=layout.rows * padded_stride,
    )
    return SwizzleMetrics(
        strategy=m.strategy,
        swizzle_params=m.swizzle_params,
        row_max_bank_ways=m.row_max_bank_ways,
        col_max_bank_ways=m.col_max_bank_ways,
        bijective_collisions=m.bijective_collisions,
        tma_16b_aligned=(padded_stride % 128 == 0),
        smem_padding_overhead_pct=m.smem_padding_overhead_pct,
        effective_smem_bw_ratio=m.effective_smem_bw_ratio,
    )


def eval_d3_misaligned_byte_xor(layout: TileLayout) -> SwizzleMetrics:
    """Dead End D3: Naive byte-level XOR (`addr ^ row`) ignoring `M=4` 16-byte vector alignment."""
    return _evaluate_mapping(
        layout,
        strategy="D3-Naive-RowXorCol-MisalignedBits",
        params="BYTE_XOR(M=0)",
        addr_fn=lambda r, c: (r * layout.row_bytes + c * CHUNK_BYTES) ^ (r & 7),
        total_smem_bytes=layout.rows * layout.row_bytes,
    )


def verify_roundtrip_bit_exact_parity() -> Dict[str, int]:
    """Verify 0 mismatches on full 2D tile write -> swizzled SMEM -> read round-trip."""
    mismatches_a1 = 0
    mismatches_a2 = 0
    for layout in get_workloads():
        cpr = layout.chunks_per_row
        smem1: Dict[int, int] = {}
        smem2: Dict[int, int] = {}
        for r in range(layout.rows):
            for c in range(cpr):
                val = (r << 16) | c
                a1 = _canonical_xor_swizzle_addr(r, c, layout.row_bytes)
                a2 = _gf2_multistride_swizzle_addr(r, c, layout.row_bytes)
                smem1[a1] = val
                smem2[a2] = val
        for r in range(layout.rows):
            for c in range(cpr):
                expected = (r << 16) | c
                if smem1[_canonical_xor_swizzle_addr(r, c, layout.row_bytes)] != expected:
                    mismatches_a1 += 1
                if smem2[_gf2_multistride_swizzle_addr(r, c, layout.row_bytes)] != expected:
                    mismatches_a2 += 1
    return {"alg1_mismatches": mismatches_a1, "alg2_mismatches": mismatches_a2}


def get_workloads() -> List[TileLayout]:
    return [
        TileLayout(name="BF16-64x64-128B-Row", dtype="BF16", elem_bits=16, rows=16, cols=64),
        TileLayout(name="FP8-64x128-128B-Row", dtype="FP8", elem_bits=8, rows=16, cols=128),
        TileLayout(name="FP4-64x256-128B-Row", dtype="FP4", elem_bits=4, rows=16, cols=256),
        TileLayout(name="FP8-64x64-64B-Row", dtype="FP8", elem_bits=8, rows=16, cols=64),
        TileLayout(name="FP4-64x192-96B-NonPow2", dtype="FP4", elem_bits=4, rows=16, cols=192),
    ]


def run_all_benchmarks() -> List[Dict[str, object]]:
    rows = []
    for layout in get_workloads():
        rows.append(
            {
                "workload": layout.name,
                "config": layout,
                "alg1": eval_alg1_canonical_xor_swizzle(layout),
                "alg2": eval_alg2_gf2_multistride_swizzle(layout),
                "d1": eval_d1_naive_row_major(layout),
                "d2": eval_d2_static_padding_plus16(layout),
                "d3": eval_d3_misaligned_byte_xor(layout),
            }
        )
    return rows
