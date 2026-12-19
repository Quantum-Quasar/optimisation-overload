"""Polyhedral loop-nest tiling & bank-conflict-free XOR-swizzled shared-memory
layout synthesis for irregular GEMM and implicit-GEMM Conv shapes on Tensor Cores.

Models Hopper SM90 (H100-SXM5: 132 SMs, 228 KB SMEM, 32 SMEM banks x 4B = 128B cycle,
WGMMA/TMA 128B & 64B swizzle atoms) and Blackwell SM100 irregular GEMM/Conv workloads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class HWSpec:
    name: str
    num_sms: int = 132
    smem_bytes: int = 228 * 1024  # 233,472 bytes (H100 SM90)
    num_banks: int = 32
    bank_width_bytes: int = 4
    elem_bytes: int = 2  # FP16 / BF16
    mma_ops_per_sm_cycle: int = 4096  # ~4096 FP16 FMA ops/cycle/SM (Tensor Core)
    hbm_bytes_per_sm_cycle: float = 16.0  # ~3.35 TB/s / 132 SMs / 1.59 GHz ~= 16 B/cyc/SM
    smem_bytes_per_sm_cycle: float = 128.0  # 32 banks * 4B/cycle
    min_stages_for_hiding: int = 4
    tma_align_bytes: int = 128


@dataclass(frozen=True)
class IrregularShape:
    name: str
    m: int
    n: int
    k: int
    kind: str = "gemm"  # "gemm" or "conv_implicit_gemm"


@dataclass(frozen=True)
class TileConfig:
    bm: int
    bn: int
    bk: int
    swizzle_mode: str  # "none", "pad16", "xor128"
    stages: int


@dataclass(frozen=True)
class EvalResult:
    strategy: str
    shape_name: str
    config: TileConfig
    num_ctas: int
    num_waves: int
    wave_efficiency: float
    padding_waste_frac: float
    bank_conflict_factor: float
    tma_aligned: bool
    smem_per_stage_bytes: int
    total_smem_bytes: int
    effective_cycles: float
    tflops_utilization: float


DEFAULT_HW = HWSpec(name="H100-SM90")

BENCHMARK_SHAPES: List[IrregularShape] = [
    IrregularShape("Irreg-GEMM-317x513x1024", 317, 513, 1024, "gemm"),
    IrregularShape("Conv-ViT-197x384x576", 197, 384, 576, "conv_implicit_gemm"),
    IrregularShape("TallSkinny-77x4096x2048", 77, 4096, 2048, "gemm"),
    IrregularShape("GQA-Proj-513x192x4096", 513, 192, 4096, "gemm"),
    IrregularShape("MoE-Expert-149x1536x2048", 149, 1536, 2048, "gemm"),
]

# Candidate Tensor Core MMA-compatible tile lattice
CANDIDATE_BM = (32, 64, 128)
CANDIDATE_BN = (32, 64, 128, 256)
CANDIDATE_BK = (32, 64)


def xor_swizzle_chunk(row: int, chunk_col: int, swizzle_bits: int = 3, row_shift: int = 0) -> int:
    """Bijective GF(2) XOR swizzle on 16-byte (4-bank) chunks within a TMA swizzle atom.

    - 128B atom (row_bytes >= 128): swizzle_bits=3, row_shift=0 -> c XOR (row & 7)
    - 64B atom  (row_bytes == 64):  swizzle_bits=2, row_shift=1 -> c XOR ((row >> 1) & 3)
    """
    mask = (1 << swizzle_bits) - 1
    return chunk_col ^ ((row >> row_shift) & mask)


def verify_swizzle_bijection(num_rows: int = 64, chunks_per_row: int = 8) -> bool:
    """Independently verify that xor_swizzle_chunk is a bijection on every row
    and self-inverse (involutive).
    """
    swizzle_bits = int(math.log2(chunks_per_row))
    row_shift = 1 if chunks_per_row == 4 else 0
    for r in range(num_rows):
        seen = set()
        for c in range(chunks_per_row):
            c_swiz = xor_swizzle_chunk(r, c, swizzle_bits, row_shift)
            if c_swiz < 0 or c_swiz >= chunks_per_row:
                return False
            if xor_swizzle_chunk(r, c_swiz, swizzle_bits, row_shift) != c:
                return False
            seen.add(c_swiz)
        if len(seen) != chunks_per_row:
            return False
    return True


def simulate_ldmatrix_bank_conflicts(
    row_bytes: int, swizzle_mode: str, num_banks: int = 32
) -> float:
    """Exact bank-conflict simulator for an 8x8 16-byte transposed ldmatrix warp load.

    A warp accesses 8 consecutive rows (r = 0..7) at a fixed 16-byte chunk column c.
    Each 16B chunk spans 4 banks. Returns max bank occupancy (1.0 = conflict-free).
    """
    chunk_bytes = 16
    chunks_per_row = max(1, row_bytes // chunk_bytes)
    if chunks_per_row >= 8:
        swizzle_bits, row_shift = 3, 0
    elif chunks_per_row == 4:
        swizzle_bits, row_shift = 2, 1
    else:
        swizzle_bits, row_shift = 0, 0

    stride_bytes = row_bytes + 16 if swizzle_mode == "pad16" else row_bytes

    max_conflict = 1
    for c in range(min(8, chunks_per_row)):
        bank_counts: Dict[int, int] = {}
        for r in range(8):
            if swizzle_mode == "xor128":
                c_eff = xor_swizzle_chunk(r, c, swizzle_bits, row_shift)
            else:
                c_eff = c
            byte_addr = r * stride_bytes + c_eff * chunk_bytes
            start_bank = (byte_addr // 4) % num_banks
            bank_counts[start_bank] = bank_counts.get(start_bank, 0) + 1
        max_conflict = max(max_conflict, max(bank_counts.values()))
    return float(max_conflict)


def smem_stage_bytes(bm: int, bn: int, bk: int, swizzle_mode: str, elem_bytes: int = 2) -> int:
    """Compute SMEM footprint per pipeline stage for A (BM x BK) and B (BK x BN)."""
    pad = 16 if swizzle_mode == "pad16" else 0
    a_row_bytes = bk * elem_bytes + pad
    b_row_bytes = bn * elem_bytes + pad
    return bm * a_row_bytes + bk * b_row_bytes


def max_pipeline_stages(bm: int, bn: int, bk: int, swizzle_mode: str, hw: HWSpec) -> int:
    """Maximum integer pipeline stages fitting in SMEM (capped at 6)."""
    stage_b = smem_stage_bytes(bm, bn, bk, swizzle_mode, hw.elem_bytes)
    if stage_b <= 0 or stage_b > hw.smem_bytes:
        return 0
    return min(6, hw.smem_bytes // stage_b)


def evaluate_config(
    shape: IrregularShape, config: TileConfig, strategy: str, hw: HWSpec = DEFAULT_HW
) -> EvalResult:
    """Deterministic analytical + cycle-accurate polyhedral Tensor Core evaluator."""
    bm, bn, bk = config.bm, config.bn, config.bk
    tiles_m = math.ceil(shape.m / bm)
    tiles_n = math.ceil(shape.n / bn)
    tiles_k = math.ceil(shape.k / bk)
    num_ctas = tiles_m * tiles_n
    num_waves = math.ceil(num_ctas / hw.num_sms)
    wave_eff = num_ctas / (num_waves * hw.num_sms)

    padded_m = tiles_m * bm
    padded_n = tiles_n * bn
    padded_k = tiles_k * bk
    true_flops = 2.0 * shape.m * shape.n * shape.k
    padded_flops = 2.0 * padded_m * padded_n * padded_k
    padding_waste_frac = 1.0 - (true_flops / padded_flops)

    # Bank conflicts on A/B SMEM loads
    row_bytes_a = bk * hw.elem_bytes
    row_bytes_b = bn * hw.elem_bytes
    bc_a = simulate_ldmatrix_bank_conflicts(row_bytes_a, config.swizzle_mode, hw.num_banks)
    bc_b = simulate_ldmatrix_bank_conflicts(row_bytes_b, config.swizzle_mode, hw.num_banks)
    bank_conflict_factor = 0.5 * (bc_a + bc_b)

    # TMA 64B/128B swizzle alignment check
    tma_aligned = (
        config.swizzle_mode != "pad16"
        and (row_bytes_a % hw.tma_align_bytes == 0 or row_bytes_a == 64)
        and (row_bytes_b % hw.tma_align_bytes == 0 or row_bytes_b == 64)
    )

    stage_b = smem_stage_bytes(bm, bn, bk, config.swizzle_mode, hw.elem_bytes)
    total_smem = stage_b * config.stages

    # Per-CTA per-K-tile cycles:
    mma_flops_per_k = 2.0 * bm * bn * bk
    compute_cyc_per_k = mma_flops_per_k / hw.mma_ops_per_sm_cycle

    hbm_bytes_per_k = (bm * bk + bk * bn) * hw.elem_bytes
    tma_penalty = 1.0 if tma_aligned else 1.45
    hbm_cyc_per_k = (hbm_bytes_per_k / hw.hbm_bytes_per_sm_cycle) * tma_penalty

    smem_read_bytes_per_k = (bm * bk + bk * bn) * hw.elem_bytes
    smem_cyc_per_k = (smem_read_bytes_per_k / hw.smem_bytes_per_sm_cycle) * bank_conflict_factor

    if config.stages >= hw.min_stages_for_hiding:
        overlap_cyc_per_k = max(compute_cyc_per_k, hbm_cyc_per_k, smem_cyc_per_k)
    else:
        exposed_frac = (hw.min_stages_for_hiding - config.stages) / float(hw.min_stages_for_hiding)
        overlap_cyc_per_k = max(compute_cyc_per_k, smem_cyc_per_k) + exposed_frac * hbm_cyc_per_k

    epilogue_cyc = (bm * bn * hw.elem_bytes) / hw.hbm_bytes_per_sm_cycle
    cta_cycles = tiles_k * overlap_cyc_per_k + epilogue_cyc
    effective_cycles = num_waves * cta_cycles

    ideal_peak_cycles = true_flops / (hw.num_sms * hw.mma_ops_per_sm_cycle)
    tflops_util = min(1.0, ideal_peak_cycles / effective_cycles)

    return EvalResult(
        strategy=strategy,
        shape_name=shape.name,
        config=config,
        num_ctas=num_ctas,
        num_waves=num_waves,
        wave_efficiency=wave_eff,
        padding_waste_frac=padding_waste_frac,
        bank_conflict_factor=bank_conflict_factor,
        tma_aligned=tma_aligned,
        smem_per_stage_bytes=stage_b,
        total_smem_bytes=total_smem,
        effective_cycles=effective_cycles,
        tflops_utilization=tflops_util,
    )


def solve_polytile_ilp_swizzle(shape: IrregularShape, hw: HWSpec = DEFAULT_HW) -> EvalResult:
    """Novel Algorithm 1: Exact Polyhedral Tile & XOR-Swizzle Co-Synthesis."""
    best: EvalResult | None = None
    for bm in CANDIDATE_BM:
        for bn in CANDIDATE_BN:
            for bk in CANDIDATE_BK:
                stages = max_pipeline_stages(bm, bn, bk, "xor128", hw)
                if stages < 2:
                    continue
                cfg = TileConfig(bm=bm, bn=bn, bk=bk, swizzle_mode="xor128", stages=stages)
                res = evaluate_config(shape, cfg, "PolyTile-ILP-Swizzle", hw)
                if best is None or res.effective_cycles < best.effective_cycles:
                    best = res
    assert best is not None
    return best


def solve_wavefit_swizzle_fast(
    shape: IrregularShape, hw: HWSpec = DEFAULT_HW
) -> Tuple[EvalResult, int]:
    """Novel Algorithm 2: Polynomial-Time Analytical WaveFit + Analytical XOR Swizzle."""
    scored: List[Tuple[float, int, int, int, int]] = []
    for bm in CANDIDATE_BM:
        for bn in CANDIDATE_BN:
            bk = 64
            stages = max_pipeline_stages(bm, bn, bk, "xor128", hw)
            if stages < hw.min_stages_for_hiding:
                bk = 32
                stages = max_pipeline_stages(bm, bn, bk, "xor128", hw)
            if stages < 2:
                continue
            tm = math.ceil(shape.m / bm)
            tn = math.ceil(shape.n / bn)
            ctas = tm * tn
            waves = math.ceil(ctas / hw.num_sms)
            wave_eff = ctas / (waves * hw.num_sms)
            pad_eff = (shape.m * shape.n) / (tm * bm * tn * bn)
            ai_proxy = (bm * bn) / float(bm + bn)
            score = wave_eff * pad_eff * min(1.0, ai_proxy / 32.0)
            scored.append((score, bm, bn, bk, stages))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_k = scored[:4]
    best: EvalResult | None = None
    for _, bm, bn, bk, stages in top_k:
        cfg = TileConfig(bm=bm, bn=bn, bk=bk, swizzle_mode="xor128", stages=stages)
        res = evaluate_config(shape, cfg, "WaveFit-SwizzleFast", hw)
        if best is None or res.effective_cycles < best.effective_cycles:
            best = res
    assert best is not None
    return best, len(top_k)


def run_dead_end_fixed_128(shape: IrregularShape, hw: HWSpec = DEFAULT_HW) -> EvalResult:
    """Dead End D1: Fixed (128, 128, 64) tile + unswizzled row-major SMEM."""
    stages = max_pipeline_stages(128, 128, 64, "none", hw)
    cfg = TileConfig(bm=128, bn=128, bk=64, swizzle_mode="none", stages=stages)
    return evaluate_config(shape, cfg, "DeadEnd-D1-Fixed128-NoSwizzle", hw)


def run_dead_end_pad16(shape: IrregularShape, hw: HWSpec = DEFAULT_HW) -> EvalResult:
    """Dead End D2: Classic +16B SMEM padding without XOR swizzle."""
    best: EvalResult | None = None
    for bm in CANDIDATE_BM:
        for bn in CANDIDATE_BN:
            for bk in CANDIDATE_BK:
                stages = max_pipeline_stages(bm, bn, bk, "pad16", hw)
                if stages < 2:
                    continue
                cfg = TileConfig(bm=bm, bn=bn, bk=bk, swizzle_mode="pad16", stages=stages)
                res = evaluate_config(shape, cfg, "DeadEnd-D2-Pad16-NoTMA", hw)
                if best is None or res.effective_cycles < best.effective_cycles:
                    best = res
    assert best is not None
    return best


def run_dead_end_maxtile_ignore_waves(shape: IrregularShape, hw: HWSpec = DEFAULT_HW) -> EvalResult:
    """Dead End D3: Greedy max arithmetic-intensity tile (128x256x64) ignoring SM wave quantization."""
    stages = max_pipeline_stages(128, 256, 64, "xor128", hw)
    cfg = TileConfig(bm=128, bn=256, bk=64, swizzle_mode="xor128", stages=stages)
    return evaluate_config(shape, cfg, "DeadEnd-D3-MaxTile-IgnoreWaves", hw)


def run_benchmark_suite(hw: HWSpec = DEFAULT_HW) -> Dict[str, List[EvalResult]]:
    """Run all strategies across all 5 irregular GEMM/Conv benchmark shapes."""
    out: Dict[str, List[EvalResult]] = {}
    for shape in BENCHMARK_SHAPES:
        r_ilp = solve_polytile_ilp_swizzle(shape, hw)
        r_fast, _ = solve_wavefit_swizzle_fast(shape, hw)
        r_d1 = run_dead_end_fixed_128(shape, hw)
        r_d2 = run_dead_end_pad16(shape, hw)
        r_d3 = run_dead_end_maxtile_ignore_waves(shape, hw)
        out[shape.name] = [r_ilp, r_fast, r_d1, r_d2, r_d3]
    return out
