"""Pytest suite for NVIDIA CuTe Bitwise XOR Swizzle (`frontier-opt-r6-oss-cutlass-xor-swizzle-banks`)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from sim import (
    CuTeSwizzle,
    compute_bank_conflict_way,
    evaluate_bf16_wgmma_swizzle333,
    evaluate_fp32_32x32_layouts,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def test_cute_swizzle_bijection_and_involution() -> None:
    """Valid CuTe Swizzle<B,M,S> (|S| >= B) is an exact bijection and self-inverse involution."""
    for (B, M, S, total) in [(5, 0, 5, 1024), (3, 3, 3, 512), (2, 3, 3, 256), (3, 2, 3, 256)]:
        sw = CuTeSwizzle(B, M, S)
        mapped = [sw(x) for x in range(total)]
        assert len(set(mapped)) == total
        assert all(sw(sw(x)) == x for x in range(total))


def test_fp32_32x32_conflict_free_and_zero_sram_overhead() -> None:
    """CuTe Swizzle<5,0,5> eliminates 32-way transpose conflict to 1-way with 0% SRAM waste."""
    fp32 = {r.layout_name: r for r in evaluate_fp32_32x32_layouts()}
    naive = fp32["Naive Row-Major (stride=32)"]
    sw = fp32["CuTe XOR Swizzle<5,0,5> [Ours]"]

    assert naive.row_access_max_way == 1
    assert naive.col_access_max_way == 32
    assert sw.row_access_max_way == 1
    assert sw.col_access_max_way == 1
    assert sw.sram_bytes == 4096
    assert sw.sram_overhead_pct == 0.0
    assert sw.effective_transpose_speedup == 32.0


def test_padded_layout_wastes_sram_and_breaks_vector_alignment() -> None:
    """+1 padding wastes +3.125% SRAM and breaks 128-bit alignment on 75% of rows."""
    fp32 = {r.layout_name: r for r in evaluate_fp32_32x32_layouts()}
    pad1 = fp32["+1 Padded Layout (stride=33)"]
    assert pad1.sram_bytes == 4224
    assert abs(pad1.sram_overhead_pct - 3.125) < 1e-9
    assert pad1.aligned_128bit_rows_pct == 25.0


def test_bf16_wgmma_swizzle333_128bit_vector_conflict_free() -> None:
    """CuTe Swizzle<3,3,3> preserves 100% 128-bit contiguity & alignment with 1-way row/col reads."""
    w = evaluate_bf16_wgmma_swizzle333()
    assert w["is_bijection"] is True
    assert w["is_involution"] is True
    assert w["all_128b_contiguous"] is True
    assert w["naive_col_way"] == 8
    assert w["swizzle_row_way"] == 1
    assert w["swizzle_col_way"] == 1
    assert w["speedup"] == 8.0


def test_graveyard_under_swizzled_and_overlapping_masks() -> None:
    """Under-swizzled <2,0,5> leaves 8-way conflicts; overlapping <5,0,3> breaks involution."""
    fp32 = {r.layout_name: r for r in evaluate_fp32_32x32_layouts()}
    under = fp32["Under-Swizzled <2,0,5> (Graveyard)"]
    overlap = fp32["Overlap-Mask <5,0,3> (Graveyard)"]
    assert under.col_access_max_way == 8
    assert overlap.is_involution is False
    assert overlap.col_access_max_way == 4


def test_broadcast_semantics_zero_conflict() -> None:
    """All 32 threads reading the exact same 32-bit word broadcast in 1-way (0 conflicts)."""
    assert compute_bank_conflict_way([128] * 32) == 1
    # 32 distinct words separated by 128 bytes (32 banks) -> 32-way conflict
    assert compute_bank_conflict_way([i * 128 for i in range(32)]) == 32


def test_lean4_proofs_pure_and_passing() -> None:
    """Lean 4 proofs compile cleanly with pure Init, >=10 theorems, 0 sorry, 0 custom axioms."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())
    assert not re.search(r"\bimport\s+Mathlib\b", code_only)
    assert not re.search(r"\bsorry\b", code_only)
    assert not re.search(r"\baxiom\b", code_only)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 10

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
