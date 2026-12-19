"""Pytest suite for Granlund-Montgomery / Barrett DivMod (`frontier-opt-r6-oss-inductor-barrett-divmod`)."""

from __future__ import annotations

import pathlib
import subprocess

import pytest

from sim import (
    CANONICAL_STRIDES,
    EXHAUSTIVE_N_LIMIT,
    barrett_divmod_scalar,
    demonstrate_naive_fp32_reciprocal_failure,
    exhaustive_verify_divisors,
    synthesize_magic,
    verify_4d_tensor_unravel,
)


def test_exhaustive_20bit_all_canonical_strides_zero_errors() -> None:
    """Exhaustively verify all 9 canonical strides across n in [0, 2^20) with 0 errors."""
    results = exhaustive_verify_divisors(CANONICAL_STRIDES, EXHAUSTIVE_N_LIMIT)
    assert len(results) == 9
    for r in results:
        assert r.n_tested == 1 << 20
        assert r.q_mismatches == 0
        assert r.r_mismatches == 0


def test_granlund_montgomery_synthesizer_inequalities() -> None:
    """Synthesized (M, s) strictly satisfies `2^s <= M*d` and `(M*d - 2^s) * n_max < 2^s`."""
    n_max = (1 << 20) - 1
    for d in CANONICAL_STRIDES:
        magic = synthesize_magic(d, n_max=n_max)
        two_s = 1 << magic.shift
        assert two_s <= magic.multiplier * d
        assert (magic.multiplier * d - two_s) * n_max < two_s
        if d in (128, 1024):
            assert magic.is_pow2 and magic.multiplier == 1


def test_32bit_boundary_exactness_for_large_tensor_indices() -> None:
    """Barrett divmod synthesized for 31-bit tensors is bit-exact at n=16,777,202 where FP32 fails."""
    n_max = (1 << 31) - 1
    for d in (3, 7, 12, 48, 128256):
        magic = synthesize_magic(d, n_max=n_max)
        for n in (0, 1, d - 1, d, d + 1, 16777202, 16777214, 16777217, n_max - 1, n_max):
            q, r = barrett_divmod_scalar(n, magic)
            assert q == n // d
            assert r == n % d


def test_4d_tensor_unravel_bit_exact_and_speedup() -> None:
    """4D tensor index unraveling (8, 12, 48, 96) has 0 mismatches and 5.5x latency / 8x throughput gain."""
    u = verify_4d_tensor_unravel((8, 12, 48, 96))
    assert u.total_elements == 442368
    assert u.mismatches == 0
    assert u.hw_divmod_cycles_per_elem == 66
    assert u.barrett_cycles_per_elem == 12
    assert u.latency_speedup_x == pytest.approx(5.50)
    assert u.throughput_speedup_x == pytest.approx(8.00)


def test_graveyard_fp32_reciprocal_and_undersized_shift_failures() -> None:
    """Verify both graveyard counterexamples: FP32 reciprocal at n=16,777,202 and undersized shift s=4."""
    assert demonstrate_naive_fp32_reciprocal_failure(d=3) == 16777202
    # Undersized shift s=4, M=6 for d=3 fails at n=8: (8*6) >> 4 = 3 != 2
    assert ((8 * 6) >> 4) != (8 // 3)


def test_invalid_inputs_rejected() -> None:
    """Synthesizer rejects non-positive divisors and negative bounds."""
    with pytest.raises(ValueError):
        synthesize_magic(0, 1024)
    with pytest.raises(ValueError):
        synthesize_magic(-3, 1024)
    with pytest.raises(ValueError):
        synthesize_magic(3, -1)


def test_lean4_proofs_compile() -> None:
    """Pure Lean 4 Init proofs compile cleanly with exit code 0."""
    root = pathlib.Path(__file__).resolve().parent
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(root / "proofs.lean")],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
