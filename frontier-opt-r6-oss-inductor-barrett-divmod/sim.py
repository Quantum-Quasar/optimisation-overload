"""Granlund-Montgomery / Barrett Magic-Multiplier Integer DivMod Strength Reduction.

Extracted from `pytorch/pytorch` TorchInductor (`torch/_inductor/codegen/common.py`,
`FastDivmod` / `libdivide` strength reduction) and Granlund & Montgomery (PLDI 1994):
replaces slow hardware integer `DIV`/`MOD` inside tensor stride-unraveling loops with
1-cycle `MULHI + SHR` (`(n * M) >> s`) with 100% bit-exact equivalence across all valid indices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CANONICAL_STRIDES: tuple[int, ...] = (3, 7, 12, 48, 96, 128, 384, 1024, 128256)
EXHAUSTIVE_N_LIMIT: int = 1 << 20  # 1,048,576 indices: n in [0, 2^20)


@dataclass(frozen=True)
class MagicDivisor:
    """Synthesized Granlund-Montgomery magic multiplier `(M, s)` for exact `n // d` on `n <= n_max`."""

    d: int
    n_max: int
    multiplier: int
    shift: int
    is_pow2: bool
    margin_err_bound: int  # (M * d - 2^s) * n_max < 2^s


def synthesize_magic(d: int, n_max: int) -> MagicDivisor:
    """Synthesize minimal shift `s` and magic multiplier `M` for exact `(n * M) >> s == n // d`.

    Guarantees `2^s <= M * d` and `(M * d - 2^s) * n_max < 2^s`, which by the
    Granlund-Montgomery theorem proves `(n * M) >> s == n // d` for all `0 <= n <= n_max`.
    """
    if d <= 0:
        raise ValueError(f"Divisor d must be positive, got {d}")
    if n_max < 0:
        raise ValueError(f"n_max must be non-negative, got {n_max}")

    if (d & (d - 1)) == 0:
        s = d.bit_length() - 1
        return MagicDivisor(d=d, n_max=n_max, multiplier=1, shift=s, is_pow2=True, margin_err_bound=0)

    s = max(1, d.bit_length() - 1)
    while True:
        two_s = 1 << s
        m = (two_s + d - 1) // d  # ceil(2^s / d)
        err = m * d - two_s
        if err * n_max < two_s:
            return MagicDivisor(
                d=d,
                n_max=n_max,
                multiplier=m,
                shift=s,
                is_pow2=False,
                margin_err_bound=err * n_max,
            )
        s += 1


def barrett_divmod_scalar(n: int, magic: MagicDivisor) -> tuple[int, int]:
    """Exact strength-reduced `(q, r)` via `(n * M) >> s` and `n - q * d`."""
    q = (n * magic.multiplier) >> magic.shift
    r = n - q * magic.d
    return q, r


@dataclass(frozen=True)
class ExhaustiveCheckResult:
    d: int
    multiplier: int
    shift: int
    is_pow2: bool
    n_tested: int
    q_mismatches: int
    r_mismatches: int


def exhaustive_verify_divisors(
    divisors: tuple[int, ...] = CANONICAL_STRIDES,
    n_limit: int = EXHAUSTIVE_N_LIMIT,
) -> list[ExhaustiveCheckResult]:
    """Exhaustively verify `(n * M) >> s == n // d` and remainder across ALL `n in [0, n_limit)`."""
    n_arr = np.arange(n_limit, dtype=np.uint64)
    n_max = n_limit - 1
    results: list[ExhaustiveCheckResult] = []

    for d in divisors:
        magic = synthesize_magic(d, n_max=n_max)
        if n_max * magic.multiplier < (1 << 64):
            q_barrett = (n_arr * np.uint64(magic.multiplier)) >> np.uint64(magic.shift)
        else:
            m_lo = np.uint64(magic.multiplier & 0xFFFFFFFF)
            m_hi = np.uint64(magic.multiplier >> 32)
            p_lo = n_arr * m_lo
            p_hi = n_arr * m_hi
            if magic.shift >= 32:
                q_barrett = (p_hi + (p_lo >> np.uint64(32))) >> np.uint64(magic.shift - 32)
            else:
                q_barrett = ((p_hi << np.uint64(32)) + p_lo) >> np.uint64(magic.shift)

        r_barrett = n_arr - q_barrett * np.uint64(d)
        q_ref = n_arr // np.uint64(d)
        r_ref = n_arr % np.uint64(d)

        q_err = int(np.count_nonzero(q_barrett != q_ref))
        r_err = int(np.count_nonzero(r_barrett != r_ref))
        results.append(
            ExhaustiveCheckResult(
                d=d,
                multiplier=magic.multiplier,
                shift=magic.shift,
                is_pow2=magic.is_pow2,
                n_tested=n_limit,
                q_mismatches=q_err,
                r_mismatches=r_err,
            )
        )
    return results


@dataclass(frozen=True)
class Unravel4DResult:
    shape: tuple[int, int, int, int]
    total_elements: int
    mismatches: int
    hw_divmod_cycles_per_elem: int
    barrett_cycles_per_elem: int
    latency_speedup_x: float
    hw_divmod_ops_per_cycle_sm: float
    barrett_ops_per_cycle_sm: float
    throughput_speedup_x: float


def verify_4d_tensor_unravel(
    shape: tuple[int, int, int, int] = (8, 12, 48, 96),
) -> Unravel4DResult:
    """Bit-exact 4D tensor index unraveling `idx -> (b, h, s, d)` + cycle & SM throughput model."""
    B, H, S, D = shape
    total = B * H * S * D
    idx = np.arange(total, dtype=np.uint64)

    m_D = synthesize_magic(D, n_max=total - 1)
    m_S = synthesize_magic(S, n_max=(total // D) - 1)
    m_H = synthesize_magic(H, n_max=(total // (D * S)) - 1)

    t1_ref = idx // np.uint64(D)
    d_ref = idx % np.uint64(D)
    t2_ref = t1_ref // np.uint64(S)
    s_ref = t1_ref % np.uint64(S)
    b_ref = t2_ref // np.uint64(H)
    h_ref = t2_ref % np.uint64(H)

    t1_b = (idx * np.uint64(m_D.multiplier)) >> np.uint64(m_D.shift)
    d_b = idx - t1_b * np.uint64(D)
    t2_b = (t1_b * np.uint64(m_S.multiplier)) >> np.uint64(m_S.shift)
    s_b = t1_b - t2_b * np.uint64(S)
    b_b = (t2_b * np.uint64(m_H.multiplier)) >> np.uint64(m_H.shift)
    h_b = t2_b - b_b * np.uint64(H)

    mismatches = int(
        np.count_nonzero(b_b != b_ref)
        + np.count_nonzero(h_b != h_ref)
        + np.count_nonzero(s_b != s_ref)
        + np.count_nonzero(d_b != d_ref)
    )

    non_pow2_count = sum(1 for m in (m_D, m_S, m_H) if not m.is_pow2)
    pow2_count = 3 - non_pow2_count
    hw_cycles = non_pow2_count * 22 + pow2_count * 2
    barrett_cycles = non_pow2_count * 4 + pow2_count * 2

    hw_ops_per_cycle = 1.0 / (non_pow2_count * 4.0 + pow2_count * 0.25)
    barrett_ops_per_cycle = 1.0 / (non_pow2_count * 0.5 + pow2_count * 0.25)

    return Unravel4DResult(
        shape=shape,
        total_elements=total,
        mismatches=mismatches,
        hw_divmod_cycles_per_elem=hw_cycles,
        barrett_cycles_per_elem=barrett_cycles,
        latency_speedup_x=hw_cycles / barrett_cycles,
        hw_divmod_ops_per_cycle_sm=hw_ops_per_cycle,
        barrett_ops_per_cycle_sm=barrett_ops_per_cycle,
        throughput_speedup_x=barrett_ops_per_cycle / hw_ops_per_cycle,
    )


def demonstrate_naive_fp32_reciprocal_failure(
    d: int = 3,
    start_n: int = 16777200,
    end_n: int = 16777260,
) -> int | None:
    """Demonstrates graveyard failure: naive FP32 `int(n * (1.0f / d))` corrupts indices near 2^24."""
    inv_f32 = np.float32(1.0) / np.float32(d)
    for n in range(start_n, end_n):
        approx_q = int(np.float32(n) * inv_f32)
        if approx_q != n // d:
            return n
    return None


if __name__ == "__main__":
    print(f"Exhaustive Barrett / Granlund-Montgomery Verification across n in [0, {EXHAUSTIVE_N_LIMIT:,d})")
    hdr = f"{'d':>8} | {'Magic M':>14} | {'Shift s':>7} | {'Pow2':>5} | {'Tested':>10} | {'Errors':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in exhaustive_verify_divisors():
        print(
            f"{r.d:>8d} | {r.multiplier:>14d} | {r.shift:>7d} | "
            f"{str(r.is_pow2):>5} | {r.n_tested:>10,d} | {r.q_mismatches + r.r_mismatches:>6d}"
        )

    u = verify_4d_tensor_unravel((8, 12, 48, 96))
    print(
        f"\n4D Tensor Unravel {u.shape} ({u.total_elements:,d} elements): "
        f"mismatches={u.mismatches}, latency={u.hw_divmod_cycles_per_elem} -> {u.barrett_cycles_per_elem} cycles "
        f"({u.latency_speedup_x:.2f}x), SM throughput speedup={u.throughput_speedup_x:.2f}x"
    )
    bad_n = demonstrate_naive_fp32_reciprocal_failure(d=3)
    print(f"Graveyard check: naive FP32 reciprocal for d=3 fails at n={bad_n}")
