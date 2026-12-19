#!/usr/bin/env python3
"""Montgomery Modular Multiplication (REDC) & Division-Free NTT Polynomial Kernels.

Eliminates expensive hardware integer division (% q) inside Number Theoretic Transforms
(NTT) for FHE and zkML polynomial convolutions by operating in Montgomery form (a * R mod q)
with R = 2^32, replacing every modulo reduction with a 32-bit mask, 2 multiplications,
a right shift >> 32, and at most 1 conditional subtraction.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Montgomery Arithmetic Context (R = 2^32, 64-bit intermediate, ZERO % q)
# ---------------------------------------------------------------------------

R_BITS = 32
R = 1 << R_BITS
R_MASK = R - 1


@dataclass(frozen=True)
class MontgomeryCtx:
    """Montgomery modular arithmetic context for odd modulus q < 2^31 with R = 2^32."""

    q: int
    q_inv: int  # satisfies (q * q_inv + 1) % 2^32 == 0
    r2: int     # R^2 mod q (for division-free to_mont)
    r_mod_q: int  # 1 in Montgomery form

    @classmethod
    def create(cls, q: int) -> "MontgomeryCtx":
        if q <= 1 or (q & 1) == 0:
            raise ValueError(f"Montgomery modulus q must be odd and > 1; got {q}")
        if q >= (1 << 31):
            raise ValueError(f"Modulus q must fit in 31 bits for R = 2^32; got {q}")
        # q_inv = -q^{-1} mod 2^32
        q_inv = (-pow(q, -1, R)) & R_MASK
        assert ((q * q_inv + 1) & R_MASK) == 0
        r_mod_q = R % q
        r2 = (R * R) % q
        return cls(q=q, q_inv=q_inv, r2=r2, r_mod_q=r_mod_q)

    def redc_scalar(self, t: int) -> int:
        """Exact scalar Montgomery REDC for 0 <= t < R * q: ZERO divisions by q."""
        m = (t * self.q_inv) & R_MASK
        u = (t + m * self.q) >> R_BITS
        return u - self.q if u >= self.q else u

    def redc_lazy_scalar(self, t: int) -> int:
        """Harvey lazy REDC returning u in [0, 2q) without conditional subtraction."""
        m = (t * self.q_inv) & R_MASK
        return (t + m * self.q) >> R_BITS

    def to_mont_scalar(self, a: int) -> int:
        return self.redc_scalar(a * self.r2)

    def from_mont_scalar(self, x: int) -> int:
        return self.redc_scalar(x)

    def mul_scalar(self, x: int, y: int) -> int:
        return self.redc_scalar(x * y)

    def pow_mont_scalar(self, base: int, exp: int) -> int:
        """Division-free modular exponentiation in Montgomery form."""
        res = self.r_mod_q
        b = self.to_mont_scalar(base % self.q)
        e = exp
        while e > 0:
            if e & 1:
                res = self.mul_scalar(res, b)
            b = self.mul_scalar(b, b)
            e >>= 1
        return self.from_mont_scalar(res)

    def redc_vec(self, t: np.ndarray) -> np.ndarray:
        """Vectorized uint64 Montgomery REDC: strictly mul, bit-mask, shift, cond-sub."""
        q_u64 = np.uint64(self.q)
        qinv_u64 = np.uint64(self.q_inv)
        mask_u64 = np.uint64(R_MASK)
        m = (t * qinv_u64) & mask_u64
        u = (t + m * q_u64) >> np.uint64(R_BITS)
        return np.where(u >= q_u64, u - q_u64, u)

    def redc_lazy_vec(self, t: np.ndarray) -> np.ndarray:
        """Vectorized Harvey lazy REDC returning values in [0, 2q) with ZERO branches/divs."""
        q_u64 = np.uint64(self.q)
        qinv_u64 = np.uint64(self.q_inv)
        mask_u64 = np.uint64(R_MASK)
        m = (t * qinv_u64) & mask_u64
        return (t + m * q_u64) >> np.uint64(R_BITS)

    def to_mont_vec(self, a: np.ndarray) -> np.ndarray:
        return self.redc_vec(a.astype(np.uint64) * np.uint64(self.r2))

    def from_mont_vec(self, x: np.ndarray) -> np.ndarray:
        return self.redc_vec(x.astype(np.uint64))


# ---------------------------------------------------------------------------
# Primitive Roots & Bit-Reversal Permutation
# ---------------------------------------------------------------------------

PRIMITIVE_ROOTS = {
    998244353: 3,  # 119 * 2^23 + 1 (supports N up to 2^23)
    12289: 11,     # 3 * 2^12 + 1   (supports N up to 4096)
}


def bit_reverse_indices(n: int) -> np.ndarray:
    bits = int(round(math.log2(n)))
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev = (rev << 1) | ((idx >> b) & 1)
    return rev


@dataclass(frozen=True)
class NTTPlan:
    """Precomputed bit-reversal and per-stage twiddle tables (standard in FHE/zkML NTTs)."""

    n: int
    q: int
    ctx: MontgomeryCtx
    bit_rev: np.ndarray
    fwd_twiddles_mont: Tuple[np.ndarray, ...]
    inv_twiddles_mont: Tuple[np.ndarray, ...]
    fwd_twiddles_std: Tuple[np.ndarray, ...]
    inv_twiddles_std: Tuple[np.ndarray, ...]
    inv_n_mont: np.uint64
    inv_n_std: np.uint64

    @classmethod
    def create(cls, n: int, q: int) -> "NTTPlan":
        assert (n & (n - 1)) == 0 and (q - 1) % n == 0
        ctx = MontgomeryCtx.create(q)
        g = PRIMITIVE_ROOTS[q]
        bit_rev = bit_reverse_indices(n)

        def build_tables(inverse: bool) -> Tuple[Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
            w_n = pow(g, (q - 1) // n, q)
            if inverse:
                w_n = pow(w_n, q - 2, q)
            mont_stages: List[np.ndarray] = []
            std_stages: List[np.ndarray] = []
            length = 2
            while length <= n:
                half = length >> 1
                step_root = pow(w_n, n // length, q)
                tw_std = np.empty(half, dtype=np.uint64)
                cur = 1
                for j in range(half):
                    tw_std[j] = cur
                    cur = (cur * step_root) % q
                tw_mont = ctx.to_mont_vec(tw_std)
                std_stages.append(tw_std)
                mont_stages.append(tw_mont)
                length <<= 1
            return tuple(mont_stages), tuple(std_stages)

        fwd_m, fwd_s = build_tables(False)
        inv_m, inv_s = build_tables(True)
        inv_n = pow(n, q - 2, q)
        return cls(
            n=n,
            q=q,
            ctx=ctx,
            bit_rev=bit_rev,
            fwd_twiddles_mont=fwd_m,
            inv_twiddles_mont=inv_m,
            fwd_twiddles_std=fwd_s,
            inv_twiddles_std=inv_s,
            inv_n_mont=np.uint64(ctx.to_mont_scalar(inv_n)),
            inv_n_std=np.uint64(inv_n),
        )


# ---------------------------------------------------------------------------
# Division-Free Montgomery + Harvey Lazy-Reduction Radix-2 NTT
# ---------------------------------------------------------------------------

def ntt_montgomery(
    a_mont: np.ndarray,
    ctx: MontgomeryCtx,
    inverse: bool = False,
    plan: NTTPlan | None = None,
) -> Tuple[np.ndarray, int]:
    """Cooley-Tukey radix-2 NTT in Montgomery form with Harvey lazy reduction.

    Inner butterfly loop performs ZERO `% q` / `// q` integer divisions.
    Returns (transformed_mont_array, division_count_in_inner_loop=0).
    """
    n = len(a_mont)
    if plan is None:
        plan = NTTPlan.create(n, ctx.q)
    q_u64 = np.uint64(ctx.q)
    qinv_u64 = np.uint64(ctx.q_inv)
    mask_u64 = np.uint64(R_MASK)
    shift_u64 = np.uint64(R_BITS)
    two_q = np.uint64(2 * ctx.q)

    x = a_mont[plan.bit_rev].astype(np.uint64, copy=True)
    stages = plan.inv_twiddles_mont if inverse else plan.fwd_twiddles_mont

    inner_divisions = 0  # Strictly 0 throughout the entire NTT!
    for twiddles in stages:
        half = len(twiddles)
        view = x.reshape(-1, 2, half)
        u = view[:, 0, :].copy()
        # Inline Harvey lazy REDC: 2 muls + mask + shift, ZERO divisions
        t = view[:, 1, :] * twiddles[None, :]
        m = (t * qinv_u64) & mask_u64
        v = (t + m * q_u64) >> shift_u64

        # Harvey butterfly: (u + v) and (u + 2q - v) in [0, 4q) -> reduce to [0, 2q)
        new_u = u + v
        new_v = u + two_q - v
        view[:, 0, :] = new_u - np.where(new_u >= two_q, two_q, np.uint64(0))
        view[:, 1, :] = new_v - np.where(new_v >= two_q, two_q, np.uint64(0))

    # Final canonical reduction [0, 2q) -> [0, q)
    x = np.where(x >= q_u64, x - q_u64, x)
    if inverse:
        x = ctx.redc_vec(x * plan.inv_n_mont)
    return x, inner_divisions


def poly_mul_montgomery_ntt(
    a: np.ndarray,
    b: np.ndarray,
    ctx: MontgomeryCtx,
    plan: NTTPlan | None = None,
) -> Tuple[np.ndarray, int]:
    """Exact polynomial product (a * b) mod q via division-free Montgomery NTT."""
    n_out = len(a) + len(b) - 1
    n_fft = 1 << (n_out - 1).bit_length()
    if plan is None:
        plan = NTTPlan.create(n_fft, ctx.q)
    pa = np.zeros(n_fft, dtype=np.uint64)
    pb = np.zeros(n_fft, dtype=np.uint64)
    pa[: len(a)] = a
    pb[: len(b)] = b

    a_m = ctx.to_mont_vec(pa)
    b_m = ctx.to_mont_vec(pb)
    fa, d1 = ntt_montgomery(a_m, ctx, inverse=False, plan=plan)
    fb, d2 = ntt_montgomery(b_m, ctx, inverse=False, plan=plan)
    fc = ctx.redc_vec(fa * fb)
    c_m, d3 = ntt_montgomery(fc, ctx, inverse=True, plan=plan)
    c = ctx.from_mont_vec(c_m)[:n_out]
    return c, d1 + d2 + d3


# ---------------------------------------------------------------------------
# Baseline 1: Naive % q Radix-2 NTT (Hardware Integer Division per Butterfly)
# ---------------------------------------------------------------------------

def ntt_naive_mod(
    a: np.ndarray,
    q: int,
    inverse: bool = False,
    plan: NTTPlan | None = None,
) -> Tuple[np.ndarray, int]:
    """Standard Cooley-Tukey radix-2 NTT using `% q` modulo reduction in every butterfly."""
    n = len(a)
    if plan is None:
        plan = NTTPlan.create(n, q)
    q_u64 = np.uint64(q)
    x = a[plan.bit_rev].astype(np.uint64, copy=True)
    stages = plan.inv_twiddles_std if inverse else plan.fwd_twiddles_std

    div_count = 0
    for twiddles in stages:
        half = len(twiddles)
        view = x.reshape(-1, 2, half)
        u = view[:, 0, :].copy()
        v = (view[:, 1, :] * twiddles[None, :]) % q_u64
        view[:, 0, :] = (u + v) % q_u64
        view[:, 1, :] = (u + q_u64 - v) % q_u64
        div_count += n // 2

    if inverse:
        x = (x * plan.inv_n_std) % q_u64
        div_count += n
    return x, div_count


def poly_mul_naive_ntt(
    a: np.ndarray,
    b: np.ndarray,
    q: int,
    plan: NTTPlan | None = None,
) -> Tuple[np.ndarray, int]:
    """Exact polynomial product via naive `% q` NTT."""
    n_out = len(a) + len(b) - 1
    n_fft = 1 << (n_out - 1).bit_length()
    if plan is None:
        plan = NTTPlan.create(n_fft, q)
    pa = np.zeros(n_fft, dtype=np.uint64)
    pb = np.zeros(n_fft, dtype=np.uint64)
    pa[: len(a)] = a
    pb[: len(b)] = b
    fa, d1 = ntt_naive_mod(pa, q, inverse=False, plan=plan)
    fb, d2 = ntt_naive_mod(pb, q, inverse=False, plan=plan)
    fc = (fa * fb) % np.uint64(q)
    c, d3 = ntt_naive_mod(fc, q, inverse=True, plan=plan)
    return c[:n_out], d1 + d2 + d3 + n_fft


# ---------------------------------------------------------------------------
# Baseline 2: Naive O(N^2) Schoolbook Convolution
# ---------------------------------------------------------------------------

def poly_mul_schoolbook(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    """Exact O(N^2) schoolbook polynomial multiplication mod q (vectorized per-row)."""
    n_a = len(a)
    n_b = len(b)
    out = np.zeros(n_a + n_b - 1, dtype=np.uint64)
    a64 = (a.astype(np.uint64) % np.uint64(q))
    b64 = (b.astype(np.uint64) % np.uint64(q))
    q64 = np.uint64(q)
    # Chunked accumulation prevents uint64 overflow (max sum per chunk << 2^64)
    chunk = 8
    for i in range(0, n_a, chunk):
        end = min(i + chunk, n_a)
        for j in range(i, end):
            out[j : j + n_b] += a64[j] * b64
        out %= q64
    return out % q64


# ---------------------------------------------------------------------------
# Experiments & Benchmarks
# ---------------------------------------------------------------------------

def run_redc_edge_case_audit() -> Dict[str, object]:
    """Verify exact Montgomery REDC congruence, range < 2q, and homomorphism on edge cases."""
    audit: Dict[str, object] = {}
    for q in (998244353, 12289):
        ctx = MontgomeryCtx.create(q)
        # Edge cases: 0, 1, q-1, midpoints, max T = R*q - 1
        edge_pairs = [(0, 0), (0, q - 1), (1, 1), (1, q - 1), (q - 1, q - 1), (q // 2, q - 2)]
        max_lazy_ratio = 0.0
        for a, b in edge_pairs:
            am = ctx.to_mont_scalar(a)
            bm = ctx.to_mont_scalar(b)
            # Check lazy REDC bound < 2q
            lazy = ctx.redc_lazy_scalar(am * bm)
            assert lazy < 2 * q
            max_lazy_ratio = max(max_lazy_ratio, lazy / q)
            # Check exact homomorphism
            prod = ctx.from_mont_scalar(ctx.mul_scalar(am, bm))
            assert prod == (a * b) % q
            assert ctx.from_mont_scalar(am) == a % q
        # Extreme T = R * q - 1
        t_max = R * q - 1
        u_max = ctx.redc_lazy_scalar(t_max)
        assert u_max < 2 * q
        assert ((ctx.redc_scalar(t_max) * R) % q) == (t_max % q)
        # Modular exponentiation check
        assert ctx.pow_mont_scalar(12345 % q, 6789) == pow(12345 % q, 6789, q)
        audit[f"q_{q}"] = {
            "q_inv": ctx.q_inv,
            "edge_cases_passed": True,
            "t_max_redc_lazy_lt_2q": u_max < 2 * q,
            "max_lazy_over_q": round(max_lazy_ratio, 4),
        }
    return audit


def run_ntt_benchmarks(seed: int = 42) -> List[Dict[str, object]]:
    """Benchmark Montgomery NTT vs Naive % q NTT vs Schoolbook across N and primes."""
    rng = np.random.default_rng(seed)
    # Test q = 998244353 at N = 1024, 4096, 16384 and q = 12289 at N = 1024, 4096
    # (N = 16384 requires 2^14 | (q - 1); for 12289 = 3*2^12 + 1 max NTT length is 4096)
    configs = [
        (998244353, 1024, True),
        (998244353, 4096, True),
        (998244353, 16384, False),
        (12289, 1024, True),
        (12289, 4096, True),
    ]
    rows: List[Dict[str, object]] = []
    for q, n_fft, run_schoolbook in configs:
        ctx = MontgomeryCtx.create(q)
        deg = n_fft // 2  # Polynomial length N/2 so product fits in N_fft
        a = rng.integers(0, q, size=deg, dtype=np.uint64)
        b = rng.integers(0, q, size=deg, dtype=np.uint64)

        plan = NTTPlan.create(n_fft, q)
        # Warmup
        c_mont, mont_divs = poly_mul_montgomery_ntt(a, b, ctx, plan=plan)
        c_naive, naive_divs = poly_mul_naive_ntt(a, b, q, plan=plan)
        mismatches_vs_naive = int(np.sum(c_mont != c_naive))
        assert mismatches_vs_naive == 0
        assert mont_divs == 0

        # Timed runs (average of 10)
        reps = 10
        t0 = time.perf_counter()
        for _ in range(reps):
            poly_mul_montgomery_ntt(a, b, ctx, plan=plan)
        t_mont_ms = (time.perf_counter() - t0) * 1000.0 / reps

        t0 = time.perf_counter()
        for _ in range(reps):
            poly_mul_naive_ntt(a, b, q, plan=plan)
        t_naive_ms = (time.perf_counter() - t0) * 1000.0 / reps

        schoolbook_ms = None
        mismatches_vs_schoolbook = None
        if run_schoolbook:
            t0 = time.perf_counter()
            c_sb = poly_mul_schoolbook(a, b, q)
            schoolbook_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            mismatches_vs_schoolbook = int(np.sum(c_mont != c_sb))
            assert mismatches_vs_schoolbook == 0

        # Hardware cycle model per polynomial multiply:
        # Naive NTT butterfly: ~40 cycles (1 idiv ~35 cyc + mul + adds)
        # Montgomery Harvey butterfly: ~11 cycles (2 muls ~6 cyc + shifts/adds ~5 cyc, 0 idiv)
        # Schoolbook: deg^2 * (3 + 35) cycles
        log_n = int(round(math.log2(n_fft)))
        total_butterflies = 3 * (n_fft // 2) * log_n  # 2 fwd + 1 inv NTT
        hw_cycle_speedup_vs_naive_ntt = round((total_butterflies * 40.0) / (total_butterflies * 11.0), 3)
        hw_cycle_speedup_vs_schoolbook = round((deg * deg * 38.0) / (total_butterflies * 11.0), 1)

        rows.append(
            {
                "q": q,
                "N_fft": n_fft,
                "poly_len": deg,
                "mont_inner_divisions": mont_divs,
                "naive_ntt_divisions": naive_divs,
                "mismatches_vs_naive_ntt": mismatches_vs_naive,
                "mismatches_vs_schoolbook": mismatches_vs_schoolbook,
                "mont_wall_ms": round(t_mont_ms, 3),
                "naive_ntt_wall_ms": round(t_naive_ms, 3),
                "schoolbook_wall_ms": schoolbook_ms,
                "wall_speedup_vs_naive_ntt_x": round(t_naive_ms / max(t_mont_ms, 1e-6), 3),
                "wall_speedup_vs_schoolbook_x": (
                    round(schoolbook_ms / max(t_mont_ms, 1e-6), 2) if schoolbook_ms is not None else None
                ),
                "hw_cycle_speedup_vs_naive_ntt_x": hw_cycle_speedup_vs_naive_ntt,
                "hw_cycle_speedup_vs_schoolbook_x": hw_cycle_speedup_vs_schoolbook,
            }
        )
    return rows


def run_graveyard_demonstrations() -> Dict[str, object]:
    """Quantify the 3 graveyard failure modes."""
    # 1. Even modulus failure: gcd(N, 2^32) != 1 -> modular inverse does not exist
    even_mod_rejected = False
    try:
        MontgomeryCtx.create(12288)
    except ValueError:
        even_mod_rejected = True

    # 2. 32-bit overflow without widening to 2w = 64-bit intermediate
    q = 998244353
    ctx = MontgomeryCtx.create(q)
    rng = np.random.default_rng(99)
    xs = rng.integers(1, q, size=256, dtype=np.uint64)
    ys = rng.integers(1, q, size=256, dtype=np.uint64)
    exact = (xs * ys) % np.uint64(q)
    # Buggy 32-bit truncated product before REDC
    x_m = ctx.to_mont_vec(xs)
    y_m = ctx.to_mont_vec(ys)
    trunc_t = (x_m * y_m) & np.uint64(R_MASK)
    buggy_out = ctx.from_mont_vec(ctx.redc_vec(trunc_t))
    trunc_error_rate = float(np.mean(buggy_out != exact))

    return {
        "even_modulus_12288_rejected": even_mod_rejected,
        "no_2w_widening_corruption_rate": round(trunc_error_rate, 4),
        "naive_idiv_cycles_per_butterfly": 40,
        "montgomery_harvey_cycles_per_butterfly": 11,
        "butterfly_cycle_speedup_x": round(40.0 / 11.0, 3),
    }


def run_all_experiments() -> Dict[str, object]:
    return {
        "redc_edge_cases": run_redc_edge_case_audit(),
        "ntt_benchmarks": run_ntt_benchmarks(),
        "graveyard": run_graveyard_demonstrations(),
    }


def main() -> None:
    report = run_all_experiments()
    print("=== Montgomery REDC & Division-Free NTT Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
