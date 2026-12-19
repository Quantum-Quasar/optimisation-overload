"""Pytest test suite for Montgomery REDC & Division-Free NTT Polynomial Kernels."""

from __future__ import annotations

import numpy as np
import pytest

from sim import (
    MontgomeryCtx,
    NTTPlan,
    R,
    ntt_montgomery,
    ntt_naive_mod,
    poly_mul_montgomery_ntt,
    poly_mul_naive_ntt,
    poly_mul_schoolbook,
)


@pytest.mark.parametrize("q", [998244353, 12289])
def test_redc_congruence_and_homomorphism(q: int) -> None:
    """REDC satisfies (redc(T)*R) % q == T % q and toMont(a)*_M toMont(b) == toMont(a*b)."""
    ctx = MontgomeryCtx.create(q)
    rng = np.random.default_rng(123)
    for _ in range(100):
        a = int(rng.integers(0, q))
        b = int(rng.integers(0, q))
        am = ctx.to_mont_scalar(a)
        bm = ctx.to_mont_scalar(b)
        assert ctx.from_mont_scalar(am) == a
        assert ctx.mul_scalar(am, bm) == ctx.to_mont_scalar((a * b) % q)
        assert ctx.from_mont_scalar(ctx.mul_scalar(am, bm)) == (a * b) % q


@pytest.mark.parametrize("q", [998244353, 12289])
def test_redc_range_bound_lt_2q(q: int) -> None:
    """For all 0 <= T < R*q, lazy REDC output lies strictly in [0, 2q) and canonical in [0, q)."""
    ctx = MontgomeryCtx.create(q)
    test_ts = [0, 1, q - 1, q, q * q - 1, (R * q) // 2, R * q - 2, R * q - 1]
    for t in test_ts:
        lazy = ctx.redc_lazy_scalar(t)
        canon = ctx.redc_scalar(t)
        assert 0 <= lazy < 2 * q
        assert 0 <= canon < q
        assert (canon * R) % q == t % q


@pytest.mark.parametrize("q", [998244353, 12289])
def test_montgomery_modular_exponentiation(q: int) -> None:
    """Division-free Montgomery exponentiation matches Python pow(a, e, q) exactly."""
    ctx = MontgomeryCtx.create(q)
    for base, exp in [(0, 5), (1, 999), (3, 123456), (q - 1, 7777), (42, q - 2)]:
        assert ctx.pow_mont_scalar(base, exp) == pow(base, exp, q)


@pytest.mark.parametrize("q,n", [(998244353, 1024), (998244353, 4096), (12289, 1024), (12289, 4096)])
def test_ntt_roundtrip_intt_ntt_identity(q: int, n: int) -> None:
    """INTT(NTT(a)) == a bit-exactly in Montgomery form with 0 inner divisions."""
    ctx = MontgomeryCtx.create(q)
    plan = NTTPlan.create(n, q)
    rng = np.random.default_rng(q + n)
    a = rng.integers(0, q, size=n, dtype=np.uint64)
    a_m = ctx.to_mont_vec(a)
    fa, d1 = ntt_montgomery(a_m, ctx, inverse=False, plan=plan)
    rec_m, d2 = ntt_montgomery(fa, ctx, inverse=True, plan=plan)
    rec = ctx.from_mont_vec(rec_m)
    assert d1 == 0 and d2 == 0
    assert np.array_equal(rec, a)


@pytest.mark.parametrize("q,n_fft", [(998244353, 1024), (12289, 1024), (12289, 4096)])
def test_poly_mul_exact_vs_schoolbook_and_naive_ntt(q: int, n_fft: int) -> None:
    """Montgomery NTT polynomial product matches O(N^2) schoolbook and naive % q NTT exactly."""
    ctx = MontgomeryCtx.create(q)
    plan = NTTPlan.create(n_fft, q)
    rng = np.random.default_rng(77 + n_fft)
    deg = n_fft // 2
    a = rng.integers(0, q, size=deg, dtype=np.uint64)
    b = rng.integers(0, q, size=deg, dtype=np.uint64)

    c_mont, mont_divs = poly_mul_montgomery_ntt(a, b, ctx, plan=plan)
    c_naive, naive_divs = poly_mul_naive_ntt(a, b, q, plan=plan)
    c_sb = poly_mul_schoolbook(a, b, q)

    assert mont_divs == 0
    assert naive_divs > 0
    assert np.array_equal(c_mont, c_sb)
    assert np.array_equal(c_mont, c_naive)


def test_poly_mul_large_16384_zero_divisions() -> None:
    """N=16384 polynomial convolution mod 998244353 matches naive NTT with 0 divisions."""
    q, n_fft = 998244353, 16384
    ctx = MontgomeryCtx.create(q)
    plan = NTTPlan.create(n_fft, q)
    rng = np.random.default_rng(42)
    a = rng.integers(0, q, size=n_fft // 2, dtype=np.uint64)
    b = rng.integers(0, q, size=n_fft // 2, dtype=np.uint64)
    c_mont, mont_divs = poly_mul_montgomery_ntt(a, b, ctx, plan=plan)
    c_naive, _ = poly_mul_naive_ntt(a, b, q, plan=plan)
    assert mont_divs == 0
    assert np.array_equal(c_mont, c_naive)


def test_even_modulus_raises_value_error() -> None:
    """Even moduli fail gcd(N, 2^32) == 1 and must be rejected."""
    for bad_q in (2, 1024, 12288, 65536):
        with pytest.raises(ValueError):
            MontgomeryCtx.create(bad_q)


def test_vectorized_redc_matches_scalar_redc() -> None:
    """Vectorized uint64 REDC matches exact arbitrary-precision scalar REDC on random inputs."""
    q = 998244353
    ctx = MontgomeryCtx.create(q)
    rng = np.random.default_rng(55)
    a = rng.integers(0, q, size=512, dtype=np.uint64)
    b = rng.integers(0, q, size=512, dtype=np.uint64)
    vec_out = ctx.from_mont_vec(ctx.redc_vec(ctx.to_mont_vec(a) * ctx.to_mont_vec(b)))
    scalar_out = np.array(
        [ctx.from_mont_scalar(ctx.mul_scalar(ctx.to_mont_scalar(int(x)), ctx.to_mont_scalar(int(y))))
         for x, y in zip(a, b)],
        dtype=np.uint64,
    )
    assert np.array_equal(vec_out, scalar_out)
