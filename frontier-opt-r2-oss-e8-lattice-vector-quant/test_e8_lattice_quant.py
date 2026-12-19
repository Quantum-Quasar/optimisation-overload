"""Pytest suite for `frontier-opt-r2-oss-e8-lattice-vector-quant`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    decode_d8,
    decode_e8,
    fwht_last_axis,
    hadamard_incoherence_forward,
    hadamard_incoherence_inverse,
    incoherence_mu,
    is_e8_member,
    quantize_e8_2bit,
    run_benchmarks,
)


def test_conway_sloane_e8_decoder_exact_membership() -> None:
    """Every decoded point from decode_e8 must satisfy exact E8 membership (2*E8 mod 4 rule)."""
    rng = np.random.default_rng(123)
    x = rng.standard_normal((2048, 8)) * 2.5
    q = decode_e8(x)
    assert np.all(is_e8_member(q))
    # Fixed-point property: decoding an E8 lattice point returns itself identically
    assert np.allclose(decode_e8(q), q, atol=1e-12)


def test_conway_sloane_e8_beats_brute_force_neighbors() -> None:
    """decode_e8 must achieve <= squared distance of every nearby E8 lattice point."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((64, 8)) * 1.2
    q = decode_e8(x)
    d_q = np.sum((x - q) ** 2, axis=-1)

    # Generate all 240 minimal roots of E8 (112 from D8 + 128 from D8 + 1/2)
    roots = []
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-1.0, 1.0):
                for sj in (-1.0, 1.0):
                    v = np.zeros(8)
                    v[i], v[j] = si, sj
                    roots.append(v)
    for mask in range(256):
        bits = [((mask >> b) & 1) for b in range(8)]
        if sum(bits) % 2 == 0:
            v = np.array([0.5 if b == 0 else -0.5 for b in bits])
            roots.append(v)
    roots_arr = np.array(roots, dtype=np.float64)
    assert roots_arr.shape == (240, 8)
    assert np.all(is_e8_member(roots_arr))

    # Every neighbor q + root must be at least as far from x as q is
    for idx in range(len(x)):
        neighbors = q[idx][None, :] + roots_arr
        d_neighbors = np.sum((x[idx][None, :] - neighbors) ** 2, axis=-1)
        assert d_q[idx] <= np.min(d_neighbors) + 1e-11


def test_e8_membership_rejects_non_e8_vectors() -> None:
    """is_e8_member must reject odd-sum integer vectors and mixed int/half-int vectors."""
    bad = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # odd sum in Z^8
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # mixed parity
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -0.5],  # sum = 3 (odd)
            [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25],  # quarter-ints
        ],
        dtype=np.float64,
    )
    assert not np.any(is_e8_member(bad))


def test_fwht_and_rht_orthogonality_and_frobenius_preservation() -> None:
    """Normalized FWHT and two-sided RHT must invert to <1e-12 and preserve Frobenius norm."""
    rng = np.random.default_rng(99)
    W = rng.standard_normal((128, 128))
    d_l = rng.choice([-1.0, 1.0], size=128)
    d_r = rng.choice([-1.0, 1.0], size=128)

    # Single-axis FWHT involution H^2 = I
    assert np.allclose(fwht_last_axis(fwht_last_axis(W)), W, atol=1e-12)

    # Two-sided RHT invertibility & Frobenius preservation
    W_rht = hadamard_incoherence_forward(W, d_l, d_r)
    W_rec = hadamard_incoherence_inverse(W_rht, d_l, d_r)
    assert np.linalg.norm(W - W_rec, ord="fro") < 1e-11
    assert abs(np.linalg.norm(W, ord="fro") - np.linalg.norm(W_rht, ord="fro")) < 1e-11


def test_rht_suppresses_heavy_outliers() -> None:
    """Two-sided Hadamard incoherence must sharply reduce mu(W) on outlier-heavy weights."""
    rng = np.random.default_rng(11)
    W = rng.standard_normal((128, 128))
    W[0, 0] = 50.0
    W[17, 42] = -40.0
    d_l = rng.choice([-1.0, 1.0], size=128)
    d_r = rng.choice([-1.0, 1.0], size=128)

    mu_raw = incoherence_mu(W)
    mu_rht = incoherence_mu(hadamard_incoherence_forward(W, d_l, d_r))
    assert mu_raw / mu_rht > 5.0


def test_e8_2bit_ball_and_sqnr_advantage() -> None:
    """2-bit E8 VQ must stay within ||q||^2 <= 10 and beat 2-bit scalar Lloyd-Max on both regimes."""
    res = run_benchmarks(seed=42, shape=(128, 128))
    g = res["gaussian"]
    o = res["outlier_heavy"]

    assert g["all_e8_members"] is True
    assert g["max_codeword_norm_sq"] <= 10.0 + 1e-9
    assert g["e8_lattice_2bit"]["sqnr_db"] > g["scalar_lloyd_max"]["sqnr_db"] + 0.6

    assert o["all_e8_members"] is True
    assert o["max_codeword_norm_sq"] <= 10.0 + 1e-9
    assert o["rht_e8_lattice_2bit"]["sqnr_db"] > o["rht_scalar_lloyd_max"]["sqnr_db"] + 0.6
    assert o["rht_e8_lattice_2bit"]["sqnr_db"] > o["e8_lattice_raw"]["sqnr_db"] + 4.0


def test_decode_d8_always_even_sum() -> None:
    """decode_d8 must always produce integer coordinates with even sum."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal((512, 8)) * 3.0
    z = decode_d8(x)
    assert np.allclose(z, np.rint(z), atol=1e-12)
    assert np.all(np.mod(np.sum(np.rint(z).astype(np.int64), axis=-1), 2) == 0)
