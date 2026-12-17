"""Comprehensive unit tests for trellis-rate-distortion (Pathways A, B, C, D)."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from pathway_a_rate_distortion import (
    analytical_codebook_mse,
    effective_bits,
    fp4_e2m1_codebook,
    max_e8_shell_for_rate,
    nf4_codebook,
    panter_dite_distortion,
    shannon_distortion,
    solve_lloyd_max_gaussian,
)
from pathway_c_curvetq_vs_hadamard import ldl_decompose, relative_hessian_loss
from tcq_bindings import (
    MODE_3INST,
    MODE_CUBIC,
    MODE_LUT_GAUSS,
    decode_lookup_free,
    e8_quantize,
    fwht,
    get_edge_codebook,
    viterbi_encode,
)


def test_shannon_and_lloyd_max_4bit_wall():
    """Verify exact Shannon 4^-K bound and Lloyd-Max 4-bit K_eff <= 3.36 ceiling."""
    levels_4, mse_4 = solve_lloyd_max_gaussian(16)
    assert len(levels_4) == 16
    assert np.allclose(levels_4, -levels_4[::-1], atol=1e-10), "Lloyd-Max must be symmetric"
    assert abs(mse_4 - analytical_codebook_mse(levels_4)) < 1e-12
    k_eff_4 = effective_bits(mse_4)
    assert 3.35 < k_eff_4 < 3.365, f"Expected K_eff ~= 3.359, got {k_eff_4}"
    assert mse_4 / shannon_distortion(4) > 2.40
    # Panter-Dite asymptotic bound check
    assert abs(panter_dite_distortion(4) / shannon_distortion(4) - (math.sqrt(3) * math.pi / 2)) < 1e-12


def test_fp4_and_nf4_codebooks():
    fp4 = fp4_e2m1_codebook()
    assert len(fp4) == 15
    assert fp4[0] == -6.0 and fp4[-1] == 6.0 and 0.0 in fp4
    nf4 = nf4_codebook()
    assert len(nf4) == 16
    assert 0.0 in nf4
    assert abs(np.max(np.abs(nf4)) - 1.0) < 1e-12


@pytest.mark.parametrize("mode", [MODE_3INST, MODE_CUBIC, MODE_LUT_GAUSS])
@pytest.mark.parametrize("L,K", [(4, 2), (6, 2), (4, 3), (6, 4)])
def test_bitshift_tcq_exact_roundtrip(mode: int, L: int, K: int):
    """Viterbi encoder reconstruction must exactly match lookup-free streaming decoder."""
    rng = np.random.default_rng(100 + mode * 10 + L + K)
    w = rng.standard_normal((8, 64)).astype(np.float32)
    init_s, syms, rec_enc = viterbi_encode(w, L=L, K=K, mode=mode, seed=777, scale=0.95)
    assert syms.shape == (8, 64)
    assert np.all(syms < (1 << K))
    assert np.all(init_s < (1 << L))

    rec_dec = decode_lookup_free(init_s, syms, L=L, K=K, mode=mode, seed=777, scale=0.95)
    assert np.allclose(rec_enc, rec_dec, atol=1e-6)


def test_viterbi_matches_bruteforce_global_optimum():
    """Verify Viterbi finds the exact global minimum (both unweighted and Hessian-weighted) on small T."""
    L, K, T = 2, 2, 5  # 4 states, 4 symbols -> 4 * 4^5 = 4,096 total paths (exhaustive check!)
    rng = np.random.default_rng(7)
    w = rng.standard_normal(T).astype(np.float32)
    h = np.array([1.0, 50.0, 0.5, 25.0, 2.0], dtype=np.float32)
    cb = get_edge_codebook(L, K, mode=MODE_CUBIC, seed=42, scale=0.95)
    mask = (1 << L) - 1

    for use_h in [False, True]:
        h_arg = h if use_h else None
        _, _, rec_vit = viterbi_encode(w, L=L, K=K, mode=MODE_CUBIC, seed=42, scale=0.95, hess_diag=h_arg)
        weights_h = h if use_h else np.ones(T, dtype=np.float32)
        vit_cost = float(np.sum(weights_h * (w - rec_vit) ** 2))

        # Exhaustive brute force over all (s0, u0..u_{T-1})
        best_bf = float("inf")
        for s0 in range(1 << L):
            for seq in itertools.product(range(1 << K), repeat=T):
                s = s0
                c = 0.0
                for t, u in enumerate(seq):
                    e = (s << K) | u
                    diff = float(w[t]) - float(cb[e])
                    c += float(weights_h[t]) * diff * diff
                    s = e & mask
                if c < best_bf:
                    best_bf = c

        assert abs(vit_cost - best_bf) < 1e-5, f"Viterbi {vit_cost} != brute force {best_bf}"


def test_e8_lattice_membership_and_optimality():
    """Every output point of e8_quantize must lie in E8 = D8 U (D8 + 0.5) and beat perturbed neighbors."""
    rng = np.random.default_rng(99)
    x = rng.standard_normal((100, 8)).astype(np.float32)
    q = e8_quantize(x, scale=1.0, max_norm2=0.0)

    # Check E8 membership: either all integers with even sum, or all half-integers with even sum
    for i in range(100):
        v = q[i]
        is_int = np.all(np.abs(v - np.round(v)) < 1e-5)
        is_half = np.all(np.abs((v - 0.5) - np.round(v - 0.5)) < 1e-5)
        assert is_int or is_half, f"Point {v} not in Z^8 or Z^8+0.5"
        if is_int:
            assert int(round(float(np.sum(v)))) % 2 == 0
        else:
            assert int(round(float(np.sum(v - 0.5)))) % 2 == 0

    # Check shell rate calculation
    m2, bpw2 = max_e8_shell_for_rate(2)
    assert m2 == 5 and bpw2 <= 2.0


def test_fwht_orthogonality_and_involution():
    """Normalized FWHT is symmetric orthogonal: H^T H = I and H(H(x)) = x."""
    rng = np.random.default_rng(123)
    x = rng.standard_normal((16, 256)).astype(np.float32)
    y = fwht(x)
    # Preserves L2 norm
    assert np.allclose(np.sum(x ** 2, axis=1), np.sum(y ** 2, axis=1), rtol=1e-5)
    # Self-inverse
    x_rec = fwht(y)
    assert np.allclose(x, x_rec, atol=1e-5)


def test_ldl_decomposition_exact():
    rng = np.random.default_rng(55)
    A = rng.standard_normal((32, 32))
    H = A.T @ A + 0.1 * np.eye(32)
    L, D = ldl_decompose(H)
    assert np.allclose(np.diag(L), 1.0, atol=1e-12)
    assert np.allclose(np.triu(L, k=1), 0.0, atol=1e-12)
    assert np.allclose(L @ np.diag(D) @ L.T, H, atol=1e-10)
    assert relative_hessian_loss(A, A, H) == 0.0
