"""Unit and numerical-parity tests for `quip-sharp-e8-lattice-quant`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    evaluate_quip_sharp,
    fwht_1d,
    generate_coherent_weight_matrix,
    nearest_d8,
    nearest_e8,
    rht_forward,
    rht_inverse,
    run_all_benchmarks,
)


def test_fwht_and_rht_exact_orthogonality() -> None:
    rng = np.random.default_rng(7)
    W = rng.standard_normal((64, 64))
    sL = rng.choice([-1.0, 1.0], size=64)
    sR = rng.choice([-1.0, 1.0], size=64)
    W_rot = rht_forward(W, sL, sR)
    W_rec = rht_inverse(W_rot, sL, sR)
    assert np.max(np.abs(W - W_rec)) < 1e-12
    assert abs(np.linalg.norm(W) - np.linalg.norm(W_rot)) < 1e-11


def test_d8_parity_condition_exact() -> None:
    rng = np.random.default_rng(13)
    V = rng.standard_normal((256, 8)) * 3.0
    Q = nearest_d8(V)
    # Every vector in D8 must have integer coordinates with even sum
    assert np.all(Q == np.round(Q))
    sums = np.sum(Q.astype(np.int64), axis=-1)
    assert np.all((sums % 2) == 0)


def test_e8_lattice_membership_exact() -> None:
    rng = np.random.default_rng(19)
    V = rng.standard_normal((256, 8)) * 2.5
    Q = nearest_e8(V)
    # 2*Q must have all even or all odd integers, and sum(Q) must be an even integer
    Q2 = np.round(2.0 * Q).astype(np.int64)
    assert np.all(np.abs(2.0 * Q - Q2) < 1e-12)
    same_parity = np.all((Q2 % 2) == (Q2[:, :1] % 2), axis=-1)
    assert np.all(same_parity)
    sum_2q = np.sum(Q2, axis=-1)
    assert np.all((sum_2q % 4) == 0)


def test_e8_idempotence_on_lattice_points() -> None:
    rng = np.random.default_rng(29)
    V = rng.standard_normal((128, 8)) * 2.0
    Q1 = nearest_e8(V)
    Q2 = nearest_e8(Q1)
    assert np.max(np.abs(Q1 - Q2)) == 0.0


def test_quip_sharp_beats_scalar_and_no_hadamard_baselines() -> None:
    W = generate_coherent_weight_matrix(seed=41, m=128, n=128, outlier_mag=20.0)
    res = evaluate_quip_sharp(W, seed=42)
    assert res["alg2"].sqnr_db >= res["d1"].sqnr_db + 5.5
    assert res["alg2"].sqnr_db >= res["d2"].sqnr_db + 2.0
    assert res["alg2"].eff_decode_bw_gbs > res["d3"].eff_decode_bw_gbs * 4.0


def test_benchmarks_deterministic() -> None:
    r1 = run_all_benchmarks()
    r2 = run_all_benchmarks()
    assert len(r1) == 3
    for a, b in zip(r1, r2):
        assert a["alg2"].sqnr_db == b["alg2"].sqnr_db
