"""Pytest suite for Achlioptas Sparse Ternary & Kane-Nelson OSNAP JL projections."""

from __future__ import annotations

import math
import pathlib
import re
import subprocess

import numpy as np

import sim

LEAN_BIN = "/home/spark/.elan/bin/lean"
LAB_DIR = pathlib.Path(__file__).resolve().parent


def test_osnap_column_structure_exact_s_distinct_nonzeros() -> None:
    osnap = sim.OSNAPSketch.create(k=256, d=1024, s=16, seed=7)
    S = osnap.to_dense_matrix()
    col_nnz = np.count_nonzero(S, axis=0)
    assert np.all(col_nnz == 16)
    col_sq_norms = np.sum(S * S, axis=0)
    assert float(np.max(np.abs(col_sq_norms - 1.0))) < 1e-12


def test_osnap_sparse_vs_dense_algebraic_parity() -> None:
    rng = np.random.default_rng(11)
    X = rng.standard_normal((32, 1024))
    osnap = sim.OSNAPSketch.create(k=160, d=1024, s=8, seed=13)
    Y_sparse = osnap.project(X)
    Y_dense = X @ osnap.to_dense_matrix().T
    assert float(np.max(np.abs(Y_sparse - Y_dense))) < 1e-12


def test_achlioptas_ternary_sparsity_and_zero_inner_mults() -> None:
    ach = sim.AchlioptasJL.create(k=300, d=2000, seed=19)
    ops = ach.ops_per_vec()
    assert ops["inner_mults"] == 0
    density = ops["nnz"] / (300 * 2000)
    assert abs(density - (1.0 / 3.0)) < 0.005


def test_unbiased_squared_norm_expectation() -> None:
    ub = sim.run_unbiasedness_check(n_trials=120, seed=sim.DEFAULT_SEED)
    assert abs(ub["gaussian_mean_ratio"] - 1.0) < 0.03
    assert abs(ub["achlioptas_mean_ratio"] - 1.0) < 0.03
    assert abs(ub["osnap_mean_ratio"] - 1.0) < 0.03


def test_polarization_identity_holds_empirically() -> None:
    rng = np.random.default_rng(23)
    u = rng.standard_normal((1, 512))
    v = rng.standard_normal((1, 512))
    osnap = sim.OSNAPSketch.create(k=128, d=512, s=8, seed=29)
    su = osnap.project(u)[0]
    sv = osnap.project(v)[0]
    lhs = float(np.sum((su + sv) ** 2) - np.sum((su - sv) ** 2))
    rhs = 4.0 * float(np.dot(su, sv))
    assert abs(lhs - rhs) < 1e-11


def test_osnap_20x_and_16x_flop_reduction_and_distortion() -> None:
    b = sim.run_jl_benchmark()
    assert b["osnap_20x"]["nnz_reduction_x"] == 20.0
    assert b["osnap_20x"]["flop_reduction_x"] > 39.0
    assert b["osnap_16x"]["nnz_reduction_x"] == 16.0
    assert b["osnap_16x"]["flop_reduction_x"] > 31.0
    assert b["osnap_20x"]["metrics"]["p95_pair_dist"] < 0.20
    assert b["osnap_20x"]["metrics"]["max_ip_err"] < 0.25


def test_graveyard_countsketch_vs_osnap_and_bias_probes() -> None:
    g = sim.probe_graveyard_failures()
    assert g["G1_countsketch_s1_sparse_collision_collapse"]["countsketch_s1_max_pair_dist"] == 1.0
    assert g["G1_countsketch_s1_sparse_collision_collapse"]["osnap_s8_max_pair_dist"] <= 0.5 + 1e-12
    assert math.isclose(g["G2_unscaled_achlioptas_3x_norm_bias"]["mean_norm_ratio"], 1.0 / 3.0, rel_tol=0.05)
    assert g["G3_unsigned_osnap_positive_vector_blowup"]["mean_norm_ratio"] > 50.0
    assert g["G4_dense_matmul_of_sparse_osnap_waste"]["wasted_nnz_ratio_x"] == 20.0


def test_determinism_across_runs() -> None:
    b1 = sim.run_jl_benchmark(seed=999)
    b2 = sim.run_jl_benchmark(seed=999)
    assert b1["osnap_20x"]["metrics"] == b2["osnap_20x"]["metrics"]
    assert b1["achlioptas"]["metrics"] == b2["achlioptas"]["metrics"]


def test_lean4_proofs_pure_init_and_zero_warnings() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    src = re.sub(r"/-.*?-/", "", lean_file.read_text(encoding="utf-8"), flags=re.S)
    assert not re.search(r"(?m)^\s*import\s+Mathlib", src)
    assert not re.search(r"(?m)^[^/-]*\bsorry\b", src)
    assert not re.search(r"(?m)^\s*axiom\b", src)
    assert len(re.findall(r"(?m)^\s*theorem\s+(\w+)", src)) >= 10
    res = subprocess.run([LEAN_BIN, str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert res.stderr.strip() == ""
