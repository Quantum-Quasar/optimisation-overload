"""Pytest suite for Oseledets TT-SVD & Optimal Core-Order TT-Matvec."""

from __future__ import annotations

import math
import pathlib
import re
import subprocess

import numpy as np

import sim

LEAN_BIN = "/home/spark/.elan/bin/lean"
LAB_DIR = pathlib.Path(__file__).resolve().parent


def test_full_rank_tt_svd_exact_reconstruction() -> None:
    rng = np.random.default_rng(42)
    T = rng.standard_normal((3, 4, 5, 3))
    cores, eps_sq = sim.tt_svd(T, max_rank=None)
    T_rec = sim.tt_reconstruct(cores)
    assert sum(eps_sq) == 0.0
    assert float(np.linalg.norm(T - T_rec)) < 1e-12


def test_full_rank_tt_matrix_matvec_parity_both_orders() -> None:
    ex = sim.run_exactness_and_oseledets_check()
    assert ex["full_recon_frob_err"] < 1e-12
    assert ex["full_matvec_max_err"] < 1e-12
    assert ex["ltr_vs_rtl_max_err"] < 1e-12


def test_tt_embedding_row_lookup_exact() -> None:
    rng = np.random.default_rng(7)
    out_modes = (4, 8, 4)
    in_modes = (4, 4, 4)
    cores = sim.make_random_tt_cores(out_modes, in_modes, rank=4, seed=7)
    W = sim.tt_matrix_to_dense(cores)
    for tok in [0, 1, 17, 63, 127]:
        row_tt = sim.tt_embedding_lookup(cores, tok)
        assert float(np.max(np.abs(row_tt - W[tok, :]))) < 1e-12


def test_oseledets_pythagorean_bound_across_ranks() -> None:
    ex = sim.run_exactness_and_oseledets_check()
    prev_err = float("inf")
    for rc in ex["rank_checks"]:
        assert rc["bound_holds"]
        assert rc["actual_frob_err"] <= rc["oseledets_bound"] + 1e-12
        assert rc["matvec_consistency_err"] < 1e-12
        assert rc["actual_frob_err"] <= prev_err + 1e-12
        prev_err = rc["actual_frob_err"]


def test_left_orthogonality_of_tt_svd_cores() -> None:
    rng = np.random.default_rng(99)
    T = rng.standard_normal((4, 4, 4, 4))
    cores, _ = sim.tt_svd(T, max_rank=6)
    for g in cores[:-1]:
        r_prev, n_i, r_next = g.shape
        U = g.reshape(r_prev * n_i, r_next)
        gram = U.T @ U
        assert float(np.max(np.abs(gram - np.eye(r_next)))) < 1e-12


def test_compression_1024_and_4096_and_llm_scale() -> None:
    b = sim.run_compression_and_speed_benchmark()
    m1 = b["matrix_1024"]
    m4 = b["matrix_4096"]
    llm = b["llm_embed_65536x4096"]
    assert m1["tt_params"] == 896
    assert m1["tt_macs"] == 229376
    assert m4["tt_params"] == 1152
    assert m4["tt_macs"] == 1179648
    assert m4["exact_parity_max_err"] < 1e-12
    assert llm["tt_r16_params"] == 69632
    assert llm["r16_compression_x"] > 3855.0


def test_asymmetric_contraction_order_10x_mac_separation() -> None:
    g = sim.probe_graveyard_failures()
    g4 = g["G4_suboptimal_contraction_order_blowup"]
    assert g4["optimal_rtl_macs"] == 65536
    assert g4["suboptimal_ltr_macs"] == 655360
    assert math.isclose(g4["order_mac_blowup_x"], 10.0, rel_tol=1e-12)
    assert g4["rtl_vs_ltr_max_err"] < 1e-12


def test_graveyard_failure_modes_quantified() -> None:
    g = sim.probe_graveyard_failures()
    assert g["G1_naive_materialize_before_matvec"]["wasted_flop_ratio_x"] > 14.2
    assert g["G2_rank1_overtruncation_accuracy_collapse"]["rel_frob_err"] > 0.95
    assert g["G3_full_rank_tt_unstructured_bloat"]["param_bloat_x"] > 2.0


def test_determinism_across_runs() -> None:
    r1 = sim.run_exactness_and_oseledets_check(seed=1234)
    r2 = sim.run_exactness_and_oseledets_check(seed=1234)
    assert r1 == r2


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
