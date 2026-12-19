"""Pytest suite for 2:4 Structured Sparsity, Channel-Permutation Algebra & Compressed GEMM."""

from __future__ import annotations

import itertools
import math
import pathlib
import re
import subprocess

import numpy as np

import sim

LEAN_BIN = "/home/spark/.elan/bin/lean"
LAB_DIR = pathlib.Path(__file__).resolve().parent


def test_top2_group_l2_optimality_exhaustive() -> None:
    """Exhaustively check all C(4,2)=6 masks on random 4-element vectors."""
    rng = np.random.default_rng(7)
    W = rng.standard_normal((16, 10))
    W_24 = sim.prune_2to4_masked(W)
    for g in range(4):
        for n in range(10):
            blk = W[4 * g : 4 * g + 4, n]
            pruned = W_24[4 * g : 4 * g + 4, n]
            err_top2 = float(np.sum((blk - pruned) ** 2))
            for keep in itertools.combinations(range(4), 2):
                cand = np.zeros(4)
                cand[list(keep)] = blk[list(keep)]
                err_cand = float(np.sum((blk - cand) ** 2))
                assert err_top2 <= err_cand + 1e-12


def test_2bit_metadata_pack_unpack_roundtrip_exact() -> None:
    rng = np.random.default_rng(13)
    W = rng.standard_normal((64, 32))
    W_masked = sim.prune_2to4_masked(W)
    vals, meta = sim.compress_2to4(W)
    assert vals.shape == (32, 32)
    assert meta.shape == (8, 32)
    assert meta.dtype == np.uint8
    W_rec = sim.decompress_2to4(vals, meta)
    assert float(np.max(np.abs(W_rec - W_masked))) == 0.0


def test_compressed_2to4_gemm_exact_equivalence_and_mac_halving() -> None:
    rng = np.random.default_rng(19)
    B, K, N = 16, 128, 96
    X = rng.standard_normal((B, K))
    W = rng.standard_normal((K, N))
    vals, meta = sim.compress_2to4(W)
    W_masked = sim.prune_2to4_masked(W)
    Y_ref = X @ W_masked
    Y_comp, sparse_macs = sim.compressed_2to4_gemm(X, vals, meta)
    assert float(np.max(np.abs(Y_comp - Y_ref))) < 1e-12
    assert sparse_macs == B * (K // 2) * N
    assert 2 * sparse_macs == B * K * N


def test_permutation_algebraic_invariance_xp_ptw() -> None:
    rng = np.random.default_rng(29)
    X = rng.standard_normal((24, 128))
    W = rng.standard_normal((128, 64))
    perm = rng.permutation(128)
    Y_orig = X @ W
    Y_perm = X[:, perm] @ W[perm, :]
    assert float(np.max(np.abs(Y_orig - Y_perm))) < 1e-12


def test_outlier_collision_exact_zero_loss_resolution() -> None:
    """4 outlier channels clustered in group 0 + 4 zero channels in group 1 -> exact 0 loss after perm."""
    W = np.zeros((8, 16), dtype=np.float64)
    W[0:4, :] = 10.0  # all 4 outliers collide in 4-group 0!
    unperm_loss = sim.total_2to4_l2_loss(W)
    assert unperm_loss == 2 * 16 * 100.0
    perm, info = sim.optimize_channel_permutation_2to4(W, n_swap_rounds=1)
    assert info["final_l2_loss"] == 0.0
    assert sim.total_2to4_l2_loss(W[perm, :]) == 0.0


def test_fp16_storage_exact_43_75_pct_savings_vs_csr_overhead() -> None:
    st = sim.fp16_storage_bytes(512, 512)
    assert st["dense_bytes"] == 524288
    assert st["sparse_2to4_total_bytes"] == 294912
    assert math.isclose(st["sparse_2to4_savings_pct"], 43.75, rel_tol=1e-12)
    assert st["unstructured_csr_50pct_bytes"] > st["dense_bytes"]


def test_edge_cases_ties_and_zeros() -> None:
    """All-equal and all-zero blocks still produce valid 2-of-4 metadata and exact GEMM parity."""
    W_eq = np.ones((16, 8), dtype=np.float64) * 3.5
    W_zero = np.zeros((16, 8), dtype=np.float64)
    X = np.ones((4, 16), dtype=np.float64)
    for W in (W_eq, W_zero):
        vals, meta = sim.compress_2to4(W)
        Y_comp, _ = sim.compressed_2to4_gemm(X, vals, meta)
        Y_ref = X @ sim.prune_2to4_masked(W)
        assert float(np.max(np.abs(Y_comp - Y_ref))) < 1e-12


def test_benchmark_512x512_permutation_gain_and_graveyard() -> None:
    b = sim.run_2to4_benchmark()
    assert b["permuted_2to4"]["weight_l2_loss_reduction_x"] > 10.0
    assert b["permuted_2to4"]["gemm_rel_err_reduction_x"] > 3.0
    assert b["permuted_2to4"]["strict_monotone_ok"]
    g = sim.probe_graveyard_failures()
    assert g["G3_broken_activation_alignment_unpermuted_X"]["misaligned_gemm_rel_err"] > 1.0


def test_lean4_proofs_pure_init_and_zero_warnings() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    src = re.sub(r"/-.*?-/", "", lean_file.read_text(encoding="utf-8"), flags=re.S)
    assert not re.search(r"(?m)^\s*import\s+Mathlib", src)
    assert not re.search(r"(?m)^[^/-]*\bsorry\b", src)
    assert not re.search(r"(?m)^\s*axiom\b", src)
    assert len(re.findall(r"(?m)^\s*theorem\s+(\w+)", src)) >= 12
    res = subprocess.run([LEAN_BIN, str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert res.stderr.strip() == ""
