"""Pytest suite for Fenwick Tree O(log V) Dynamic Weighted Sampling & Binary Lifting."""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np

import sim

LEAN_BIN = "/home/spark/.elan/bin/lean"
LAB_DIR = pathlib.Path(__file__).resolve().parent


def test_exact_prefix_sums_and_point_updates() -> None:
    rng = np.random.default_rng(7)
    V = 257  # non-power-of-2 vocabulary size
    w = rng.integers(0, 500, size=V).tolist()
    f = sim.FenwickFixedPointSampler(w)
    for i in range(1, V + 1):
        assert f.prefix_sum(i) == sum(w[:i])
    for _ in range(100):
        idx = int(rng.integers(0, V))
        new_w = int(rng.integers(0, 1000))
        w[idx] = new_w
        f.update(idx, new_w)
    assert f.total_weight() == sum(w)
    for i in (1, 17, 128, 200, V):
        assert f.prefix_sum(i) == sum(w[:i])


def test_banned_zero_weight_tokens_never_sampled() -> None:
    # Weights with zero-weight gaps at beginning, middle, and end
    w = [0, 0, 5, 0, 0, 0, 3, 0, 2, 0]
    f = sim.FenwickFixedPointSampler(w)
    tot = f.total_weight()
    assert tot == 10
    sampled = [f.sample_from_u(u) for u in range(1, tot + 1)]
    assert sampled == [2, 2, 2, 2, 2, 6, 6, 6, 8, 8]
    for tok in sampled:
        assert w[tok] > 0


def test_binary_lifting_boundary_conditions_u1_and_utotal() -> None:
    w = [10, 0, 20, 0, 30]
    f = sim.FenwickFixedPointSampler(w)
    assert f.sample_from_u(1) == 0
    assert f.sample_from_u(10) == 0
    assert f.sample_from_u(11) == 2
    assert f.sample_from_u(30) == 2
    assert f.sample_from_u(31) == 4
    assert f.sample_from_u(60) == 4


def test_non_power_of_two_vocab_exact_equivalence_to_naive_cdf() -> None:
    rng = np.random.default_rng(19)
    V = 1000
    w = rng.integers(0, 100, size=V).tolist()
    naive = sim.NaiveCDFSampler(w)
    fen = sim.FenwickFixedPointSampler(w)
    for _ in range(200):
        idx = int(rng.integers(0, V))
        new_w = 0 if rng.random() < 0.3 else int(rng.integers(1, 200))
        naive.update(idx, new_w)
        fen.update(idx, new_w)
        tot = fen.total_weight()
        u = int(rng.integers(1, tot + 1))
        assert fen.sample_from_u(u) == naive.sample_from_u(u)


def test_logarithmic_op_scaling_vs_linear_cdf() -> None:
    r16 = sim.run_dynamic_sampling_benchmark(V=16384, Q=500)
    r65 = sim.run_dynamic_sampling_benchmark(V=65536, Q=500)
    assert r16["mismatches"] == 0
    assert r65["mismatches"] == 0
    # Naive ops scale 4x from 16K -> 65K, while Fenwick ops grow by < 1.2x (14 -> 16)
    naive_growth = r65["naive_ops"] / r16["naive_ops"]
    fenwick_growth = r65["fenwick_ops"] / r16["fenwick_ops"]
    assert 3.95 <= naive_growth <= 4.05
    assert fenwick_growth < 1.20


def test_binary_lifting_beats_log2sq_probes_with_exact_parity() -> None:
    g = sim.probe_graveyard_failures()
    assert g["G2_naive_O_log2sq_binary_search_fenwick"]["probe_bloat_x"] > 4.0


def test_fixed_point_eliminates_float64_subtraction_drift() -> None:
    g = sim.probe_graveyard_failures()
    assert g["G3_float64_subtraction_drift"]["float64_phantom_residual"] > 1e-4
    assert g["G3_float64_subtraction_drift"]["fixed_point_residual"] == 0


def test_determinism_across_runs() -> None:
    r1 = sim.run_dynamic_sampling_benchmark(V=4096, Q=200, seed=123)
    r2 = sim.run_dynamic_sampling_benchmark(V=4096, Q=200, seed=123)
    assert r1["fenwick_ops"] == r2["fenwick_ops"]
    assert r1["mismatches"] == r2["mismatches"] == 0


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
