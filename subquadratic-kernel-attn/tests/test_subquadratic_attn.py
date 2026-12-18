"""Unit and numerical-parity tests for `subquadratic-kernel-attn`."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from src.attention_methods import (
    _sample_orthogonal_gaussian,
    causal_linear_attention_log_stabilized,
    causal_linear_attention_naive,
    exact_softmax_attention,
    favor_plus_attention,
    favor_plus_kernel_variance_theoretical,
    fmm_1d_tree_attention,
    hedgehog_attention,
    hyper_attention,
    rc_hyper_hedgehog_attention,
    sa_fmm_attention,
)
from src.benchmarks import make_niah_workload, run_safmm_scaling_benchmark
from src.roofline_model import B200_SXM, H100_SXM5, estimate_attention_latency_ms, find_wallclock_crossover


def test_exact_softmax_properties():
    rng = np.random.default_rng(0)
    Q = rng.standard_normal((32, 16))
    K = rng.standard_normal((32, 16))
    V = rng.standard_normal((32, 16))

    O_full, W_full = exact_softmax_attention(Q, K, V, causal=False, return_weights=True)
    assert np.allclose(np.sum(W_full, axis=-1), 1.0, atol=1e-13)
    assert np.all(W_full >= 0.0)
    assert O_full.shape == V.shape

    O_causal, W_causal = exact_softmax_attention(Q, K, V, causal=True, return_weights=True)
    assert np.allclose(np.sum(W_causal, axis=-1), 1.0, atol=1e-13)
    assert np.all(np.triu(W_causal, k=1) == 0.0)
    assert np.allclose(O_causal[0], V[0], atol=1e-13)


def test_favor_plus_variance_formula_and_explosion():
    d = 64
    u = np.zeros(d)
    u[0] = 1.0
    m = 256
    for beta in (1.0, 4.0, 8.0, 12.0):
        q = u * (math.sqrt(beta) * (d ** 0.25))
        k = q.copy()
        rel_var = favor_plus_kernel_variance_theoretical(q, k, m)
        expected = math.expm1(4.0 * beta) / m
        assert math.isclose(rel_var, expected, rel_tol=1e-12)
    assert favor_plus_kernel_variance_theoretical(
        u * (math.sqrt(4.0) * (d ** 0.25)),
        u * (math.sqrt(4.0) * (d ** 0.25)),
        m,
    ) > 3e4


def test_sa_fmm_exact_needle_recall_and_accuracy():
    for beta in (1.0, 4.0, 8.0, 12.0):
        Q, K, V, pairs = make_niah_workload(L=256, d=64, beta=beta, num_needles=8, seed=11)
        O_exact, _ = exact_softmax_attention(Q, K, V, causal=False)
        O_safmm, stats = sa_fmm_attention(
            Q, K, V, leaf_size=16, multipole_tol=0.55, mass_eps=1e-4, return_stats=True
        )
        rel_l2 = np.linalg.norm(O_safmm - O_exact) / np.linalg.norm(O_exact)
        assert rel_l2 <= 0.01, f"SA-FMM rel_l2={rel_l2} at beta={beta}"
        assert stats["exact_fraction"] < 0.20
        for qp, _ in pairs:
            cos = float(np.dot(O_safmm[qp], O_exact[qp]) / (np.linalg.norm(O_safmm[qp]) * np.linalg.norm(O_exact[qp])))
            assert cos >= 0.99, f"Missed needle at beta={beta}, cos={cos}"


def test_sa_fmm_subquadratic_scaling():
    rows = run_safmm_scaling_benchmark(seq_lengths=(256, 512), beta=12.0, d=64, seed=42)
    assert rows[1]["exact_fraction"] < rows[0]["exact_fraction"]
    assert all(r["needle_recall"] == 1.0 and r["rel_l2"] <= 0.01 for r in rows)


def test_rc_hyper_hedgehog_sharp_regime():
    Q, K, V, pairs = make_niah_workload(L=256, d=64, beta=12.0, num_needles=8, seed=19)
    O_exact, _ = exact_softmax_attention(Q, K, V, causal=False)
    O_rc = rc_hyper_hedgehog_attention(Q, K, V, heavy_hitter_k=32, block_size=32)
    rel_l2 = np.linalg.norm(O_rc - O_exact) / np.linalg.norm(O_exact)
    assert rel_l2 <= 0.02


def test_baselines_smoke_and_niah_collapse():
    Q, K, V, pairs = make_niah_workload(L=256, d=64, beta=12.0, num_needles=8, seed=42)
    O_exact, _ = exact_softmax_attention(Q, K, V, causal=False)

    O_favor = favor_plus_attention(Q, K, V, num_features=128, seed=42)
    O_hedge = hedgehog_attention(Q, K, V, rank=32, seed=42)
    O_hyper = hyper_attention(Q, K, V, block_size=32, num_samples=32, seed=42)
    O_fmm1d = fmm_1d_tree_attention(Q, K, V, leaf_size=32, near_blocks=1)

    for arr in (O_favor, O_hedge, O_hyper, O_fmm1d):
        assert arr.shape == O_exact.shape
        assert np.all(np.isfinite(arr))

    assert np.linalg.norm(O_hedge - O_exact) / np.linalg.norm(O_exact) > 0.50
    assert np.linalg.norm(O_fmm1d - O_exact) / np.linalg.norm(O_exact) > 0.50


def test_causal_log_stabilized_parity_and_non_overflow():
    rng = np.random.default_rng(7)
    L, d, m = 256, 32, 64
    omega = _sample_orthogonal_gaussian(m, d, rng)

    for beta in (1.0, 4.0, 12.0):
        Q = rng.standard_normal((L, d))
        Q = Q / np.linalg.norm(Q, axis=-1, keepdims=True) * (math.sqrt(beta) * (d ** 0.25))
        K = rng.standard_normal((L, d))
        K = K / np.linalg.norm(K, axis=-1, keepdims=True) * (math.sqrt(beta) * (d ** 0.25))
        V = rng.standard_normal((L, d))

        O_stab, stab_bad = causal_linear_attention_log_stabilized(Q, K, V, omega)
        O_ref64, ref_bad = causal_linear_attention_naive(Q, K, V, omega, dtype=np.float64)
        assert not stab_bad
        assert not ref_bad
        rel_err = np.linalg.norm(O_stab - O_ref64) / np.linalg.norm(O_ref64)
        assert rel_err < 1e-9

    # At beta=12, naive FP16 overflows while log-stabilized remains finite
    _, fp16_bad = causal_linear_attention_naive(Q, K, V, omega, dtype=np.float16)
    assert fp16_bad


def test_roofline_crossover_monotonicity():
    for hw in (H100_SXM5, B200_SXM):
        l_star_safmm = find_wallclock_crossover("sa_fmm", hw=hw)
        l_star_hyper = find_wallclock_crossover("hyper_attn", hw=hw)
        assert 1024 < l_star_safmm < l_star_hyper < 32768

        t_fa3_small = estimate_attention_latency_ms("fa3", 1024, hw=hw)["latency_ms"]
        t_safmm_small = estimate_attention_latency_ms("sa_fmm", 1024, hw=hw)["latency_ms"]
        assert t_fa3_small < t_safmm_small

        t_fa3_large = estimate_attention_latency_ms("fa3", 65536, hw=hw)["latency_ms"]
        t_safmm_large = estimate_attention_latency_ms("sa_fmm", 65536, hw=hw)["latency_ms"]
        assert t_safmm_large * 10.0 < t_fa3_large


def test_lean4_proofs_compile_cleanly():
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if not lean_bin:
        pytest.skip("lean binary not available")
    proofs_file = LAB_DIR / "proofs.lean"
    proc = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
