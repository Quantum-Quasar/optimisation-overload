"""Pytest suite for Mamba-2 State Space Duality (SSD) Chunkwise Semiseparable Matrix
Decomposition (`frontier-opt-r2-oss-mamba2-ssd-duality`).
"""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    compute_arithmetic_intensity,
    run_chunk_size_sweep,
    run_parity_and_benchmark,
    segsum_stable,
    ssd_chunkwise,
    ssd_naive_quadratic,
    ssd_sequential_recurrence,
    test_segsum_instability_graveyard as eval_segsum_instability_graveyard,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


@pytest.mark.parametrize("t_len,chunk_size", [(128, 32), (192, 24), (256, 64), (512, 64)])
def test_exact_fp64_duality_parity(t_len: int, chunk_size: int) -> None:
    """Sequential O(T), Naive O(T^2), and Chunkwise SSD match to <1e-12 in FP64."""
    rng = np.random.default_rng(100 + t_len)
    n_dim, p_dim = 32, 48
    x = rng.standard_normal((t_len, p_dim)).astype(np.float64)
    log_a = -rng.uniform(0.01, 0.4, size=(t_len,)).astype(np.float64)
    b_mat = rng.standard_normal((t_len, n_dim)).astype(np.float64) / np.sqrt(n_dim)
    c_mat = rng.standard_normal((t_len, n_dim)).astype(np.float64) / np.sqrt(n_dim)

    y_seq, h_seq = ssd_sequential_recurrence(x, log_a, b_mat, c_mat)
    y_quad = ssd_naive_quadratic(x, log_a, b_mat, c_mat)
    y_ssd, h_ssd = ssd_chunkwise(x, log_a, b_mat, c_mat, chunk_size=chunk_size)

    assert np.max(np.abs(y_ssd - y_seq)) < 1e-12
    assert np.max(np.abs(y_ssd - y_quad)) < 1e-12
    assert np.max(np.abs(h_ssd - h_seq)) < 1e-12


def test_chunk_boundary_state_passing_compositionality() -> None:
    """Splitting a sequence at a chunk boundary and passing state reproduces the full run."""
    rng = np.random.default_rng(2026)
    t_len, n_dim, p_dim = 256, 32, 32
    x = rng.standard_normal((t_len, p_dim))
    log_a = -rng.uniform(0.02, 0.3, size=(t_len,))
    b_mat = rng.standard_normal((t_len, n_dim)) / np.sqrt(n_dim)
    c_mat = rng.standard_normal((t_len, n_dim)) / np.sqrt(n_dim)

    y_full, h_full = ssd_chunkwise(x, log_a, b_mat, c_mat, chunk_size=64)

    # First half [0:128], then manually propagate h_first into second half [128:256]
    y_1, h_1 = ssd_chunkwise(x[:128], log_a[:128], b_mat[:128], c_mat[:128], chunk_size=64)
    y_2_zero, h_2_zero = ssd_chunkwise(x[128:], log_a[128:], b_mat[128:], c_mat[128:], chunk_size=64)

    # Analytical state contribution on second half: C_t * exp(cumsum(log_a_2)[t]) * h_1
    a2_cs = np.cumsum(log_a[128:])
    y_2_off = (c_mat[128:] * np.exp(a2_cs)[:, None]) @ h_1
    h_2_combined = np.exp(a2_cs[-1]) * h_1 + h_2_zero

    assert np.max(np.abs(y_1 - y_full[:128])) < 1e-12
    assert np.max(np.abs((y_2_zero + y_2_off) - y_full[128:])) < 1e-12
    assert np.max(np.abs(h_2_combined - h_full)) < 1e-12


def test_zero_decay_resets_history_cleanly() -> None:
    """Extreme negative log-decay (a_t -> 0) resets state without NaN/Inf and matches sequential."""
    rng = np.random.default_rng(77)
    t_len, n_dim, p_dim = 128, 16, 16
    x = rng.standard_normal((t_len, p_dim))
    log_a = -rng.uniform(0.05, 0.2, size=(t_len,))
    # Insert hard memory resets at token 64 (chunk boundary) and token 90 (mid-chunk)
    log_a[64] = -1000.0
    log_a[90] = -1000.0
    b_mat = rng.standard_normal((t_len, n_dim)) / np.sqrt(n_dim)
    c_mat = rng.standard_normal((t_len, n_dim)) / np.sqrt(n_dim)

    y_seq, h_seq = ssd_sequential_recurrence(x, log_a, b_mat, c_mat)
    y_ssd, h_ssd = ssd_chunkwise(x, log_a, b_mat, c_mat, chunk_size=32)

    assert np.all(np.isfinite(y_ssd))
    assert np.all(np.isfinite(h_ssd))
    assert np.max(np.abs(y_ssd - y_seq)) < 1e-12
    assert np.max(np.abs(h_ssd - h_seq)) < 1e-12


def test_linearity_in_input_x() -> None:
    """SSD operator is strictly linear in X: SSD(alpha*X1 + beta*X2) = alpha*SSD(X1) + beta*SSD(X2)."""
    rng = np.random.default_rng(99)
    t_len, n_dim, p_dim = 128, 16, 24
    x1 = rng.standard_normal((t_len, p_dim))
    x2 = rng.standard_normal((t_len, p_dim))
    log_a = -rng.uniform(0.01, 0.3, size=(t_len,))
    b_mat = rng.standard_normal((t_len, n_dim)) / np.sqrt(n_dim)
    c_mat = rng.standard_normal((t_len, n_dim)) / np.sqrt(n_dim)

    alpha, beta = 2.5, -1.75
    y1, _ = ssd_chunkwise(x1, log_a, b_mat, c_mat, chunk_size=32)
    y2, _ = ssd_chunkwise(x2, log_a, b_mat, c_mat, chunk_size=32)
    y12, _ = ssd_chunkwise(alpha * x1 + beta * x2, log_a, b_mat, c_mat, chunk_size=32)

    assert np.max(np.abs(y12 - (alpha * y1 + beta * y2))) < 1e-12


def test_arithmetic_intensity_and_flop_dominance() -> None:
    """Chunkwise SSD achieves >40x AI over sequential and 16x FLOP reduction over quadratic at T=2048."""
    ai = compute_arithmetic_intensity(t_len=2048, n_dim=64, p_dim=64, chunk_size=64)
    seq_flops, _, seq_ai = ai["sequential"]
    quad_flops, _, _ = ai["naive_quadratic"]
    ssd_flops, _, ssd_ai = ai["chunkwise_ssd"]

    assert seq_ai < 1.0
    assert ssd_ai > 40.0
    assert ssd_ai / seq_ai > 40.0
    assert pytest.approx(quad_flops / ssd_flops, rel=1e-9) == 16.0
    assert ssd_flops > seq_flops  # Trades modest extra intra-chunk FLOPs for 44x higher AI


def test_segsum_instability_graveyard_reproduction() -> None:
    """`segsum_unstable` exhibits >100x worse FP32 cancellation error than `segsum_stable`."""
    err_stable, err_unstable, _ = eval_segsum_instability_graveyard(t_len=512, seed=42)
    assert err_stable < 1e-6
    assert err_unstable / max(err_stable, 1e-15) > 100.0


def test_chunk_size_u_shaped_latency_and_speedup() -> None:
    """Optimal chunk size Q=64 beats both small-chunk (Q=8) and oversized-chunk (Q=512) extremes."""
    sweep = run_chunk_size_sweep(
        t_len=1024, chunk_sizes=(8, 32, 64, 256, 512), n_dim=64, p_dim=64, seed=42
    )
    assert sweep[64][0] < sweep[8][0]
    assert sweep[64][0] < sweep[512][0]
    # Arithmetic intensity strictly increases with Q
    assert sweep[8][1] < sweep[32][1] < sweep[64][1] < sweep[256][1] < sweep[512][1]
    # All chunk sizes maintain exact FP64 parity
    for _, _, err in sweep.values():
        assert err < 1e-12

    bench = run_parity_and_benchmark(seq_lengths=(1024,), chunk_size=64, n_dim=64, p_dim=64, seed=42)
    assert bench[1024].cpu_speedup_vs_seq > 2.0
    assert bench[1024].cpu_speedup_vs_quad > 8.0


def test_lean_proofs_pure_init_and_compile() -> None:
    """`proofs.lean` compiles cleanly with pure Init (>=8 theorems, 0 Mathlib/sorry/axiom)."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text
    assert not re.search(r"\bsorry\b", text)
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", text, re.MULTILINE)
    assert len(theorems) >= 8

    proc = subprocess.run([str(LEAN_BIN), str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed: {proc.stderr}"
