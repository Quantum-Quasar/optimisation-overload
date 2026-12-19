"""Pytest suite for `frontier-opt-r12-fft-bluestein-chirp-z-arbitrary` (>= 8 tests)."""

from __future__ import annotations

import pathlib
import re
import subprocess
import numpy as np

from sim import (
    bluestein_czt,
    bluestein_dft,
    bluestein_idft,
    naive_dft,
    next_pow2_bluestein,
    run_benchmark_suite,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def test_prime_lengths_exactness() -> None:
    """Bluestein DFT matches naive DFT and np.fft.fft (< 1e-10) on primes 7, 13, 127, 1009."""
    rng = np.random.default_rng(11)
    for N in (7, 13, 127, 1009):
        x = rng.standard_normal(N) + 1.0j * rng.standard_normal(N)
        X_blu = bluestein_dft(x)
        assert float(np.max(np.abs(X_blu - naive_dft(x)))) < 1e-10
        assert float(np.max(np.abs(X_blu - np.fft.fft(x)))) < 1e-10


def test_power_of_two_lengths() -> None:
    """Scratch radix-2 path matches np.fft.fft (< 1e-12) on power-of-2 lengths."""
    rng = np.random.default_rng(12)
    for N in (1, 2, 16, 256, 1024):
        x = rng.standard_normal(N) + 1.0j * rng.standard_normal(N)
        X_blu = bluestein_dft(x)
        assert float(np.max(np.abs(X_blu - np.fft.fft(x)))) < 1e-12


def test_odd_composite_lengths() -> None:
    """Bluestein DFT matches naive DFT (< 1e-10) on odd composite lengths (9, 15, 45, 315)."""
    rng = np.random.default_rng(13)
    for N in (9, 15, 45, 315):
        x = rng.standard_normal(N) + 1.0j * rng.standard_normal(N)
        X_blu = bluestein_dft(x)
        assert float(np.max(np.abs(X_blu - naive_dft(x)))) < 1e-10
        assert float(np.max(np.abs(X_blu - np.fft.fft(x)))) < 1e-10


def test_inverse_roundtrip_exact() -> None:
    """bluestein_idft(bluestein_dft(x)) recovers x to < 1e-12 on prime and composite lengths."""
    rng = np.random.default_rng(14)
    for N in (7, 31, 105, 509, 1009):
        x = rng.standard_normal(N) + 1.0j * rng.standard_normal(N)
        x_rec = bluestein_idft(bluestein_dft(x))
        assert float(np.max(np.abs(x_rec - x))) < 1e-12


def test_parseval_energy_conservation() -> None:
    """Parseval's theorem holds to < 1e-13 relative error across arbitrary lengths."""
    rng = np.random.default_rng(15)
    for N in (13, 127, 257, 1009):
        x = rng.standard_normal(N) + 1.0j * rng.standard_normal(N)
        X = bluestein_dft(x)
        e_time = float(np.sum(np.abs(x) ** 2))
        e_freq = float(np.sum(np.abs(X) ** 2)) / float(N)
        assert abs(e_freq - e_time) / e_time < 1e-13


def test_general_chirp_z_spiral_zoom_contour() -> None:
    """General Bluestein CZT matches direct z-plane spiral contour evaluation (< 1e-10)."""
    rng = np.random.default_rng(16)
    N, M_out = 97, 64
    x = rng.standard_normal(N) + 1.0j * rng.standard_normal(N)
    # Zoom into frequency band [0.15*2pi, 0.35*2pi] with slight radial decay
    A = 0.99 * np.exp(1.0j * 0.15 * 2.0 * np.pi)
    W = 0.9995 * np.exp(-1.0j * (0.20 * 2.0 * np.pi) / M_out)

    czt_fast = bluestein_czt(x, M_out=M_out, W=W, A=A)
    n = np.arange(N, dtype=np.float64)
    k = np.arange(M_out, dtype=np.float64)[:, None]
    czt_direct = ((A ** (-n[None, :])) * (W ** (k * n[None, :]))) @ x
    assert float(np.max(np.abs(czt_fast - czt_direct))) < 1e-10


def test_padding_bounds_anti_aliasing() -> None:
    """Minimal power-of-2 padding M satisfies 2*N - 1 <= M < 4*N for all N >= 1."""
    for N in (1, 2, 3, 7, 13, 64, 127, 257, 1009, 2003, 4099):
        M = next_pow2_bluestein(N)
        assert (M & (M - 1)) == 0
        assert 2 * N - 1 <= M < 4 * N


def test_prime_speedup_over_naive_dft() -> None:
    """Bluestein achieves >20x FLOP speedup and >10x wall-clock speedup on N=1009, 2003."""
    rows = run_benchmark_suite((1009, 2003))
    by_n = {r.N: r for r in rows}
    assert by_n[1009].flop_speedup > 20.0
    assert by_n[2003].flop_speedup > 40.0
    assert by_n[1009].wall_speedup > 10.0
    assert by_n[2003].wall_speedup > 10.0


def test_lean_proofs_pure_init_compile() -> None:
    """proofs.lean compiles cleanly in pure Lean 4 Init (>= 12 theorems, no Mathlib/sorry/axiom)."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text
    assert not re.search(r"\bsorry\b", text)
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE)
    assert len(re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", text, re.MULTILINE)) >= 12

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
