"""Pytest suite for CORDIC Shift-and-Add Multiplier-Free Rotation Engine for RoPE & FFT."""

from __future__ import annotations

import math
import pathlib
import re
import subprocess

import numpy as np

from sim import (
    apply_rope_cordic,
    apply_rope_exact,
    cordic_fixed_point_sincos,
    cordic_gain,
    cordic_rotate_vec,
    cordic_sincos,
    cordic_vectoring,
    run_cordic_rope_benchmark,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_quadrant_reduction_arbitrary_angles() -> None:
    """Quadrant-reduced CORDIC accurately computes cos/sin across arbitrary angles in [-100, 100]."""
    angles = np.linspace(-100.0, 100.0, 500)
    c, s, mults = cordic_sincos(angles, n_iters=40)
    assert mults == 0
    assert float(np.max(np.abs(c - np.cos(angles)))) < 1e-12
    assert float(np.max(np.abs(s - np.sin(angles)))) < 1e-12
    assert float(np.max(np.abs(c * c + s * s - 1.0))) < 1e-14


def test_one_bit_per_iteration_error_decay() -> None:
    """CORDIC error decays exponentially (~1 bit / 0.5x per iteration) from 8 to 40 iterations."""
    angles = np.linspace(-1.5, 1.5, 256)
    c_ref = np.cos(angles)
    errs = []
    for n in (8, 16, 24, 32, 40):
        c, _, _ = cordic_sincos(angles, n_iters=n)
        errs.append(float(np.sqrt(np.mean((c - c_ref) ** 2))))
    for e_prev, e_curr in zip(errs, errs[1:]):
        assert e_prev / e_curr > 200.0
    assert errs[2] < 1e-7   # 24 iters
    assert errs[4] < 1e-12  # 40 iters


def test_direct_rope_vector_rotation_and_zero_multipliers() -> None:
    """Direct CORDIC RoPE rotation matches exact RoPE to <1e-7 (24 iters) & <1e-12 (40 iters) with 0 loop mults."""
    rng = np.random.default_rng(7)
    Q = rng.standard_normal((256, 128))
    Q_ex = apply_rope_exact(Q)
    Q_24, m24 = apply_rope_cordic(Q, n_iters=24)
    Q_40, m40 = apply_rope_cordic(Q, n_iters=40)
    assert m24 == 0 and m40 == 0
    assert float(np.sqrt(np.mean((Q_ex - Q_24) ** 2))) < 1e-7
    assert float(np.sqrt(np.mean((Q_ex - Q_40) ** 2))) < 1e-12


def test_rope_relative_position_invariance() -> None:
    """<R(m) q, R(n) k> == <R(0) q, R(n - m) k> to <2e-11 under 40-iteration CORDIC RoPE."""
    s = run_cordic_rope_benchmark(seq_len=512, head_dim=128, seed=11)
    assert s.rel_pos_invariance_err < 2e-11
    assert s.norm_preservation_err < 1e-13


def test_fixed_point_int64_shift_add_bit_exactness() -> None:
    """Integer fixed-point shift-and-add (`>> i`, 0 mults) matches float64 sin/cos across [-100, 100]."""
    angles = np.linspace(-100.0, 100.0, 400)
    c24, s24, m24 = cordic_fixed_point_sincos(angles, n_iters=24, frac_bits=48)
    c40, s40, m40 = cordic_fixed_point_sincos(angles, n_iters=40, frac_bits=50)
    assert m24 == 0 and m40 == 0
    assert float(np.max(np.abs(c24 - np.cos(angles)))) < 1e-7
    assert float(np.max(np.abs(s24 - np.sin(angles)))) < 1e-7
    assert float(np.max(np.abs(c40 - np.cos(angles)))) < 1e-12
    assert float(np.max(np.abs(s40 - np.sin(angles)))) < 1e-12


def test_uncompensated_gain_equals_inverse_K_n() -> None:
    """Uncompensated CORDIC inflates vector norm by 1/K_n, while gain compensation restores exact norm."""
    x = np.array([1.0, 0.3, -0.7])
    y = np.array([0.0, -0.8, 0.5])
    th = np.array([0.5, -1.1, 2.3])
    xu, yu, _ = cordic_rotate_vec(x, y, th, n_iters=40, compensate_gain=False)
    xc, yc, _ = cordic_rotate_vec(x, y, th, n_iters=40, compensate_gain=True)
    orig_norm = np.hypot(x, y)
    uncomp_ratio = np.hypot(xu, yu) / orig_norm
    expected_gain = 1.0 / cordic_gain(40, start_i=1)
    assert np.allclose(uncomp_ratio, expected_gain, rtol=1e-12)
    # Also verify classic start_i=0 gain ~ 1.646760258121
    assert abs((1.0 / cordic_gain(40, start_i=0)) - 1.6467602581210656) < 1e-12
    assert float(np.max(np.abs(np.hypot(xc, yc) - orig_norm))) < 1e-14


def test_cordic_vectoring_mode_hypot_and_atan2() -> None:
    """CORDIC vectoring mode recovers hypot(x, y) and atan2(y, x) across all four quadrants."""
    rng = np.random.default_rng(19)
    x = rng.standard_normal(200)
    y = rng.standard_normal(200)
    mag, ang = cordic_vectoring(x, y, n_iters=40)
    assert float(np.max(np.abs(mag - np.hypot(x, y)))) < 1e-13
    assert float(np.max(np.abs(ang - np.arctan2(y, x)))) < 1e-11


def test_fft_twiddle_factors_accuracy() -> None:
    """CORDIC generates all 1024-point FFT twiddle factors e^{-j 2 pi k / N} to <1e-12 max error."""
    angles = -2.0 * math.pi * np.arange(1024, dtype=np.float64) / 1024.0
    c, s, mults = cordic_sincos(angles, n_iters=40)
    assert mults == 0
    assert float(np.max(np.abs(c - np.cos(angles)))) < 1e-12
    assert float(np.max(np.abs(s - np.sin(angles)))) < 1e-12


def test_lean4_proofs_compile_clean_pure_init() -> None:
    """proofs.lean compiles with pure Lean 4 Init only (>=12 theorems, 0 sorry, 0 axioms, 0 Mathlib)."""
    lean_file = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code
    assert re.search(r"\bsorry\b", code) is None
    assert re.search(r"\baxiom\b", code) is None
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >=12 theorems, found {len(theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
