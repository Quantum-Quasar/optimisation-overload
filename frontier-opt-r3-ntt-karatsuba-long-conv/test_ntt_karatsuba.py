"""Pytest suite for Exact NTT, Karatsuba, and Overlap-Save Long-Convolution (Phase 2 Round 3)."""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

from sim import (
    NTT_MOD,
    NTT_PRIMITIVE_ROOT,
    full_fft_causal_conv,
    karatsuba_causal_conv,
    measure_large_dynamic_range_fft_drift,
    naive_causal_conv_mod,
    ntt_causal_conv,
    ntt_transform,
    overlap_save_fft_causal_conv,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


@pytest.mark.parametrize("n", [64, 128, 256, 512, 1024, 2048])
def test_ntt_and_karatsuba_bit_exact_against_naive(n: int) -> None:
    rng = np.random.default_rng(100 + n)
    x = rng.integers(0, NTT_MOD, size=n, dtype=np.int64)
    h = rng.integers(0, NTT_MOD, size=n, dtype=np.int64)
    y_ref = naive_causal_conv_mod(x, h)
    y_ntt = ntt_causal_conv(x, h)
    y_kara = karatsuba_causal_conv(x, h)
    assert np.array_equal(y_ntt, y_ref)
    assert np.array_equal(y_kara, y_ref)


def test_ntt_non_power_of_two_lengths_and_rectangular_kernels() -> None:
    rng = np.random.default_rng(55)
    for n, m in ((100, 37), (333, 129), (1000, 64)):
        x = rng.integers(0, NTT_MOD, size=n, dtype=np.int64)
        h = rng.integers(0, NTT_MOD, size=m, dtype=np.int64)
        y_ref = naive_causal_conv_mod(x, h)
        assert np.array_equal(ntt_causal_conv(x, h), y_ref)
        assert np.array_equal(karatsuba_causal_conv(x, h), y_ref)


def test_ntt_transform_roundtrip_and_invalid_length() -> None:
    rng = np.random.default_rng(7)
    a = rng.integers(0, NTT_MOD, size=512, dtype=np.int64)
    assert np.array_equal(ntt_transform(ntt_transform(a, invert=False), invert=True), a)
    with pytest.raises(ValueError):
        ntt_transform(np.zeros(100, dtype=np.int64))


def test_overlap_save_matches_full_fft_and_naive() -> None:
    rng = np.random.default_rng(88)
    for n, L in ((1024, 64), (4096, 128), (8192, 256)):
        x = rng.standard_normal(n)
        h = rng.standard_normal(L)
        y_ref = np.convolve(x, h)[:n]
        y_full = full_fft_causal_conv(x, h)
        y_os = overlap_save_fft_causal_conv(x, h)
        assert np.allclose(y_os, y_ref, rtol=1e-11, atol=1e-11)
        assert np.allclose(y_os, y_full, rtol=1e-11, atol=1e-11)


def test_ntt_zero_drift_while_float64_fft_corrupts_large_integers() -> None:
    ntt_err, fft_err = measure_large_dynamic_range_fft_drift(n=4096, seed=7)
    assert ntt_err == 0
    assert fft_err > 100.0


def test_ntt_prime_and_primitive_root_validity() -> None:
    assert NTT_MOD == 119 * (2**23) + 1
    assert pow(NTT_PRIMITIVE_ROOT, NTT_MOD - 1, NTT_MOD) == 1
    assert pow(NTT_PRIMITIVE_ROOT, (NTT_MOD - 1) // 2, NTT_MOD) == NTT_MOD - 1
    w4 = pow(NTT_PRIMITIVE_ROOT, (NTT_MOD - 1) // 4, NTT_MOD)
    assert w4 == 911660635
    assert (w4 * w4) % NTT_MOD == NTT_MOD - 1


def test_lean_proofs_pure_core_and_compile() -> None:
    src = PROOFS_PATH.read_text(encoding="utf-8")
    code = re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", src, flags=re.DOTALL))
    assert not re.search(r"\bimport\s+Mathlib\b", code)
    assert not re.search(r"\bsorry\b", code)
    assert not re.search(r"\baxiom\b", code)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) == 11

    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    proc = subprocess.run([lean_exe, str(PROOFS_PATH)], cwd=str(LAB_DIR), capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean compile failed:\n{proc.stdout}\n{proc.stderr}"
