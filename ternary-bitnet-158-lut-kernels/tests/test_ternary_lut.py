"""Unit and numerical-parity tests for ternary-bitnet-158-lut-kernels/."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

import ternary_lut_sim as tl


def test_pack_unpack_exact_bijection_all_243_states():
    b = np.arange(243, dtype=np.uint8).reshape(243, 1)
    trits = tl.unpack_5trits_lut(b, 5)
    repacked, k = tl.pack_5trits_per_byte(trits)
    assert k == 5
    assert np.array_equal(repacked, b)


def test_pack_rejects_non_ternary_weights():
    with pytest.raises(ValueError):
        tl.pack_5trits_per_byte(np.array([[2, 0, -1, 1, 0]]))


def test_sign_symmetry_folding_identity():
    for b in range(243):
        assert np.array_equal(tl.DECODE_LUT_243[242 - b], -tl.DECODE_LUT_243[b])
    assert np.all(tl.DECODE_LUT_243[121] == 0)


def test_symlut_non_multiple_of_5_k_exact_parity():
    rng = np.random.default_rng(11)
    W = rng.choice([-1, 0, 1], size=(37, 53))
    X = rng.integers(-64, 64, size=(53, 5), dtype=np.int64)
    packed, orig_K = tl.pack_5trits_per_byte(W)
    Y_lut, stats = tl.symlut_5trit_gemm(packed, X)
    assert np.array_equal(Y_lut, W.astype(np.int64) @ X)
    assert stats["multiplications"] == 0
    assert stats["divmod_ops"] == 0


def test_register_lut_fp4_e2m1_exact_parity():
    rng = np.random.default_rng(19)
    W = rng.choice([-1, 0, 1], size=(64, 100))
    X = rng.standard_normal((100, 16))
    packed, orig_K = tl.pack_5trits_per_byte(W)
    Y_tc = tl.register_lut_fp4_tc_gemm(packed, X, orig_K)
    assert float(np.max(np.abs(Y_tc - W.astype(np.float64) @ X))) == 0.0


def test_roofline_crossover_and_hybrid_dominance():
    for hw_key in ("B200", "H100", "AVX512"):
        pts, b_cross = tl.analytical_roofline_sweep(tl.HARDWARE_PROFILES[hw_key])
        assert b_cross > 0
        for p in pts:
            assert p.hybrid_dispatch_tflops >= p.base3_symlut_tflops - 1e-9
            assert p.base3_symlut_tflops >= p.divmod3_dead_tflops - 1e-9
        # At B=1, 5-trit SymLUT beats INT2 and FP4-E2M1 on every profile
        assert pts[0].base3_symlut_tflops > pts[0].int2_unpack_tflops
        assert pts[0].base3_symlut_tflops > pts[0].fp4_e2m1_tc_tflops


def test_lean_proofs_compile_cleanly():
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
