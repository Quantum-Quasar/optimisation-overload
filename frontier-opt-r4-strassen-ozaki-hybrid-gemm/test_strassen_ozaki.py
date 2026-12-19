"""Pytest suite for Compound Strassen-Winograd-CSE / AlphaEvolve-48 + Ozaki-I Hybrid GEMM."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
import numpy as np

from sim import (
    GPU_PROFILES,
    estimate_gpu_effective_fp64,
    find_size_crossover_n,
    ozaki_split_int8,
    run_parity_verification,
    strassen_winograd_ozaki_gemm,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def test_exact_fp64_parity_under_1e13() -> None:
    """Strassen-Winograd (k=2) + Ozaki-I Triangular (S=10) matches FP64 A@B to <1e-13."""
    for seed in (42, 7, 101):
        rep = run_parity_verification(matrix_n=64, depth=2, num_slices=10, seed=seed)
        assert rep.hybrid_max_abs_err < 1e-13
        assert rep.hybrid_rel_fro_err < 1e-14
        assert rep.standalone_ozaki_err < 1e-13


def test_ozaki_int8_slice_range_and_bit_exact_reconstruction() -> None:
    """Ozaki-I splits FP64 matrices into safe int8 [-64, 64] slices reconstructing to <1e-15."""
    rng = np.random.default_rng(42)
    M = rng.standard_normal((32, 32)).astype(np.float64)
    slices, scales = ozaki_split_int8(M, num_slices=10, slice_bits=6)
    recon = np.zeros_like(M)
    for sl, sc in zip(slices, scales):
        assert sl.dtype == np.int8
        assert int(np.max(np.abs(sl))) <= 64
        recon += sl.astype(np.float64) * sc
    assert float(np.max(np.abs(recon - M))) < 1e-15


def test_exact_slice_gemm_counts_and_compound_reduction() -> None:
    """Verify exact 7^k * S(S+1)/2 slice-GEMM counts and >57% elimination vs 8^k * S^2."""
    rng = np.random.default_rng(13)
    A = rng.standard_normal((32, 32)).astype(np.float64)
    B = rng.standard_normal((32, 32)).astype(np.float64)
    for k in (1, 2):
        for S in (8, 10):
            _, count_tri = strassen_winograd_ozaki_gemm(A, B, depth=k, num_slices=S, triangular_prune=True)
            _, count_sq = strassen_winograd_ozaki_gemm(A, B, depth=k, num_slices=S, triangular_prune=False)
            assert count_tri == (7 ** k) * (S * (S + 1) // 2)
            assert count_sq == (7 ** k) * (S * S)
    rep = run_parity_verification(matrix_n=64, depth=2, num_slices=10, seed=42)
    assert rep.eliminated_gemms_vs_sq_pct > 57.0
    assert rep.eliminated_gemms_vs_tri_pct > 23.0


def test_gpu_crossover_and_hybrid_dominance_at_large_n() -> None:
    """Above crossover N*, Strassen-Ozaki Hybrid strictly beats Native FP64, Strassen-FP64, and Ozaki-Tri."""
    for gname, gpu in GPU_PROFILES.items():
        n_star = find_size_crossover_n(gpu, num_slices=10)
        assert n_star > 0
        rows = {r.method: r for r in estimate_gpu_effective_fp64(gpu, 16384, num_slices=10)}
        hyb = rows["Strassen-k2 + Ozaki-Tri [Ours]"]
        assert hyb.effective_fp64_tflops > rows["Ozaki-I Triangular (S=10)"].effective_fp64_tflops, gname
        assert hyb.effective_fp64_tflops > rows["Strassen-k2 (Native FP64)"].effective_fp64_tflops, gname
        assert hyb.effective_fp64_tflops > rows["Native FP64 Classical"].effective_fp64_tflops, gname


def test_graveyard_failure_modes() -> None:
    """Verify under-sliced S=5 FP64 collapse, full-square Blackwell regression, and small-N inversion."""
    rep = run_parity_verification(matrix_n=64, depth=2, num_slices=10, seed=42)
    assert rep.undersliced_s5_err > 1e-8  # Loses >6 digits of FP64 precision

    bw_16k = {r.method: r for r in estimate_gpu_effective_fp64(GPU_PROFILES["Blackwell-Infer-INT8"], 16384, num_slices=10)}
    assert bw_16k["Ozaki-I Full-Square (S=10)"].speedup_vs_native_fp64 < 0.70

    l40s_1k = {r.method: r for r in estimate_gpu_effective_fp64(GPU_PROFILES["L40S-INT8-Heavy"], 1024, num_slices=10)}
    assert l40s_1k["Strassen-k2 + Ozaki-Tri [Ours]"].effective_fp64_tflops < l40s_1k["Ozaki-I Triangular (S=10)"].effective_fp64_tflops


def test_determinism_across_repeated_runs() -> None:
    """Parity verification is bit-exact deterministic."""
    r1 = run_parity_verification(matrix_n=64, depth=2, num_slices=10, seed=42)
    r2 = run_parity_verification(matrix_n=64, depth=2, num_slices=10, seed=42)
    assert r1 == r2


def test_lean4_proofs_pure_and_passing() -> None:
    """Lean 4 proofs compile cleanly with pure Init, >=10 theorems, 0 sorry, 0 custom axioms."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())
    assert not re.search(r"\bimport\s+Mathlib\b", code_only)
    assert not re.search(r"\bsorry\b", code_only)
    assert not re.search(r"\baxiom\b", code_only)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 10

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
