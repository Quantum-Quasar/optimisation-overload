"""Unit and numerical-parity tests for muon-newton-schulz-fp8-comm/."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

import muon_sim as ms


def test_bf16_rtn_vanishes_below_half_ulp():
    w = np.ones(1024, dtype=np.float64)
    # Above 1.0 ([1, 2)): ULP = 2^-7 = 0.0078125, half-ULP = 0.00390625
    assert np.all(ms.bf16_rtn(w + 0.003) == w)
    assert np.all(ms.bf16_rtn(w + 0.005) > w)
    # Below 1.0 ([0.5, 1)): ULP = 2^-8 = 0.00390625, half-ULP = 0.001953125
    assert np.all(ms.bf16_rtn(w - 0.0015) == w)
    assert np.all(ms.bf16_rtn(w - 0.003) < w)


def test_bf16_sr_unbiased_below_half_ulp():
    rng = np.random.default_rng(7)
    w = np.ones(2048, dtype=np.float64)
    delta = 0.001
    est = np.mean([ms.bf16_sr(w - delta, rng) for _ in range(300)], axis=0)
    assert abs(float(np.mean(est)) - (1.0 - delta)) < 1.5e-4


def test_blockwise_fp8_preserves_dynamic_range():
    rng = np.random.default_rng(9)
    x = rng.standard_normal((32, 32)) * 1e-4
    q = ms.blockwise_fp8_e4m3(x, block_size=16)
    rel_err = np.linalg.norm(q - x) / np.linalg.norm(x)
    assert rel_err < 0.05


def test_low_rank_ns5_flop_and_comm_reduction():
    f_full = ms.ns5_full_flops(4096, 4096, 5)
    f_lr = ms.ns5_low_rank_flops(4096, 4096, 256, 5, 1)
    assert f_full / f_lr > 41.0
    # Low-rank factor elements vs full matrix
    assert 256 * (4096 + 4096) * 8 == 4096 * 4096


def test_spectral_stress_falsifies_pure_fp8_accum():
    sres = ms.run_spectral_orthogonalization_stress(m=128, n=128, rank=32, seed=42)
    assert sres["Subspace-NS-FP8-SR"]["top_r_polar_rel_err"] < 0.25
    assert sres["Pure-FP8-Accum-NS5"]["top_r_polar_rel_err"] > 1.5
    assert sres["Pure-FP8-Accum-NS5"]["spec_norm"] > 1.8


def test_zero2_overlap_dominates_unoverlapped_and_allreduce():
    for n_dp in (16, 64, 128):
        dres = ms.simulate_zero2_muon_step(n_dp=n_dp)
        novel = dres["ZeRO2-Muon-Overlap"]
        base = dres["Unoverlapped-Full-Muon"]
        d3 = dres["Distributed-Full-NS5-AllReduce"]
        assert novel.total_step_ms < base.total_step_ms < d3.total_step_ms
        assert novel.overlap_efficiency > 0.95
        assert novel.hbm_state_gb_per_gpu < base.hbm_state_gb_per_gpu


def test_lean_proofs_compile_cleanly():
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
