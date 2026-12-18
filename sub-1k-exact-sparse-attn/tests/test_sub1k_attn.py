"""Unit, numerical-parity, RoPE-adversarial, and roofline tests for sub-1k-exact-sparse-attn."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from src.benchmarks import (
    run_multi_needle_benchmark,
    run_padding_waste_audit,
    run_rope_phase_cancellation_benchmark,
)
from src.roofline_model import B200_SXM, H100_SXM5, find_wallclock_crossover, run_roofline_sweep
from src.rope_utils import apply_rope, build_rope_cos_sin, dirichlet_attenuation, generate_multi_needle_rope_instance
from src.tc_sparse_attn import (
    build_tc_block_summaries,
    exact_fp64_softmax_attention,
    tc_rope_multipole_attention,
    verify_certificate_soundness,
    wb_tc_lowrank_attention,
)


def test_rope_norm_invariance():
    L, d = 128, 64
    rng = np.random.default_rng(7)
    x = rng.normal(size=(L, d))
    cos, sin = build_rope_cos_sin(L, d)
    xr = apply_rope(x, cos, sin)
    # 2D RoPE is an exact SO(2) isometry on every pair
    assert np.allclose(np.linalg.norm(x, axis=-1), np.linalg.norm(xr, axis=-1), atol=1e-12)


def test_dirichlet_phase_cancellation_at_b64():
    # High-freq theta=1.0 rad/tok cancels >98% of norm at B=64
    att = dirichlet_attenuation(64, 1.0)
    assert att < 0.02


@pytest.mark.parametrize("beta", [1.0, 4.0, 8.0, 12.0])
def test_certificate_zero_violations_and_exact_recall(beta: float):
    inst = generate_multi_needle_rope_instance(L=512, d=64, beta=beta, num_needles=4, seed=42)
    Q, K, V = inst["Q"], inst["K"], inst["V"]
    ref_out, _ = exact_fp64_softmax_attention(Q, K, V, causal=True)

    summaries = build_tc_block_summaries(K, V, block_size=64, n_bands=8)
    cert = verify_certificate_soundness(Q, K, summaries)
    assert cert["violations"] == 0

    tc_res = tc_rope_multipole_attention(Q, K, V, block_size=64, causal=True)
    wb_res = wb_tc_lowrank_attention(Q, K, V, block_size=64, rank=32, causal=True)

    tc_l2 = np.linalg.norm(tc_res["output"] - ref_out) / np.linalg.norm(ref_out)
    wb_l2 = np.linalg.norm(wb_res["output"] - ref_out) / np.linalg.norm(ref_out)
    assert tc_l2 < 0.01
    assert wb_l2 < 0.01

    q_blk = (512 // 64) - 1
    for nb in inst["needle_blocks"]:
        assert bool(tc_res["bitmask"][q_blk, nb])
        assert bool(wb_res["bitmask"][q_blk, nb])


def test_multi_needle_and_rope_adversarial_benchmarks():
    rows_1 = run_multi_needle_benchmark(betas=(1.0, 4.0, 8.0, 12.0), num_needles=1, L=512)
    rows_4 = run_multi_needle_benchmark(betas=(1.0, 4.0, 8.0, 12.0), num_needles=4, L=1024)
    for r in rows_1 + rows_4:
        assert r["cert_violations"] == 0
        assert r["tc_rope_recall"] == 1.0
        assert r["wb_tc_recall"] == 1.0
        assert r["tc_rope_rel_l2"] < 0.01
        assert r["wb_tc_rel_l2"] < 0.01
        assert r["static_recall"] <= 0.25

    rope_rows = run_rope_phase_cancellation_benchmark(betas=(4.0, 8.0, 12.0), L=512)
    for r in rope_rows:
        assert r["cert_violations"] == 0
        assert r["tc_rope_recall"] == 1.0
        assert r["wb_tc_recall"] == 1.0
        assert r["tc_rope_rel_l2"] < 0.01
        assert r["wb_tc_rel_l2"] < 0.01
        assert r["meanpool_recall"] <= 0.25


def test_padding_waste_dead_end():
    rows = run_padding_waste_audit(seq_lengths=(512, 1024, 2048))
    for r in rows:
        assert r["padding_waste_frac"] > 0.85
        assert r["aligned_64x64_padding_waste_frac"] == 0.0


def test_sub1k_roofline_crossovers_h100_and_b200():
    roof = run_roofline_sweep()
    for hw_name in ("H100-SXM5", "B200-SXM"):
        x = roof[hw_name]["crossovers"]
        assert x["tc_rope_multipole"] <= 1024
        assert x["wb_tc_attn"] <= 1024
        assert x["twopass_topk"] > 2048
        assert x["sa_fmm"] > 3500
        assert x["token_gather_tc"] > 7000

    # Prior wave SA-FMM baseline parity
    assert roof["H100-SXM5"]["sa_fmm_prior_wave_L_star"] == 3859
    assert roof["B200-SXM"]["sa_fmm_prior_wave_L_star"] == 3747


def test_lean4_proofs_compile_cleanly():
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if not lean_bin:
        pytest.skip("lean binary not installed")
    proofs = LAB_DIR / "proofs.lean"
    proc = subprocess.run([lean_bin, str(proofs)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
