"""Unit and numerical-parity tests for 4d-gaussian-splat-neural-render."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from scene_rasterizer import (
    SH_BYTES_FP32_DEG3,
    compute_psnr,
    eval_sh_basis,
    generate_4dgs_scene,
    quantize_sh_adaptive,
    render_4dgs_frame,
    render_hybrid_4dgs_nrc,
)
from hw_sim import (
    H100_SXM5,
    RTX_4090,
    WORKLOADS,
    compute_hbm_and_fps,
    generate_tile_load_distribution,
    simulate_sm_makespan,
)


def test_sh_basis_shape_and_dc_constant():
    dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    b3 = eval_sh_basis(dirs, degree=3)
    assert b3.shape == (3, 16)
    np.testing.assert_allclose(b3[:, 0], 0.28209479, atol=1e-6)


def test_porter_duff_depth_chunk_associativity():
    scene = generate_4dgs_scene(n_splats=1200, width=64, height=64, tile_size=16, seed=101)
    ref = render_4dgs_frame(scene, t=0.1, chunk_size=0)
    chunked = render_4dgs_frame(scene, t=0.1, chunk_size=16)
    max_diff = float(np.max(np.abs(ref["image"] - chunked["image"])))
    assert max_diff < 1e-5
    assert compute_psnr(ref["image"], chunked["image"]) > 110.0


def test_transmittance_early_termination_error_bound():
    scene = generate_4dgs_scene(n_splats=1600, width=64, height=64, tile_size=16, seed=202)
    ref = render_4dgs_frame(scene, t=0.1, t_cutoff=0.0)
    for eps in (0.002, 0.005, 0.01):
        trunc = render_4dgs_frame(scene, t=0.1, t_cutoff=eps)
        max_err = float(np.max(np.abs(ref["image"] - trunc["image"])))
        assert max_err <= eps + 1e-6


def test_adaptive_sh_quantization_compression_and_quality():
    scene = generate_4dgs_scene(n_splats=1800, width=64, height=64, tile_size=16, seed=303)
    sh_q, degrees, sh_bytes = quantize_sh_adaptive(scene.sh_coeffs, scene.radius, scene.depth)
    fp32_bytes = len(scene.radius) * SH_BYTES_FP32_DEG3
    # Guaranteed >= 3.2x worst-case compression (Theorem 7a)
    assert fp32_bytes / float(sh_bytes) >= 3.2
    assert set(np.unique(degrees)).issubset({0, 1, 2, 3})

    ref = render_4dgs_frame(scene, t=0.1)
    q_res = render_4dgs_frame(scene, t=0.1, sh_override=sh_q, t_cutoff=0.005, chunk_size=32)
    assert compute_psnr(ref["image"], q_res["image"]) >= 34.0


def test_aggressive_opacity_pruning_falsified():
    scene = generate_4dgs_scene(n_splats=2000, width=64, height=64, tile_size=16, seed=404)
    ref = render_4dgs_frame(scene, t=0.1)
    safe = render_4dgs_frame(scene, t=0.1, alpha_prune_thresh=1.0 / 255.0)
    aggressive = render_4dgs_frame(scene, t=0.1, alpha_prune_thresh=0.08)
    assert compute_psnr(ref["image"], safe["image"]) >= 90.0
    assert compute_psnr(ref["image"], aggressive["image"]) < 30.0


def test_tile_splitting_eliminates_foreground_sm_stragglers():
    wl = WORKLOADS[1]  # 1080p_5M_fg_skew100x
    loads = generate_tile_load_distribution(wl, eval_frac=1.0, seed=42)
    unsplit = simulate_sm_makespan(loads, num_sms=RTX_4090.num_sms, chunk_cap=0)
    split = simulate_sm_makespan(loads, num_sms=RTX_4090.num_sms, chunk_cap=512)
    assert unsplit["mean_sm_util"] < 0.30
    assert split["mean_sm_util"] >= 0.98
    assert unsplit["makespan_splats"] / split["makespan_splats"] >= 4.0


def test_hbm_reduction_and_nrc_crossover():
    for gpu in (RTX_4090, H100_SXM5):
        wl = WORKLOADS[2]  # 4K_10M_outdoor_pan
        naive = compute_hbm_and_fps(wl, gpu, "naive_4dgs")
        st = compute_hbm_and_fps(wl, gpu, "spatiotemp_tile4dgs")
        hyb = compute_hbm_and_fps(wl, gpu, "hybrid_4dgs_nrc")
        nrc = compute_hbm_and_fps(wl, gpu, "pure_nrc")
        assert 3.0 <= naive["total_hbm_gb"] / st["total_hbm_gb"] <= 6.0
        assert naive["total_hbm_gb"] / hyb["total_hbm_gb"] >= 6.0
        assert st["fps"] > nrc["fps"]
        assert hyb["fps"] > st["fps"]


def test_claim_json_canonical_schema():
    claim_path = LAB_DIR / "claim.json"
    data = json.loads(claim_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["lab"] == "4d-gaussian-splat-neural-render"
    assert len(data["claims"]) >= 6
