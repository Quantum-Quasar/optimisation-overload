"""Unit & numerical-parity tests for `protein-diffusion-se3-frame-opt/`."""

import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    benchmark_so3_retraction_drift,
    cayley_so3,
    falsify_fp16_unscaled_coord_ipa,
    ipa_dense_reference,
    ipa_fused_flash_sram,
    ipa_local_frame_block_sparse,
    make_protein_backbone_instance,
    roofline_ipa_analysis,
    verify_se3_equivariance,
)


def test_fused_flash_ipa_exact_parity():
    inst = make_protein_backbone_instance(n_res=24, n_heads=4, d_scalar=16, n_pts=4, seed=7)
    ref_l, ref_s, ref_p = ipa_dense_reference(inst)
    fus_l, fus_s, fus_p = ipa_fused_flash_sram(inst, block_q=6, block_kv=6)
    assert np.max(np.abs(ref_l - fus_l)) < 1e-12
    assert np.max(np.abs(ref_s - fus_s)) < 1e-12
    assert np.max(np.abs(ref_p - fus_p)) < 1e-12


def test_local_frame_block_sparse_exact_parity():
    inst = make_protein_backbone_instance(n_res=28, n_heads=3, d_scalar=12, n_pts=4, seed=11)
    mask, sp_s, sp_p = ipa_local_frame_block_sparse(inst, k_neighbors=10)
    _, mref_s, mref_p = ipa_dense_reference(inst, mask=mask)
    assert np.max(np.abs(mref_s - sp_s)) < 1e-12
    assert np.max(np.abs(mref_p - sp_p)) < 1e-12


def test_se3_equivariance_under_large_rigid_motion():
    inst = make_protein_backbone_instance(n_res=20, n_heads=4, d_scalar=16, n_pts=4, seed=19)
    eq = verify_se3_equivariance(inst, seed=99)
    assert eq["scalar_invariance_err"] < 1e-12
    assert eq["point_local_invariance_err"] < 1e-12


def test_cayley_retraction_exact_and_euler_falsified():
    rng = np.random.default_rng(5)
    R = cayley_so3(rng.standard_normal((16, 3)))
    orth = np.max(np.linalg.norm(np.einsum("nba,nbc->nac", R, R) - np.eye(3), axis=(-2, -1)))
    assert orth < 1e-14
    assert np.max(np.abs(np.linalg.det(R) - 1.0)) < 1e-14

    drift = benchmark_so3_retraction_drift(n_steps=100, step_size=0.08, n_frames=16, seed=42)
    assert drift["cayley_orth_err"] < 1e-12
    assert drift["euler_orth_err"] > 1.0


def test_fp16_unscaled_coord_overflow_falsified():
    inst = make_protein_backbone_instance(n_res=16, n_heads=2, d_scalar=8, n_pts=4, seed=3)
    res = falsify_fp16_unscaled_coord_ipa(inst, translation_offset=500.0)
    assert res["fp16_nonfinite_fraction"] == 1.0


def test_roofline_scaling_monotone():
    rf1 = roofline_ipa_analysis(n_res=1024)
    rf2 = roofline_ipa_analysis(n_res=2048)
    assert rf1["fused_flash_ipa"].hbm_bytes * 20 < rf1["unfused_dense"].hbm_bytes
    assert rf2["fused_flash_ipa"].hbm_bytes * 20 < rf2["unfused_dense"].hbm_bytes
    assert rf2["block_sparse_ipa"].b200_ms < rf2["fused_flash_ipa"].b200_ms
