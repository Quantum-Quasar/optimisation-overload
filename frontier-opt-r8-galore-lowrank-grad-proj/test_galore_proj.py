"""Pytest suite for `frontier-opt-r8-galore-lowrank-grad-proj/` (GaLore)."""

from __future__ import annotations

import pathlib
import subprocess

import pytest

from sim import (
    _build_full_rank_target,
    compute_optimizer_memory,
    run_fixed_lora,
    run_full_adam,
    run_galore,
    select_projection_side,
    verify_projector_algebra,
)

ROOT = pathlib.Path(__file__).resolve().parent


def test_orthogonal_projector_idempotence_and_norm_preservation() -> None:
    alg = verify_projector_algebra(m=128, n=128, r=16, seed=2026)
    assert alg.idempotence_err < 1e-12
    assert alg.norm_preservation_err < 1e-12
    assert alg.pythagorean_energy_err < 1e-12


def test_exact_zero_error_reconstruction_on_rank_r_gradients() -> None:
    for r in (4, 16, 32):
        alg = verify_projector_algebra(m=96, n=128, r=r, seed=100 + r)
        assert alg.low_rank_recon_err < 1e-12


def test_optimizer_state_byte_accounting_square() -> None:
    mem16 = compute_optimizer_memory(256, 256, 16, dtype_bytes=4)
    assert mem16.full_adam_state_bytes == 524288  # 512 KB
    assert mem16.galore_state_bytes == 49152  # 48 KB
    assert mem16.compression_ratio == pytest.approx(512.0 / 48.0)

    mem32 = compute_optimizer_memory(256, 256, 32, dtype_bytes=4)
    assert mem32.galore_state_bytes == 98304  # 96 KB
    assert mem32.compression_ratio == pytest.approx(512.0 / 96.0)


def test_left_vs_right_projection_selection_rectangular() -> None:
    # m <= n -> right projection Q in R^{n x r} minimizes 2*m*r + n*r
    assert select_projection_side(128, 512) == "right"
    mem_wide = compute_optimizer_memory(128, 512, 16, dtype_bytes=4)
    left_wide_bytes = (2 * 16 * 512 + 128 * 16) * 4
    assert mem_wide.galore_state_bytes < left_wide_bytes

    # m > n -> left projection P in R^{m x r} minimizes 2*r*n + m*r
    assert select_projection_side(512, 128) == "left"
    mem_tall = compute_optimizer_memory(512, 128, 16, dtype_bytes=4)
    right_tall_bytes = (2 * 512 * 16 + 128 * 16) * 4
    assert mem_tall.galore_state_bytes < right_tall_bytes


def test_periodic_subspace_switching_beats_fixed_lora() -> None:
    w_star, h_mat = _build_full_rank_target(128, 128, seed=7)
    lora = run_fixed_lora(w_star, h_mat, rank=8, steps=240, seed=7)
    galore = run_galore(w_star, h_mat, rank=8, refresh_period=15, steps=240)

    assert lora.effective_update_rank <= 8
    assert galore.effective_update_rank > 64
    assert galore.final_loss < lora.final_loss * 0.25


def test_galore_achieves_full_rank_at_256x256_r32() -> None:
    w_star, h_mat = _build_full_rank_target(256, 256, seed=2026)
    galore = run_galore(w_star, h_mat, rank=32, refresh_period=20, steps=400)
    assert galore.effective_update_rank == 256
    assert galore.final_loss < 0.30
    assert galore.memory_compression_vs_adam > 5.0


def test_full_adam_converges_as_upper_bound_reference() -> None:
    w_star, h_mat = _build_full_rank_target(64, 64, seed=11)
    adam = run_full_adam(w_star, h_mat, steps=250)
    assert adam.final_loss < 1e-2
    assert adam.effective_update_rank == 64


def test_svd_amortization_scales_linearly_with_period() -> None:
    w_star, h_mat = _build_full_rank_target(64, 64, seed=11)
    g1 = run_galore(w_star, h_mat, rank=8, refresh_period=1, steps=60)
    g20 = run_galore(w_star, h_mat, rank=8, refresh_period=20, steps=60)
    assert g1.svd_calls == 60
    assert g20.svd_calls == 3
    assert g20.svd_amortization_factor == pytest.approx(20.0)


def test_lean4_proofs_compile_zero_warnings() -> None:
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(ROOT / "proofs.lean")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""
    assert proc.stderr.strip() == ""
