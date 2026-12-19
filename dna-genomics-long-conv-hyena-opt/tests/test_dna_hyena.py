"""Unit and numerical-parity tests for `dna-genomics-long-conv-hyena-opt/`."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import (
    direct_causal_hyena_reference,
    evaluate_10m_bp_roofline,
    fused_monarch_hyena,
    monarch_2d_fft,
    naive_circular_fft_nopad_hyena,
    overlap_save_tiled_hyena,
    run_all_experiments,
)


def test_monarch_2d_fft_matches_numpy_fft():
    rng = np.random.default_rng(7)
    x = rng.standard_normal(256) + 1j * rng.standard_normal(256)
    ref_fwd = np.fft.fft(x)
    mon_fwd = monarch_2d_fft(x, 16, 16, inverse=False)
    assert np.max(np.abs(ref_fwd - mon_fwd)) < 1e-11
    mon_inv = monarch_2d_fft(mon_fwd, 16, 16, inverse=True)
    assert np.max(np.abs(x - mon_inv)) < 1e-12


def test_overlap_save_exact_causal_parity():
    rng = np.random.default_rng(17)
    N, K, B = 512, 48, 128
    v, x_in, x_out = rng.standard_normal(N), rng.standard_normal(N), rng.standard_normal(N)
    h = rng.standard_normal(K)
    ref = direct_causal_hyena_reference(v, x_in, x_out, h)
    out, n_tiles = overlap_save_tiled_hyena(v, x_in, x_out, h, tile_B=B)
    assert np.max(np.abs(ref - out)) < 1e-12
    assert n_tiles == 7


def test_fused_monarch_hyena_exact_parity():
    rng = np.random.default_rng(23)
    N, K = 500, 32
    v, x_in, x_out = rng.standard_normal(N), rng.standard_normal(N), rng.standard_normal(N)
    h = rng.standard_normal(K)
    ref = direct_causal_hyena_reference(v, x_in, x_out, h)
    out = fused_monarch_hyena(v, x_in, x_out, h, R=16, C=16)
    assert np.max(np.abs(ref - out)) < 1e-12


def test_strict_causality_vs_circular_nopad_leakage():
    rng = np.random.default_rng(42)
    N, K, B = 512, 64, 128
    v, x_in, x_out = rng.standard_normal(N), rng.standard_normal(N), rng.standard_normal(N)
    h = rng.standard_normal(K)
    v_pert = v.copy()
    v_pert[-32:] += 500.0
    os_base, _ = overlap_save_tiled_hyena(v, x_in, x_out, h, tile_B=B)
    os_pert, _ = overlap_save_tiled_hyena(v_pert, x_in, x_out, h, tile_B=B)
    assert np.max(np.abs(os_base[: N - 32] - os_pert[: N - 32])) < 1e-11

    c_base = naive_circular_fft_nopad_hyena(v, x_in, x_out, h)
    c_pert = naive_circular_fft_nopad_hyena(v_pert, x_in, x_out, h)
    assert np.max(np.abs(c_base[: K - 1] - c_pert[: K - 1])) > 100.0


def test_10m_bp_roofline_and_full_suite():
    rf = evaluate_10m_bp_roofline(N=10_000_000, K=32_768, B=65_536, C=256)
    assert rf["Unfused-FullSeq-2N-FFT"].workspace_mb_per_ch / rf["Exact-OverlapSave-Tiled-Hyena"].workspace_mb_per_ch > 300.0
    assert rf["Unfused-FullSeq-2N-FFT"].b200_ms / rf["Fused-FlashFFTConv-Monarch-Hyena"].b200_ms > 5.0
    assert rf["Quadratic-Attention-10M-bp"].b200_ms / rf["Fused-FlashFFTConv-Monarch-Hyena"].b200_ms > 15000.0
    res = run_all_experiments(seed=42)
    assert res["os_max_err"] < 1e-12
    assert res["mon_max_err"] < 1e-12
