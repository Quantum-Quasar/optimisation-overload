"""Pytest suite for Compounded MLA + Sage + Lazy Online-Softmax Super-Kernel."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sim import (
    compounded_mla_sage_lazy_attn,
    roofline_latency_model,
    run_compounded_benchmark,
    standard_mha_fp64,
)
from verify import verify_lean_proofs


def test_exact_fp64_three_way_composition_parity() -> None:
    """MLA absorption + Sage mean subtraction + Exact Lazy Softmax matches MHA to <1e-12."""
    res = run_compounded_benchmark(seed=42)
    assert res["fp64_parity"]["max_abs_err"] < 1e-12
    assert res["fp64_parity"]["rel_l2_err"] < 1e-12


def test_exact_fp64_parity_holds_across_multiple_tile_sizes() -> None:
    """Exact three-way composition is invariant to tile size (16, 32, 64, 128)."""
    rng = np.random.default_rng(7)
    Q = rng.standard_normal((8, 64))
    C_kv = rng.standard_normal((1, 16)) * 5.0 + rng.standard_normal((256, 16)) * 0.5
    W_uk = rng.standard_normal((64, 16)) / 8.0
    W_uv = rng.standard_normal((64, 16)) / 8.0
    W_o = rng.standard_normal((64, 64)) / 8.0

    O_ref = standard_mha_fp64(Q, C_kv, W_uk, W_uv, W_o)
    for tile in (16, 32, 64, 128):
        O_sup, _ = compounded_mla_sage_lazy_attn(
            Q, C_kv, W_uk, W_uv, W_o, tile_size=tile, use_sage_smooth=True, quantize_c_int8=False, lazy_tau=0.0
        )
        assert float(np.max(np.abs(O_sup - O_ref))) < 1e-12


def test_sage_mean_subtraction_yields_massive_int8_snr_gain() -> None:
    """Subtracting latent DC offset before INT8 quantization boosts SNR by >= 20 dB."""
    res = run_compounded_benchmark(seed=42)
    a = res["accuracy"]
    assert a["sage_snr_gain_db"] >= 20.0
    assert a["int8_super_snr"] > 95.0
    assert a["int8_super_l2"] < a["int8_unsmoothed_l2"]


def test_omitting_value_mean_reconstruction_collapses_output() -> None:
    """Forgetting `+ mu` after mean-subtracted shared-C_KV attention destroys output (SNR < 1 dB)."""
    res = run_compounded_benchmark(seed=42)
    a = res["accuracy"]
    assert a["no_mean_recon_snr"] < 1.0
    assert a["no_mean_recon_l2"] > 0.90


def test_exact_lazy_online_softmax_matches_eager_with_high_skip_rate() -> None:
    """Exact lazy rescaling skips >= 75% of rescales with <1e-12 difference vs eager rescaling."""
    res = run_compounded_benchmark(seed=42)
    a = res["accuracy"]
    assert a["lazy_skip_rate_pct"] >= 75.0
    assert a["int8_super_vs_eager_diff"] < 1e-12


def test_multiplicative_32x_kv_compression_and_compounded_speedup() -> None:
    """MLA (16x) x INT8 (2x) = 32x KV compression and >10x compounded decode speedup."""
    res = run_compounded_benchmark(seed=42)
    for row in res["latency_rows"]:
        assert math.isclose(row["kv_compression_x"], 32.0, rel_tol=1e-9)
        assert row["speedup_vs_mha"] >= 10.0
        assert row["speedup_vs_eager"] >= 5.0
    # Verify individual roofline components are strictly positive
    m = roofline_latency_model(4096, skip_rate_pct=87.5, use_mla=True, use_int8=True, use_lazy=True)
    assert m["t_hbm_us"] > 0.0 and m["t_comp_us"] > 0.0 and m["t_rescale_us"] > 0.0


def test_lean4_proofs_compile_cleanly() -> None:
    """All >= 10 pure Lean 4 Init theorems compile with 0 errors, 0 warnings, 0 sorry, 0 axioms."""
    n_theorems = verify_lean_proofs(Path(__file__).resolve().parent)
    assert n_theorems >= 10
