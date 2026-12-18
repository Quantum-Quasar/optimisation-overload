"""
Unit and numerical-parity tests for `fp4-nvlink5-moe-alltoall/`.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB_DIR)

from fabric_sim import (
    DEFAULT_FABRIC,
    generate_zipf_routing,
    rack_layout,
    simulate_method,
    theoretical_crossover_bytes,
)
from moe_numerical import (
    run_moe_numerical_suite,
    verify_rail_aligned_precombine_associativity,
)
from quantizers import (
    BYTES_BF16,
    BYTES_FP8_BLK32,
    BYTES_NVFP4_BLK16,
    block_fwht,
    block_ifwht,
    get_hadamard_matrix,
    hybrid_outlier_bytes_per_elem,
    quantize_hybrid_outlier_combine,
    quantize_nvfp4,
    quantize_nvfp4_hadamard,
    snr_db,
)


def test_block_fwht_orthonormality_and_invertibility():
    h32 = get_hadamard_matrix(32)
    assert np.max(np.abs(h32 @ h32.T - np.eye(32))) < 1e-13
    rng = np.random.default_rng(42)
    x = rng.standard_normal((16, 128))
    x_rt = block_ifwht(block_fwht(x, 32), 32)
    assert np.max(np.abs(x_rt - x)) < 1e-13


def test_hadamard_reduces_crest_factor_and_eliminates_nvfp4_deadzone():
    rng = np.random.default_rng(123)
    x = rng.standard_normal((32, 256))
    outlier_mask = np.zeros(256, dtype=bool)
    outlier_mask[3::32] = True
    x[:, outlier_mask] = 12.0
    bulk_mask = ~outlier_mask

    # Crest factor reduction: block-32 FWHT spreads 12-sigma spikes across 32 coords
    x_rot = block_fwht(x, block_size=32)
    assert np.max(np.abs(x_rot)) < np.max(np.abs(x)) / 2.0

    # Dead-zone elimination: unrotated NVFP4 truncates bulk values to exact 0.0
    q_raw = quantize_nvfp4(x, block_size=16)
    q_had = quantize_nvfp4_hadamard(x, had_block=32, fp4_block=16)
    zero_frac_raw = float(np.mean(np.abs(q_raw[:, bulk_mask]) < 1e-9))
    zero_frac_had = float(np.mean(np.abs(q_had[:, bulk_mask]) < 1e-9))
    assert zero_frac_had < zero_frac_raw * 0.25


def test_hybrid_outlier_combine_preserves_bulk_and_outlier_snr():
    rng = np.random.default_rng(99)
    y = rng.standard_normal((32, 256))
    outlier_idx = np.array([3, 67, 131, 195])
    y[:, outlier_idx] *= 12.0
    y_hyb, mask = quantize_hybrid_outlier_combine(y, outlier_frac=4 / 256)
    assert np.all(mask[outlier_idx])
    y_fp4 = quantize_nvfp4(y, block_size=64)
    assert snr_db(y, y_hyb) > snr_db(y, y_fp4) + 15.0


def test_wire_footprint_exact_values():
    assert BYTES_BF16 == 2.0
    assert BYTES_NVFP4_BLK16 == 0.5625
    assert BYTES_FP8_BLK32 == 1.03125
    hyb = hybrid_outlier_bytes_per_elem(0.015)
    total = BYTES_NVFP4_BLK16 + hyb
    assert abs((4.0 / total) - 2.487127) < 1e-4


def test_rail_aligned_precombine_exact_associativity():
    err = verify_rail_aligned_precombine_associativity(num_tokens=64, hidden_dim=128, top_k=8, num_racks=4)
    assert err < 1e-13


@pytest.mark.parametrize(
    "ep,expected_racks,expected_gpr",
    [(8, 1, 8), (32, 1, 32), (72, 1, 72), (144, 2, 72), (256, 4, 64)],
)
def test_rack_layout_partitions(ep, expected_racks, expected_gpr):
    racks, gpr = rack_layout(ep)
    assert racks == expected_racks
    assert gpr == expected_gpr
    assert racks * gpr == ep


def test_crossover_threshold_and_dead_end_d2():
    spec = DEFAULT_FABRIC
    m_sw = theoretical_crossover_bytes(spec.delta_codec_sw_us, BYTES_BF16, BYTES_NVFP4_BLK16, spec.eff_nvl5_gbps)
    m_fused = theoretical_crossover_bytes(spec.delta_codec_fused_us, BYTES_BF16, BYTES_NVFP4_BLK16, spec.eff_nvl5_gbps)
    assert m_fused < 1.0e6 < 12.0e6 < m_sw

    for b in (1, 2, 4):
        wl = generate_zipf_routing(ep=72, batch_tokens_per_gpu=b, top_k=8, zipf_s=1.2)
        r_bf16 = simulate_method("Flat-BF16-A2A", wl, spec)
        r_sw = simulate_method("SW-Had-NVFP4-A2A", wl, spec)
        r_fused = simulate_method("NVL72-FusedHad-A2A", wl, spec)
        assert r_sw.total_us > r_bf16.total_us
        assert not r_fused.codec_active
        assert r_fused.total_us <= r_bf16.total_us


def test_dead_end_d1_naive_fp4_combine_collapse():
    res = run_moe_numerical_suite()
    d1 = res["Naive-FP4-Sym-Combine (Dead End D1, blk64)"]
    fused = res["NVL72-FusedHad-A2A (Had-NVFP4 + FP8/BF16-Out)"]
    assert d1["combine_only_bulk_snr_db"] < 11.5
    assert fused["combine_only_bulk_snr_db"] > 30.0
    assert fused["bulk_snr_db"] > d1["bulk_snr_db"] + 7.0


@pytest.mark.parametrize("ep", [144, 256])
def test_dead_end_d3_flat_cross_rack_vs_rail_aligned(ep):
    spec = DEFAULT_FABRIC
    wl = generate_zipf_routing(ep=ep, batch_tokens_per_gpu=256, top_k=8, zipf_s=1.2)
    r_bf16 = simulate_method("Flat-BF16-A2A", wl, spec)
    r_flat = simulate_method("Flat-NVFP4-CrossRack", wl, spec)
    r_rail = simulate_method("RailAlign-NVL72-HierA2A", wl, spec)
    assert r_flat.ib_bytes_per_gpu / r_rail.ib_bytes_per_gpu > 2.0
    assert r_flat.total_us / r_rail.total_us > 5.0
    assert r_bf16.total_us / r_rail.total_us > 10.0


@pytest.mark.parametrize("ep", [8, 32, 72])
def test_dead_end_d4_ungated_nvls_top2_waste(ep):
    spec = DEFAULT_FABRIC
    wl = generate_zipf_routing(ep=ep, batch_tokens_per_gpu=256, top_k=2, zipf_s=1.2)
    r_ung = simulate_method("Ungated-NVLS-Top2", wl, spec)
    r_gat = simulate_method("NVL72-FusedHad-A2A", wl, spec)
    assert r_ung.multicast_waste_frac >= 0.75
    assert not r_gat.multicast_active
    assert r_ung.total_us > 2.0 * r_gat.total_us
