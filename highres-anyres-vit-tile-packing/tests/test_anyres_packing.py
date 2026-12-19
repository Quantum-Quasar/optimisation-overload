"""Unit and numerical-parity tests for highres-anyres-vit-tile-packing."""

import os
import sys
import pytest

LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from simulator import (
    AnyResSample,
    evaluate_all_pathways,
    generate_mixed_anyres_workload,
    pack_bfd_cuseqlens,
    pack_cost_aware_quad_balance,
    pack_token_only_lpt,
    verify_ragged_fp64_parity,
)


def test_ragged_fp64_exact_parity_and_zero_leakage():
    rel_err, leakage = verify_ragged_fp64_parity([256, 768, 512, 1024], d_model=32, seed=123)
    assert rel_err < 1e-13, f"Expected exact FP64 parity <1e-13, got {rel_err}"
    assert leakage == 0.0, f"Expected zero cross-sample attention leakage, got {leakage}"


def test_bfd_packer_zero_padding_and_capacity_invariant():
    samples = generate_mixed_anyres_workload(num_samples=128, seed=42)
    cap = 8192
    bins = pack_bfd_cuseqlens(samples, bin_capacity=cap)
    total_packed = sum(s.seq_len for b in bins for s in b)
    assert total_packed == sum(s.seq_len for s in samples)
    assert len([s for b in bins for s in b]) == len(samples)
    for b in bins:
        assert sum(s.seq_len for s in b) <= cap


def test_bfd_packer_rejects_oversized_sample():
    oversized = [AnyResSample(sample_id=0, modality="video", num_tiles=40, tokens_per_tile=256)]
    with pytest.raises(ValueError):
        pack_bfd_cuseqlens(oversized, bin_capacity=8192)


def test_quad_balance_beats_token_only_imbalance():
    samples = generate_mixed_anyres_workload(num_samples=128, seed=42)
    _, tok_costs = pack_token_only_lpt(samples, num_ranks=8, bin_capacity=8192)
    _, quad_costs = pack_cost_aware_quad_balance(samples, num_ranks=8, bin_capacity=8192)
    tok_imb = max(tok_costs) / (sum(tok_costs) / 8)
    quad_imb = max(quad_costs) / (sum(quad_costs) / 8)
    assert quad_imb < 1.02, f"Expected near-ideal rank balance <1.02x, got {quad_imb:.4f}x"
    assert tok_imb > 1.30, f"Expected token-only sharding to suffer >1.30x imbalance, got {tok_imb:.4f}x"
    assert quad_imb < tok_imb


def test_rectangular_and_bucket_baselines_falsified():
    res = evaluate_all_pathways(num_samples=128, seed=42)
    rect = res["Rectangular-PadToMax-Batching"]
    bucket = res["Fixed-Bucket-Quantized-Padding"]
    bfd = res["RaggedCuSeqlens-BFD-Packer"]
    quad = res["CostAware-QuadBalance-BinPacker"]

    assert bfd.token_padding_ratio == 0.0
    assert bfd.quad_waste_ratio == 0.0
    assert rect.token_padding_ratio > 0.60
    assert rect.quad_waste_ratio > 0.80
    assert bucket.quad_waste_ratio > 0.30
    assert rect.total_flops_g > 4.0 * bfd.total_flops_g
    assert quad.total_flops_g < res["TokenOnly-LPT-Packing"].total_flops_g


def test_deterministic_workload_reproducibility():
    w1 = generate_mixed_anyres_workload(num_samples=64, seed=99)
    w2 = generate_mixed_anyres_workload(num_samples=64, seed=99)
    assert w1 == w2
