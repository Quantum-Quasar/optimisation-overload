"""Pytest suite for Lean 4 Kraft-McMillan Inequality & Huffman Optimality."""

import numpy as np
import pytest

import sim
import verify


def test_lean4_proofs_compile_pure_init() -> None:
    count = verify.verify_lean_proofs()
    assert count >= 12


def test_skewed_4sym_matches_lean_theorem14() -> None:
    freqs = [50, 25, 15, 10]
    lens = sim.build_huffman_lengths(freqs)
    wpl = sum(freqs[s] * l for s, l in lens.items())
    assert wpl == 175
    num, denom, kraft = sim.kraft_sum_exact(lens)
    assert num == denom
    assert kraft == pytest.approx(1.0, abs=1e-12)


def test_canonical_codes_prefix_free_and_roundtrip() -> None:
    freqs = [100, 40, 25, 12, 6, 3, 2, 1]
    lens = sim.build_huffman_lengths(freqs)
    codes = sim.canonical_codes_from_lengths(lens)

    # Check prefix-free property directly on all pairs
    code_list = list(codes.values())
    for i, c1 in enumerate(code_list):
        for j, c2 in enumerate(code_list):
            if i != j:
                assert not c2.startswith(c1)

    rng = np.random.default_rng(99)
    probs = np.array(freqs, dtype=np.float64) / sum(freqs)
    stream = rng.choice(len(freqs), size=2000, p=probs).tolist()
    bits = sim.encode_stream(stream, codes)
    decoded = sim.decode_stream(bits, codes)
    assert decoded == stream


def test_package_merge_respects_lmax_and_kraft() -> None:
    freqs = [500, 200, 100, 50, 25, 12, 6, 3, 2, 1, 1, 1, 1, 1, 1, 1]
    huff_lens = sim.build_huffman_lengths(freqs)
    assert max(huff_lens.values()) > 5

    pm_lens = sim.build_package_merge_lengths(freqs, max_len=5)
    assert max(pm_lens.values()) <= 5
    _, _, kraft = sim.kraft_sum_exact(pm_lens)
    assert kraft <= 1.0 + 1e-12

    huff_wpl = sum(freqs[s] * l for s, l in huff_lens.items())
    pm_wpl = sum(freqs[s] * l for s, l in pm_lens.items())
    assert huff_wpl <= pm_wpl


def test_package_merge_raises_when_impossible() -> None:
    with pytest.raises(ValueError):
        sim.build_package_merge_lengths([10, 10, 10, 10, 10], max_len=2)


def test_int4_gaussian_weights_benchmark() -> None:
    data = sim.run_all_benchmarks()
    b = {x["distribution"]: x for x in data["benchmarks"]}["int4_gaussian_weights"]
    assert b["roundtrip_exact"] is True
    assert b["pm_max_len"] <= 6
    assert b["bit_savings_vs_fixed_pct"] > 35.0
    assert b["entropy_bpp"] <= b["huffman_bpp"] <= b["pm_bpp"]


def test_int8_laplace_activations_benchmark() -> None:
    data = sim.run_all_benchmarks()
    b = {x["distribution"]: x for x in data["benchmarks"]}["int8_laplace_acts"]
    assert b["roundtrip_exact"] is True
    assert b["pm_max_len"] <= 10
    assert b["bit_savings_vs_fixed_pct"] > 36.0
    assert b["huffman_kraft"] <= 1.0 + 1e-12


def test_zipf_512_tokens_benchmark() -> None:
    data = sim.run_all_benchmarks()
    b = {x["distribution"]: x for x in data["benchmarks"]}["zipf_512_tokens"]
    assert b["roundtrip_exact"] is True
    assert b["pm_max_len"] <= 11
    assert b["bit_savings_vs_fixed_pct"] > 45.0
    assert b["pm_kraft"] <= 1.0 + 1e-12


def test_graveyard_diagnostics_and_determinism() -> None:
    r1 = sim.run_all_benchmarks()
    r2 = sim.run_all_benchmarks()
    assert r1 == r2
    diag = r1["diagnostics"]
    assert diag["non_prefix_kraft_sum"] == pytest.approx(1.25, abs=1e-12)
    assert diag["non_prefix_ambiguous_collision"] is True
    assert diag["naive_clamped_lmax5_kraft_sum"] > 1.0
    assert diag["fixed_over_huff_int4_ratio_x"] > 1.5
