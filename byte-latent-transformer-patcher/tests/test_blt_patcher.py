"""Unit and exactness tests for `byte-latent-transformer-patcher/`."""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    compute_byte_surprisal,
    count_utf8_mid_char_splits,
    fit_bigram_entropy_model,
    lpt_schedule_costs,
    make_mixed_byte_batch,
    patch_global_entropy_utf8_safe,
    patch_monotonic_spike_utf8_safe,
    run_benchmark_suite,
)


def test_lossless_byte_roundtrip_both_novel_patchers():
    samples = make_mixed_byte_batch(num_samples=32, seed=7)
    model = fit_bigram_entropy_model(samples)
    for s in samples:
        surp = compute_byte_surprisal(s.raw_bytes, model)
        p1 = patch_global_entropy_utf8_safe(s.raw_bytes, surp)
        p2 = patch_monotonic_spike_utf8_safe(s.raw_bytes, surp)
        assert b"".join(p1) == s.raw_bytes
        assert b"".join(p2) == s.raw_bytes
        assert count_utf8_mid_char_splits(p1) == 0
        assert count_utf8_mid_char_splits(p2) == 0


def test_utf8_valid_decoding_of_every_patch():
    samples = make_mixed_byte_batch(num_samples=16, seed=13)
    model = fit_bigram_entropy_model(samples)
    for s in samples:
        surp = compute_byte_surprisal(s.raw_bytes, model)
        for p in patch_global_entropy_utf8_safe(s.raw_bytes, surp):
            # Every single patch must decode cleanly as valid UTF-8 with 0 surrogate/replacement errors
            p.decode("utf-8", errors="strict")


def test_lpt_bin_packing_conservation_and_balance():
    costs = [120.0, 95.0, 88.0, 74.0, 60.0, 55.0, 42.0, 31.0, 29.0, 22.0, 18.0, 15.0]
    loads, ratio = lpt_schedule_costs(costs, num_ctas=4)
    assert abs(sum(loads) - sum(costs)) < 1e-12
    assert ratio <= 1.05


def test_max_patch_length_respected_on_ascii_stream():
    raw = b"a" * 100
    model = fit_bigram_entropy_model(make_mixed_byte_batch(num_samples=16, seed=1))
    surp = compute_byte_surprisal(raw, model)
    patches = patch_global_entropy_utf8_safe(raw, surp, theta_global=10.0, max_patch_len=8)
    assert all(len(p) <= 8 for p in patches)
    assert b"".join(patches) == raw


def test_falsified_dead_ends_fail_contracts():
    res = run_benchmark_suite()
    assert res["f1"].utf8_mid_char_splits > 100
    assert res["f2"].pad_waste_ratio > 0.45
    assert res["f3"].multilingual_fertility_ratio > 3.0
    assert res["algo1"].entropy_boundary_recall > res["f1"].entropy_boundary_recall + 0.25
