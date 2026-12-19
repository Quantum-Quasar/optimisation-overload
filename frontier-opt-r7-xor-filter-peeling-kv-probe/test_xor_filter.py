#!/usr/bin/env python3
"""Pytest suite for Graf-Lemire Xor8/Xor16 Filters vs Optimal Bloom Filters."""

import numpy as np
import pytest

from sim import OptimalBloomFilter, PeelingFailureError, XorFilter


def test_xor8_zero_false_negatives_and_fpr() -> None:
    keys = np.arange(1, 20_001, dtype=np.uint64)
    neg = np.arange(5_000_000, 5_100_000, dtype=np.uint64)
    xf = XorFilter(keys, fingerprint_bits=8)

    assert bool(np.all(xf.contains_batch(keys))), "Xor8 must have 0% false negatives"
    fpr = float(np.mean(xf.contains_batch(neg)))
    assert fpr < 0.005, f"Xor8 FPR out of bounds: {fpr:.6f}"
    assert xf.memory_accesses_per_query == 3


def test_xor16_zero_false_negatives_and_fpr() -> None:
    keys = np.arange(100, 20_100, dtype=np.uint64)
    neg = np.arange(8_000_000, 8_250_000, dtype=np.uint64)
    xf = XorFilter(keys, fingerprint_bits=16)

    assert bool(np.all(xf.contains_batch(keys))), "Xor16 must have 0% false negatives"
    fpr = float(np.mean(xf.contains_batch(neg)))
    assert fpr < 5e-5, f"Xor16 FPR out of bounds: {fpr:.6f}"
    assert xf.memory_accesses_per_query == 3


def test_disjoint_three_block_hashing() -> None:
    keys = np.arange(1, 5_001, dtype=np.uint64)
    xf = XorFilter(keys, fingerprint_bits=8)
    h0, h1, h2, _ = xf._hash_slots_and_fp(keys, xf.seed)

    assert bool(np.all(h0 < xf.block_len))
    assert bool(np.all((h1 >= xf.block_len) & (h1 < 2 * xf.block_len)))
    assert bool(np.all((h2 >= 2 * xf.block_len) & (h2 < 3 * xf.block_len)))
    assert bool(np.all((h0 != h1) & (h1 != h2) & (h0 != h2)))


def test_memory_dominance_over_bloom() -> None:
    keys = np.arange(1, 30_001, dtype=np.uint64)
    for bits in (8, 16):
        xf = XorFilter(keys, fingerprint_bits=bits)
        bf = OptimalBloomFilter(keys, target_bits=bits)
        savings = (1.0 - xf.bits_per_key / bf.bits_per_key) * 100.0
        assert xf.bits_per_key < bf.bits_per_key
        assert savings > 14.0, f"Expected >14% savings for {bits}-bit, got {savings:.2f}%"


def test_probe_count_dominance_over_bloom() -> None:
    keys = np.arange(1, 10_001, dtype=np.uint64)
    xf8 = XorFilter(keys, fingerprint_bits=8)
    bf8 = OptimalBloomFilter(keys, target_bits=8)
    hits8, avg_probes8 = bf8.contains_batch(keys)
    assert bool(np.all(hits8))
    assert xf8.memory_accesses_per_query == 3
    assert int(round(avg_probes8)) == 8

    xf16 = XorFilter(keys, fingerprint_bits=16)
    bf16 = OptimalBloomFilter(keys, target_bits=16)
    hits16, avg_probes16 = bf16.contains_batch(keys)
    assert bool(np.all(hits16))
    assert xf16.memory_accesses_per_query == 3
    assert int(round(avg_probes16)) == 16


def test_sub_threshold_peeling_fails_cleanly() -> None:
    keys = np.arange(1, 5_001, dtype=np.uint64)
    with pytest.raises(PeelingFailureError):
        XorFilter(
            keys,
            fingerprint_bits=8,
            load_factor=1.10,
            additive_margin=0,
            max_retries=3,
        )


def test_small_keyset_edge_cases() -> None:
    for n in (1, 2, 10, 64, 256):
        keys = np.arange(1, n + 1, dtype=np.uint64)
        xf = XorFilter(keys, fingerprint_bits=8)
        assert bool(np.all(xf.contains_batch(keys)))


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        XorFilter(np.array([], dtype=np.uint64), fingerprint_bits=8)
    with pytest.raises(ValueError):
        XorFilter(np.array([1, 2, 3], dtype=np.uint64), fingerprint_bits=12)
