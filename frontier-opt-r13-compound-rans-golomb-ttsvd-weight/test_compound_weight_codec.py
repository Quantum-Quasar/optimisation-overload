"""Pytest suite (8 tests) for Compounded TT-SVD + Golomb-Rice + rANS Weight Codec."""

from __future__ import annotations

import numpy as np

from sim import (
    build_rans_frequency_table,
    decode_sparse_indices_gr,
    encode_sparse_indices_gr,
    golomb_rice_decode_gaps,
    golomb_rice_encode_gaps,
    make_structured_embedding_table,
    probe_rans_vs_huffman_floor,
    rans_decode,
    rans_encode,
    run_compounded_codec_benchmark,
    shannon_entropy_bits,
    tt_reconstruct,
    tt_svd_decompose,
)


def test_tt_svd_exact_low_rank_reconstruction() -> None:
    """TT-SVD reconstructs a structured 4096 x 256 embedding table with < 1% relative Frobenius error."""
    tt_shape = (8, 8, 8, 8, 16, 16)
    W = make_structured_embedding_table(V=4096, D=256, tt_shape=tt_shape, true_rank=16)
    cores = tt_svd_decompose(W.reshape(tt_shape), max_rank=16)
    W_hat = tt_reconstruct(cores, (4096, 256))
    rel_err = float(np.linalg.norm(W.astype(np.float64) - W_hat, ord="fro") / np.linalg.norm(W.astype(np.float64), ord="fro"))
    assert rel_err < 0.01
    assert sum(c.size for c in cores) < W.size / 100


def test_golomb_rice_bit_exact_roundtrip() -> None:
    """Golomb-Rice gap coding round-trips 0..1000 arbitrary gaps with 0 bit errors across k=0..5."""
    rng = np.random.default_rng(123)
    gaps = rng.geometric(p=0.25, size=2000) - 1
    for k in (0, 1, 2, 3, 5):
        raw, _ = golomb_rice_encode_gaps(gaps, k)
        dec = golomb_rice_decode_gaps(raw, len(gaps), k)
        assert np.array_equal(dec, gaps), f"Golomb-Rice mismatch at k={k}"


def test_sparse_index_golomb_rice_beats_32bit_csr() -> None:
    """Golomb-Rice sparse index encoding is bit-exact and >4x smaller than raw 32-bit CSR indices."""
    rng = np.random.default_rng(456)
    mask = rng.random(10000) < 0.30
    idx = np.flatnonzero(mask)
    raw, k, _ = encode_sparse_indices_gr(idx)
    dec = decode_sparse_indices_gr(raw, len(idx), k)
    assert np.array_equal(dec, idx)
    assert len(raw) * 4 < len(idx) * 4  # Strictly > 4x smaller than 32-bit CSR!


def test_rans_bit_exact_roundtrip_and_shannon_bound() -> None:
    """Streaming rANS decodes 10,000 symbols with 0 errors and < 0.05 bits/sym Shannon overhead."""
    rng = np.random.default_rng(789)
    syms = np.clip(np.rint(rng.laplace(loc=32.0, scale=6.0, size=10000)).astype(np.int64), 0, 63)
    freqs, cum = build_rans_frequency_table(syms, 64)
    stream = rans_encode(syms, freqs, cum)
    dec = rans_decode(stream, len(syms), freqs, cum)
    assert np.array_equal(dec, syms)
    H = shannon_entropy_bits(syms)
    actual_bps = (len(stream) * 8.0) / len(syms)
    assert actual_bps - H < 0.05


def test_rans_breaks_huffman_one_bit_floor() -> None:
    """On skewed p=0.85 binary source, rANS achieves < 0.65 bits/sym vs Huffman's 1.00 bit floor."""
    H, rans_bps, huff_floor = probe_rans_vs_huffman_floor(n=20000, p_zero=0.85)
    assert rans_bps < 0.65 < huff_floor
    assert rans_bps - H < 0.02


def test_compounded_ablation_strict_ordering() -> None:
    """Compounded pipeline strictly satisfies Dense > TT > TT+Sparse+GR > Full Compound and CR > 40x."""
    r = run_compounded_codec_benchmark()
    assert r.gr_bit_errors == 0
    assert r.rans_symbol_errors == 0
    assert r.compound_rel_frob_err < 0.02
    assert r.dense_bytes > r.tt_fp32_bytes > r.tt_sparse_gr_int8_bytes > r.full_compound_bytes
    assert r.cr_full_compound > 40.0
    assert r.rans_overhead_bps < 0.05


def test_raw_csr32_indices_waste_vs_golomb_rice() -> None:
    """Raw 32-bit CSR indices inflate sparse TT storage > 3x vs Golomb-Rice gap coding."""
    r = run_compounded_codec_benchmark()
    assert r.tt_sparse_csr32_bytes > 3 * r.tt_sparse_gr_int8_bytes


def test_edge_cases_empty_and_single_symbol() -> None:
    """Golomb-Rice handles empty/singleton index arrays and rANS handles 1-symbol streams cleanly."""
    raw0, k0, bits0 = encode_sparse_indices_gr(np.empty(0, dtype=np.int64))
    assert raw0 == b"" and bits0 == 0
    assert len(decode_sparse_indices_gr(raw0, 0, k0)) == 0

    single_idx = np.array([42], dtype=np.int64)
    raw1, k1, _ = encode_sparse_indices_gr(single_idx)
    assert np.array_equal(decode_sparse_indices_gr(raw1, 1, k1), single_idx)

    syms = np.array([5, 5, 5, 5], dtype=np.int64)
    freqs, cum = build_rans_frequency_table(syms, 8)
    dec = rans_decode(rans_encode(syms, freqs, cum), 4, freqs, cum)
    assert np.array_equal(dec, syms)
