"""Unit and lossless round-trip tests for Duda's rANS single-state entropy coder."""

import numpy as np
import pytest

from sim import (
    M_TOTAL,
    build_rans_model,
    generate_workloads,
    huffman_total_bits,
    rans4_decode_stream,
    rans4_encode_stream,
    rans_decode_stream,
    rans_encode_stream,
    shannon_entropy,
)


def test_single_step_rans_bijection_exhaustive():
    """Verify decode(encode(x, s)) == (x, s) exhaustively across states and symbols."""
    freqs = np.array([3, 5, 2, 6], dtype=np.int64)  # M = 16
    cum = np.array([0, 3, 8, 10], dtype=np.int64)
    M = 16
    for s in range(4):
        f_s, c_s = int(freqs[s]), int(cum[s])
        for x in range(16, 200):
            x_next = (x // f_s) * M + c_s + (x % f_s)
            slot = x_next % M
            assert c_s <= slot < c_s + f_s
            x_rec = f_s * (x_next // M) + (slot - c_s)
            assert x_rec == x


@pytest.mark.parametrize(
    "workload_name",
    [
        "int4_llm_weights",
        "sparse_int4_kv_cache",
        "int6_laplace_activations",
        "skewed_95pct_sparsity_mask",
    ],
)
def test_1way_and_4way_rans_bit_exact_and_near_entropy(workload_name):
    """Verify 100% bit-exact lossless round-trip and <0.02 bits/sym overhead vs H(X)."""
    wls = generate_workloads(n=20000, seed=7)
    syms, alpha, _ = wls[workload_name]
    H = shannon_entropy(syms)
    model = build_rans_model(syms, alpha, M_TOTAL)

    x1, buf1 = rans_encode_stream(syms, model)
    dec1 = rans_decode_stream(x1, buf1, syms.size, model)
    assert np.array_equal(syms, dec1)
    bps1 = (len(buf1) * 8 + 32) / float(syms.size)
    assert bps1 - H < 0.02

    st4, buf4 = rans4_encode_stream(syms, model)
    dec4 = rans4_decode_stream(st4, buf4, syms.size, model)
    assert np.array_equal(syms, dec4)
    bps4 = (len(buf4) * 8 + 128) / float(syms.size)
    assert bps4 - H < 0.02


def test_rans_strictly_beats_huffman_on_skewed_kv_and_masks():
    """Verify rANS achieves >1.3x over Huffman on sparse KV and >3.3x on 95% binary mask."""
    wls = generate_workloads(n=30000, seed=42)
    for name, min_gain in [("sparse_int4_kv_cache", 1.3), ("skewed_95pct_sparsity_mask", 3.3)]:
        syms, alpha, _ = wls[name]
        huff_bps = huffman_total_bits(syms) / float(syms.size)
        model = build_rans_model(syms, alpha, M_TOTAL)
        _, buf = rans_encode_stream(syms, model)
        rans_bps = (len(buf) * 8 + 32) / float(syms.size)
        assert huff_bps / rans_bps > min_gain


def test_model_frequency_quantization_invariants():
    """Every active symbol gets f_s >= 1 and sum(f_s) == M_TOTAL."""
    rng = np.random.default_rng(123)
    syms = np.concatenate([np.zeros(9999, dtype=np.int32), np.array([15], dtype=np.int32)])
    model = build_rans_model(syms, 16, M_TOTAL)
    assert int(model.freqs.sum()) == M_TOTAL
    assert model.freqs[0] == M_TOTAL - 1
    assert model.freqs[15] == 1  # rare active symbol guaranteed non-zero!


def test_empty_and_single_symbol_edge_cases():
    """Verify rANS handles short and constant streams losslessly."""
    syms = np.full(100, 3, dtype=np.int32)
    model = build_rans_model(syms, 8, M_TOTAL)
    x_end, buf = rans_encode_stream(syms, model)
    dec = rans_decode_stream(x_end, buf, syms.size, model)
    assert np.array_equal(syms, dec)


def test_zero_frequency_symbol_raises_division_error():
    """Graveyard check: attempting to encode a symbol with f_s = 0 triggers ZeroDivisionError."""
    syms = np.zeros(100, dtype=np.int32)
    model = build_rans_model(syms, 4, M_TOTAL)
    assert model.freqs[1] == 0
    bad_syms = np.array([0, 1, 0], dtype=np.int32)
    with pytest.raises(ZeroDivisionError):
        rans_encode_stream(bad_syms, model)
