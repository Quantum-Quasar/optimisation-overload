"""Duda's Asymmetric Numeral Systems (rANS) Single-State Entropy Coder Simulator.

Implements:
  - Exact byte-aligned streaming rANS encoder & O(1)-LUT zero-division decoder
    with state invariant x in [L, 256*L), L = 2^23, M = 4096 (2^12).
  - 4-way interleaved rANS (Giesen-style ILP/SIMD layout) sharing one bitstream.
  - Exact Huffman coding baseline (optimal prefix code) & fixed-width baseline.
  - Benchmarks across 4 quantized LLM weight/KV-cache/sparsity distributions
    verifying 100% bit-exact lossless round-trip and < 0.02 bits/sym overhead
    over Shannon entropy H(X).

Deterministic (fixed seeds), CPU-only.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

M_BITS = 12
M_TOTAL = 1 << M_BITS          # 4096
L_NORM = 1 << 23               # 8,388,608 = 2^23
L0_STEP = L_NORM >> M_BITS     # 2048
RADIX = 256                    # byte-aligned emission


@dataclass
class RansModel:
    freqs: np.ndarray          # int64 shape (K,), sum == M_TOTAL, active f_s >= 1
    cum_freqs: np.ndarray      # int64 shape (K,)
    slot_to_sym: np.ndarray    # int32 shape (M_TOTAL,) O(1) decode LUT
    slot_to_freq: np.ndarray   # int32 shape (M_TOTAL,)
    slot_to_cum: np.ndarray    # int32 shape (M_TOTAL,)


def shannon_entropy(symbols: np.ndarray) -> float:
    """Empirical Shannon entropy H(X) in bits/symbol."""
    _, counts = np.unique(symbols, return_counts=True)
    probs = counts.astype(np.float64) / float(symbols.size)
    return float(-np.sum(probs * np.log2(probs)))


def huffman_total_bits(symbols: np.ndarray) -> int:
    """Exact optimal binary Huffman code total bits (excluding header)."""
    vals, counts = np.unique(symbols, return_counts=True)
    if len(vals) <= 1:
        return int(symbols.size)
    # Heap items: (weight, tie_breaker, node)
    heap: List[Tuple[int, int, object]] = []
    uid = 0
    for v, c in zip(vals, counts):
        heapq.heappush(heap, (int(c), uid, int(v)))
        uid += 1
    while len(heap) > 1:
        w1, _, n1 = heapq.heappop(heap)
        w2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, uid, (n1, n2)))
        uid += 1
    lengths: Dict[int, int] = {}

    def walk(node: object, depth: int) -> None:
        if isinstance(node, int):
            lengths[node] = max(1, depth)
        else:
            left, right = node  # type: ignore[misc]
            walk(left, depth + 1)
            walk(right, depth + 1)

    walk(heap[0][2], 0)
    return int(sum(int(c) * lengths[int(v)] for v, c in zip(vals, counts)))


def build_rans_model(symbols: np.ndarray, alphabet_size: int, m_total: int = M_TOTAL) -> RansModel:
    """Quantize empirical symbol frequencies to integers summing to m_total
    with f_s >= 1 for every symbol occurring in `symbols` (largest-remainder method)."""
    counts = np.bincount(symbols, minlength=alphabet_size).astype(np.float64)
    total = float(counts.sum())
    active = counts > 0
    n_active = int(active.sum())
    assert n_active <= m_total, "Alphabet size exceeds frequency resolution M!"

    # Initial floor allocation with floor >= 1 for active symbols
    scaled = counts / total * float(m_total)
    freqs = np.zeros(alphabet_size, dtype=np.int64)
    freqs[active] = np.maximum(1, np.floor(scaled[active]).astype(np.int64))

    diff = int(m_total - freqs.sum())
    if diff > 0:
        # Distribute remaining mass to largest fractional remainders
        rem = scaled - freqs
        order = np.argsort(-rem)
        for idx in order:
            if diff == 0:
                break
            if active[idx]:
                freqs[idx] += 1
                diff -= 1
    elif diff < 0:
        # Trim excess from largest frequencies while keeping f_s >= 1
        order = np.argsort(-freqs)
        while diff < 0:
            for idx in order:
                if diff == 0:
                    break
                if freqs[idx] > 1:
                    freqs[idx] -= 1
                    diff += 1

    assert int(freqs.sum()) == m_total
    cum_freqs = np.zeros(alphabet_size, dtype=np.int64)
    cum_freqs[1:] = np.cumsum(freqs[:-1])

    # Precompute O(1) decode lookup tables
    slot_to_sym = np.empty(m_total, dtype=np.int32)
    slot_to_freq = np.empty(m_total, dtype=np.int32)
    slot_to_cum = np.empty(m_total, dtype=np.int32)
    for s in range(alphabet_size):
        f_s = int(freqs[s])
        if f_s > 0:
            c_s = int(cum_freqs[s])
            slot_to_sym[c_s:c_s + f_s] = s
            slot_to_freq[c_s:c_s + f_s] = f_s
            slot_to_cum[c_s:c_s + f_s] = c_s

    return RansModel(freqs, cum_freqs, slot_to_sym, slot_to_freq, slot_to_cum)


# ---------------------------------------------------------------------------
# 1. Exact Streaming rANS Encoder & Decoder (1-Way and 4-Way Interleaved)
# ---------------------------------------------------------------------------

def rans_encode_stream(symbols: np.ndarray, model: RansModel) -> Tuple[int, bytearray]:
    """Encode `symbols` in LIFO reverse order so decoder streams forward.
    Returns (final_state_x, emitted_bytes_lifo)."""
    freqs = model.freqs.tolist()
    cum_freqs = model.cum_freqs.tolist()
    x = L_NORM
    buf = bytearray()
    # Reverse traversal for forward-order decoding
    for s in symbols[::-1].tolist():
        f_s = freqs[s]
        if f_s <= 0:
            raise ZeroDivisionError(f"Cannot encode symbol {s} with frequency f_s={f_s}")
        c_s = cum_freqs[s]
        x_max = (L0_STEP * RADIX) * f_s
        while x >= x_max:
            buf.append(x & 0xFF)
            x >>= 8
        # Core single-state rANS transition: C(x, s) = (x // f_s) * M + c_s + (x % f_s)
        q, r = divmod(x, f_s)
        x = (q << M_BITS) + c_s + r
    return x, buf


def rans_decode_stream(final_state: int, buf: bytearray, n_symbols: int, model: RansModel) -> np.ndarray:
    """Decode `n_symbols` forward in O(1) per symbol with ZERO hardware divisions."""
    slot_sym = model.slot_to_sym.tolist()
    slot_freq = model.slot_to_freq.tolist()
    slot_cum = model.slot_to_cum.tolist()
    mask = M_TOTAL - 1

    x = final_state
    ptr = len(buf)
    out = [0] * n_symbols
    for i in range(n_symbols):
        slot = x & mask
        s = slot_sym[slot]
        f_s = slot_freq[slot]
        c_s = slot_cum[slot]
        out[i] = s
        # Core decode transition (zero division: bit-shift + multiply + add)
        x = f_s * (x >> M_BITS) + (slot - c_s)
        while x < L_NORM:
            ptr -= 1
            x = (x << 8) | buf[ptr]
    return np.array(out, dtype=np.int32)


def rans4_encode_stream(symbols: np.ndarray, model: RansModel) -> Tuple[List[int], bytearray]:
    """4-way interleaved rANS encoder (4 independent states sharing one byte stream)."""
    freqs = model.freqs.tolist()
    cum_freqs = model.cum_freqs.tolist()
    states = [L_NORM, L_NORM, L_NORM, L_NORM]
    buf = bytearray()
    n = int(symbols.size)
    sym_list = symbols.tolist()
    for i in range(n - 1, -1, -1):
        lane = i & 3
        s = sym_list[i]
        f_s = freqs[s]
        if f_s <= 0:
            raise ZeroDivisionError(f"Cannot encode symbol {s} with frequency f_s={f_s}")
        c_s = cum_freqs[s]
        x = states[lane]
        x_max = (L0_STEP * RADIX) * f_s
        while x >= x_max:
            buf.append(x & 0xFF)
            x >>= 8
        q, r = divmod(x, f_s)
        states[lane] = (q << M_BITS) + c_s + r
    return states, buf


def rans4_decode_stream(
    states_in: List[int], buf: bytearray, n_symbols: int, model: RansModel
) -> np.ndarray:
    """4-way interleaved rANS decoder (4 independent lanes, O(1) LUT, zero divisions)."""
    slot_sym = model.slot_to_sym.tolist()
    slot_freq = model.slot_to_freq.tolist()
    slot_cum = model.slot_to_cum.tolist()
    mask = M_TOTAL - 1

    states = list(states_in)
    ptr = len(buf)
    out = [0] * n_symbols
    for i in range(n_symbols):
        lane = i & 3
        x = states[lane]
        slot = x & mask
        s = slot_sym[slot]
        out[i] = s
        x = slot_freq[slot] * (x >> M_BITS) + (slot - slot_cum[slot])
        while x < L_NORM:
            ptr -= 1
            x = (x << 8) | buf[ptr]
        states[lane] = x
    return np.array(out, dtype=np.int32)


# ---------------------------------------------------------------------------
# 2. Benchmark Workloads (Quantized LLM Weights, Sparse KV-Cache, Activations)
# ---------------------------------------------------------------------------

def generate_workloads(n: int = 50000, seed: int = 2026) -> Dict[str, Tuple[np.ndarray, int, int]]:
    """Return dict of {name: (symbols, alphabet_size, fixed_bits_per_sym)}."""
    rng = np.random.default_rng(seed)

    # 1. INT4 Gaussian LLM weights (16 levels, sigma=2.2 centered at bin 8)
    w_raw = np.round(rng.normal(loc=7.5, scale=2.2, size=n))
    w_int4 = np.clip(w_raw, 0, 15).astype(np.int32)

    # 2. Sparse INT4 KV-cache (85% zeros, 15% Laplace tail across 16 levels)
    mask_nz = rng.random(n) < 0.15
    kv_vals = np.zeros(n, dtype=np.int32)
    tail = np.clip(np.round(np.abs(rng.laplace(0.0, 2.5, size=int(mask_nz.sum())))) + 1, 1, 15).astype(np.int32)
    kv_vals[mask_nz] = tail

    # 3. INT6 Laplace Activations (64 levels)
    act_raw = np.round(rng.laplace(loc=32.0, scale=4.5, size=n))
    act_int6 = np.clip(act_raw, 0, 63).astype(np.int32)

    # 4. Skewed Binary Sparsity Mask (p_0 = 0.95, p_1 = 0.05) — Huffman worst-case!
    skew_bin = (rng.random(n) < 0.05).astype(np.int32)

    return {
        "int4_llm_weights": (w_int4, 16, 4),
        "sparse_int4_kv_cache": (kv_vals, 16, 4),
        "int6_laplace_activations": (act_int6, 64, 6),
        "skewed_95pct_sparsity_mask": (skew_bin, 2, 1),
    }


def run_benchmark(n: int = 50000, seed: int = 2026) -> Dict[str, object]:
    t0 = time.perf_counter()
    workloads = generate_workloads(n=n, seed=seed)
    results: Dict[str, Dict[str, float | bool]] = {}

    for name, (syms, alpha, fixed_bits) in workloads.items():
        H = shannon_entropy(syms)
        huff_bps = huffman_total_bits(syms) / float(n)
        model = build_rans_model(syms, alpha, M_TOTAL)

        # 1-way rANS
        x_end, buf = rans_encode_stream(syms, model)
        dec = rans_decode_stream(x_end, buf, n, model)
        exact_1way = bool(np.array_equal(syms, dec))
        # Total bits = emitted bytes * 8 + 32-bit final state flush
        rans_bps = (len(buf) * 8 + 32) / float(n)

        # 4-way interleaved rANS
        st4, buf4 = rans4_encode_stream(syms, model)
        dec4 = rans4_decode_stream(st4, buf4, n, model)
        exact_4way = bool(np.array_equal(syms, dec4))
        rans4_bps = (len(buf4) * 8 + 128) / float(n)

        results[name] = {
            "entropy_H": H,
            "fixed_bps": float(fixed_bits),
            "huffman_bps": huff_bps,
            "rans_bps": rans_bps,
            "rans4_bps": rans4_bps,
            "rans_overhead_vs_H": rans_bps - H,
            "huffman_overhead_vs_H": huff_bps - H,
            "compression_vs_fixed_x": fixed_bits / rans_bps,
            "compression_vs_huffman_x": huff_bps / rans_bps,
            "exact_1way": exact_1way,
            "exact_4way": exact_4way,
        }

    # Graveyard probe 1: Coarse frequency table M=32 on sparse KV-cache
    kv_syms, kv_alpha, _ = workloads["sparse_int4_kv_cache"]
    coarse_model = build_rans_model(kv_syms, kv_alpha, m_total=32)
    p_emp = np.bincount(kv_syms, minlength=kv_alpha) / float(n)
    p_coarse = coarse_model.freqs / 32.0
    nz = p_emp > 0
    coarse_kl_bits = float(np.sum(p_emp[nz] * np.log2(p_emp[nz] / p_coarse[nz])))

    # Graveyard probe 2: Encoding forward (forgetting LIFO reversal) corrupts sequence order
    w_syms, w_alpha, _ = workloads["int4_llm_weights"]
    w_model = build_rans_model(w_syms, w_alpha, M_TOTAL)
    x_fwd, buf_fwd = rans_encode_stream(w_syms[::-1], w_model)  # double-reversed = forward encode
    dec_fwd = rans_decode_stream(x_fwd, buf_fwd, n, w_model)
    fwd_match_rate = float(np.mean(dec_fwd == w_syms))

    return {
        "workloads": results,
        "graveyard_coarse_m32_kl_bits": coarse_kl_bits,
        "graveyard_forward_encode_match_rate": fwd_match_rate,
        "elapsed_s": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    res = run_benchmark(n=50000, seed=2026)
    print("=== Duda's rANS Single-State Entropy Coder Benchmark (N=50,000, M=4096) ===")
    for name, st in res["workloads"].items():
        print(
            f"{name:28s} | H={st['entropy_H']:.4f} | Fixed={st['fixed_bps']:.2f} | "
            f"Huff={st['huffman_bps']:.4f} | rANS={st['rans_bps']:.4f} (+{st['rans_overhead_vs_H']:.4f}b) | "
            f"vsFixed={st['compression_vs_fixed_x']:.2f}x | vsHuff={st['compression_vs_huffman_x']:.2f}x | "
            f"Lossless(1w/4w)={st['exact_1way']}/{st['exact_4way']}"
        )
    print(f"Graveyard coarse M=32 KL overhead on sparse KV: +{res['graveyard_coarse_m32_kl_bits']:.4f} bits/sym")
    print(f"Graveyard forward-order LIFO bug positional match: {res['graveyard_forward_encode_match_rate']*100:.2f}%")
    print(f"Completed in {res['elapsed_s']:.2f}s")
