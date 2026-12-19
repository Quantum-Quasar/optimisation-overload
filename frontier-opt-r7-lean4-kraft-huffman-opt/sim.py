"""Canonical Huffman & Package-Merge Length-Limited Huffman Encoder/Decoder.

Mirrors the Lean 4 formal proofs in `proofs.lean`:
- Exact Canonical Huffman code construction (minimizing average bit-length).
- Exact Larmore-Hirschberg Package-Merge algorithm for length-limited prefix codes (`max_len <= L_max`),
  enabling single-table GPU/SIMD LUT decoding without sacrificing prefix-freeness.
- Bit-level encoder/decoder verifying lossless round-trip on quantized weight/activation/token streams.
- Exact Kraft sum (`sum 2^{-l_i} <= 1.0`), Shannon entropy gap (`H(P) <= L < H(P) + 1`), and
  bit-rate savings over fixed-length codes.
- Graveyard diagnostics for rejected non-prefix / naive-clamped codes.
"""

from dataclasses import dataclass, asdict
import heapq
import math
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Huffman & Package-Merge Length-Limited Code Construction
# ---------------------------------------------------------------------------


def build_huffman_lengths(freqs: Sequence[int]) -> Dict[int, int]:
    """Compute optimal Huffman codeword lengths for all symbols with freq > 0."""
    active = [(int(f), idx) for idx, f in enumerate(freqs) if f > 0]
    if not active:
        return {}
    if len(active) == 1:
        return {active[0][1]: 1}

    # Heap entries: (weight, tie_breaker, subtree)
    heap: List[Tuple[int, int, Any]] = []
    counter = 0
    for f, sym in active:
        heapq.heappush(heap, (f, counter, sym))
        counter += 1

    while len(heap) > 1:
        w1, _, n1 = heapq.heappop(heap)
        w2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, counter, (n1, n2)))
        counter += 1

    lengths: Dict[int, int] = {}

    def walk(node: Any, depth: int) -> None:
        if isinstance(node, int):
            lengths[node] = depth
        else:
            walk(node[0], depth + 1)
            walk(node[1], depth + 1)

    walk(heap[0][2], 0)
    return lengths


def build_package_merge_lengths(freqs: Sequence[int], max_len: int) -> Dict[int, int]:
    """Larmore-Hirschberg Package-Merge algorithm for optimal length-limited prefix codes.

    Guarantees:
      - Every active symbol has `1 <= length <= max_len`
      - Exact Kraft sum `sum_i 2^{-l_i} <= 1`
      - Globally minimal weighted path length subject to `l_i <= max_len`
    """
    active = sorted([(int(f), sym) for sym, f in enumerate(freqs) if f > 0])
    n = len(active)
    if n == 0:
        return {}
    if n == 1:
        return {active[0][1]: 1}
    if (1 << max_len) < n:
        raise ValueError(f"Impossible L_max={max_len} for {n} active symbols (need 2^L_max >= n)")

    # Coin items: (weight, list_of_symbols)
    base_coins: List[Tuple[int, List[int]]] = [(f, [sym]) for f, sym in active]
    prev_packages: List[Tuple[int, List[int]]] = []

    for _ in range(max_len - 1):
        merged = sorted(base_coins + prev_packages, key=lambda x: x[0])
        next_packages: List[Tuple[int, List[int]]] = []
        for i in range(0, len(merged) - 1, 2):
            w = merged[i][0] + merged[i + 1][0]
            syms = merged[i][1] + merged[i + 1][1]
            next_packages.append((w, syms))
        prev_packages = next_packages

    # On the final level, take the 2*n - 2 lightest coins from base_coins + prev_packages
    final_items = sorted(base_coins + prev_packages, key=lambda x: x[0])[: 2 * n - 2]
    lengths: Dict[int, int] = {sym: 0 for _, sym in active}
    for _, syms in final_items:
        for s in syms:
            lengths[s] += 1
    return lengths


def canonical_codes_from_lengths(lengths: Dict[int, int]) -> Dict[int, str]:
    """Generate canonical binary prefix-free codewords from codeword lengths."""
    ordered = sorted(lengths.items(), key=lambda kv: (kv[1], kv[0]))
    codes: Dict[int, str] = {}
    code_val = 0
    prev_len = 0
    for sym, length in ordered:
        code_val <<= length - prev_len
        codes[sym] = format(code_val, f"0{length}b")
        code_val += 1
        prev_len = length
    return codes


def kraft_sum_exact(lengths: Dict[int, int]) -> Tuple[int, int, float]:
    """Return exact integer Kraft numerator, denominator `2^L_max`, and float Kraft sum."""
    if not lengths:
        return 0, 1, 0.0
    l_max = max(lengths.values())
    denom = 1 << l_max
    num = sum(1 << (l_max - l) for l in lengths.values())
    return num, denom, num / denom


def shannon_entropy(freqs: Sequence[int]) -> float:
    total = sum(freqs)
    if total == 0:
        return 0.0
    h = 0.0
    for f in freqs:
        if f > 0:
            p = f / total
            h -= p * math.log2(p)
    return h


def encode_stream(stream: Sequence[int], codes: Dict[int, str]) -> str:
    return "".join(codes[int(s)] for s in stream)


def decode_stream(bitstring: str, codes: Dict[int, str]) -> List[int]:
    """Decode a prefix-free bitstring using a binary trie."""
    trie: Dict[str, Any] = {}
    for sym, bits in codes.items():
        node = trie
        for ch in bits:
            node = node.setdefault(ch, {})
        if "_sym" in node:
            raise ValueError("Duplicate codeword")
        node["_sym"] = sym

    out: List[int] = []
    node = trie
    for ch in bitstring:
        if ch not in node:
            raise ValueError("Invalid bit sequence")
        node = node[ch]
        if "_sym" in node:
            out.append(node["_sym"])
            node = trie
    if node is not trie:
        raise ValueError("Truncated bitstring")
    return out


# ---------------------------------------------------------------------------
# 2. Quantized ML Distribution Benchmarks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CodecResult:
    distribution: str
    alphabet_size: int
    stream_len: int
    fixed_bpp: float
    entropy_bpp: float
    huffman_bpp: float
    huffman_max_len: int
    huffman_kraft: float
    pm_lmax_limit: int
    pm_bpp: float
    pm_max_len: int
    pm_kraft: float
    bit_savings_vs_fixed_pct: float
    roundtrip_exact: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _bench_distribution(
    name: str, stream: np.ndarray, alphabet_size: int, pm_lmax: int
) -> CodecResult:
    freqs = np.bincount(stream, minlength=alphabet_size).tolist()
    fixed_bpp = math.ceil(math.log2(alphabet_size))
    ent = shannon_entropy(freqs)

    huff_lens = build_huffman_lengths(freqs)
    huff_codes = canonical_codes_from_lengths(huff_lens)
    _, _, huff_kraft = kraft_sum_exact(huff_lens)
    huff_bits = encode_stream(stream, huff_codes)
    huff_dec = decode_stream(huff_bits, huff_codes)
    huff_ok = np.array_equal(stream, np.array(huff_dec, dtype=stream.dtype))

    pm_lens = build_package_merge_lengths(freqs, max_len=pm_lmax)
    pm_codes = canonical_codes_from_lengths(pm_lens)
    _, _, pm_kraft = kraft_sum_exact(pm_lens)
    pm_bits = encode_stream(stream, pm_codes)
    pm_dec = decode_stream(pm_bits, pm_codes)
    pm_ok = np.array_equal(stream, np.array(pm_dec, dtype=stream.dtype))

    huff_bpp = len(huff_bits) / len(stream)
    pm_bpp = len(pm_bits) / len(stream)

    return CodecResult(
        distribution=name,
        alphabet_size=alphabet_size,
        stream_len=int(len(stream)),
        fixed_bpp=float(fixed_bpp),
        entropy_bpp=float(ent),
        huffman_bpp=float(huff_bpp),
        huffman_max_len=max(huff_lens.values()),
        huffman_kraft=float(huff_kraft),
        pm_lmax_limit=pm_lmax,
        pm_bpp=float(pm_bpp),
        pm_max_len=max(pm_lens.values()),
        pm_kraft=float(pm_kraft),
        bit_savings_vs_fixed_pct=100.0 * (fixed_bpp - huff_bpp) / fixed_bpp,
        roundtrip_exact=bool(huff_ok and pm_ok),
    )


def run_graveyard_diagnostics() -> Dict[str, Any]:
    """Quantify rejected naive coding schemes documented in graveyard.md:
    1. Non-prefix code {0: '0', 1: '1', 2: '01'} -> Kraft sum = 1.25 > 1.0, ambiguous decode ('01' = [0,1] or [2]).
    2. Naive length clamping on skewed INT4 weights (clamp lengths > 5 to 5) -> Kraft sum > 1.0 (unbuildable!).
    3. Fixed-length coding overhead on skewed INT4 Gaussian weights (~35% wasted bandwidth).
    """
    # 1. Non-prefix code Kraft violation & ambiguity
    bad_codes = {0: "0", 1: "1", 2: "01"}
    bad_lens = {k: len(v) for k, v in bad_codes.items()}
    _, _, non_prefix_kraft = kraft_sum_exact(bad_lens)
    ambiguous_collision = (bad_codes[0] + bad_codes[1]) == bad_codes[2]

    # 2. Naive clamping of Huffman lengths on skewed INT4 weights
    rng = np.random.default_rng(202)
    w_int4 = np.clip(np.round(rng.normal(0.0, 1.35, size=10000)) + 8, 0, 15).astype(np.int64)
    freqs = np.bincount(w_int4, minlength=16).tolist()
    huff_lens = build_huffman_lengths(freqs)
    clamped_lens = {k: min(v, 5) for k, v in huff_lens.items()}
    _, _, naive_clamp_kraft = kraft_sum_exact(clamped_lens)

    # 3. Fixed-length waste ratio on INT4 weights
    huff_bpp = sum(freqs[s] * l for s, l in huff_lens.items()) / len(w_int4)
    fixed_over_huff_x = 4.0 / huff_bpp

    return {
        "non_prefix_kraft_sum": float(non_prefix_kraft),
        "non_prefix_ambiguous_collision": bool(ambiguous_collision),
        "naive_clamped_lmax5_kraft_sum": float(naive_clamp_kraft),
        "fixed_over_huff_int4_ratio_x": float(fixed_over_huff_x),
    }


def run_all_benchmarks() -> Dict[str, Any]:
    rng = np.random.default_rng(202)

    # 1. INT4 Gaussian-quantized LLM weights (16 symbols)
    w_int4 = np.clip(np.round(rng.normal(0.0, 1.35, size=10000)) + 8, 0, 15).astype(np.int64)
    r_int4 = _bench_distribution("int4_gaussian_weights", w_int4, alphabet_size=16, pm_lmax=6)

    # 2. INT8 Laplace-distributed activations (256 symbols)
    a_int8 = np.clip(np.round(rng.laplace(0.0, 6.0, size=10000)) + 128, 0, 255).astype(np.int64)
    r_int8 = _bench_distribution("int8_laplace_acts", a_int8, alphabet_size=256, pm_lmax=10)

    # 3. Zipfian token IDs (512 symbols, s=1.35)
    ranks = np.arange(1, 513, dtype=np.float64)
    probs = (1.0 / (ranks ** 1.35))
    probs /= probs.sum()
    toks = rng.choice(512, size=10000, p=probs).astype(np.int64)
    r_zipf = _bench_distribution("zipf_512_tokens", toks, alphabet_size=512, pm_lmax=11)

    return {
        "benchmarks": [r_int4.to_dict(), r_int8.to_dict(), r_zipf.to_dict()],
        "diagnostics": run_graveyard_diagnostics(),
    }


if __name__ == "__main__":
    data = run_all_benchmarks()
    print("=== Canonical Huffman & Package-Merge Benchmarks ===")
    print(
        f"{'distribution':<22} {'Fixed':>6} {'H(P)':>6} {'Huff':>6} {'PM':>6} "
        f"{'H_Lmax':>6} {'PM_Lmax':>7} {'Cut%':>7} {'Kraft':>6} {'Exact':>6}"
    )
    for b in data["benchmarks"]:
        print(
            f"{b['distribution']:<22} {b['fixed_bpp']:>6.2f} {b['entropy_bpp']:>6.3f} "
            f"{b['huffman_bpp']:>6.3f} {b['pm_bpp']:>6.3f} {b['huffman_max_len']:>6} "
            f"{b['pm_max_len']:>7} {b['bit_savings_vs_fixed_pct']:>6.2f}% "
            f"{b['huffman_kraft']:>6.3f} {str(b['roundtrip_exact']):>6}"
        )
    print("\n=== Graveyard Diagnostics ===")
    for k, v in data["diagnostics"].items():
        print(f"  {k}: {v}")
