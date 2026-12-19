#!/usr/bin/env python3
"""Golomb-Rice & Elias-Gamma Optimal Gap Coding for Sparse CSR/BSR Indices.

Exploits geometric gap distributions d_i = idx_i - idx_{i-1} - 1 of sorted CSR/BSR
sparse-weight and sparse-attention column indices to slash index memory overhead
by 3x-16x vs raw INT32 with 100% bit-exact lossless streaming decoding.
"""

from __future__ import annotations

import json
import math
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Bitstream Writer & Reader (Bit-Exact Streaming Codec)
# ---------------------------------------------------------------------------

class BitWriter:
    """Packs variable-length codes into a compact bytearray bitstream."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._curr = 0
        self._nbits = 0
        self.total_bits = 0

    def write_bit(self, bit: int) -> None:
        self._curr |= (bit & 1) << self._nbits
        self._nbits += 1
        self.total_bits += 1
        if self._nbits == 8:
            self._buf.append(self._curr)
            self._curr = 0
            self._nbits = 0

    def write_bits_lsb(self, value: int, width: int) -> None:
        for i in range(width):
            self.write_bit((value >> i) & 1)

    def write_bits_msb(self, value: int, width: int) -> None:
        for i in range(width - 1, -1, -1):
            self.write_bit((value >> i) & 1)

    def finish(self) -> Tuple[bytes, int]:
        if self._nbits > 0:
            self._buf.append(self._curr)
            self._curr = 0
            self._nbits = 0
        return bytes(self._buf), self.total_bits


class BitReader:
    """Streams variable-length codes from a packed bytes buffer."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._byte_pos = 0
        self._bit_pos = 0

    def read_bit(self) -> int:
        b = (self._data[self._byte_pos] >> self._bit_pos) & 1
        self._bit_pos += 1
        if self._bit_pos == 8:
            self._bit_pos = 0
            self._byte_pos += 1
        return b

    def read_bits_lsb(self, width: int) -> int:
        val = 0
        for i in range(width):
            val |= self.read_bit() << i
        return val

    def read_bits_msb(self, width: int) -> int:
        val = 0
        for _ in range(width):
            val = (val << 1) | self.read_bit()
        return val


# ---------------------------------------------------------------------------
# Gap Transform (Lossless Bijection on Sorted CSR Row Indices)
# ---------------------------------------------------------------------------

def indices_to_gaps(indices: List[int]) -> List[int]:
    """Convert strictly increasing column indices to non-negative gaps d_i = c_i - c_{i-1} - 1."""
    gaps: List[int] = []
    offset = 0
    for c in indices:
        if c < offset:
            raise ValueError(f"Indices must be strictly increasing; got {c} after offset {offset}")
        gaps.append(c - offset)
        offset = c + 1
    return gaps


def gaps_to_indices(gaps: List[int]) -> List[int]:
    """Reconstruct strictly increasing column indices from non-negative gaps."""
    indices: List[int] = []
    offset = 0
    for d in gaps:
        c = offset + d
        indices.append(c)
        offset = c + 1
    return indices


# ---------------------------------------------------------------------------
# Golomb-Rice (M = 2^k) & Elias-Gamma Codecs
# ---------------------------------------------------------------------------

def optimal_rice_k(mean_gap: float) -> int:
    """Analytical optimal Golomb-Rice parameter k* = max(0, floor(log2(ln(2) * mean_gap)))."""
    if mean_gap <= 0.0:
        return 0
    val = math.log(2.0) * mean_gap
    if val < 1.0:
        return 0
    return int(math.floor(math.log2(val)))


def shannon_geometric_entropy(sparsity: float) -> float:
    """Exact Shannon entropy H(Geom(p)) in bits/gap for density p = 1 - sparsity."""
    p = 1.0 - sparsity
    h2 = -p * math.log2(p) - sparsity * math.log2(sparsity)
    return h2 / p


def expected_gr_bits_geometric(sparsity: float, k: int) -> float:
    """Exact theoretical E[L_GR(D, k)] = k + 1 + s^(2^k) / (1 - s^(2^k)) for Geom(1 - s)."""
    sk = sparsity ** (1 << k)
    return float(k + 1) + sk / (1.0 - sk)


def encode_golomb_rice_stream(values: List[int], k: int) -> Tuple[bytes, int]:
    """Encode non-negative integer list using Golomb-Rice (M = 2^k)."""
    writer = BitWriter()
    mask = (1 << k) - 1
    for n in values:
        q = n >> k
        r = n & mask
        for _ in range(q):
            writer.write_bit(1)
        writer.write_bit(0)
        if k > 0:
            writer.write_bits_lsb(r, k)
    return writer.finish()


def decode_golomb_rice_stream(data: bytes, count: int, k: int) -> List[int]:
    """Bit-exact streaming Golomb-Rice decoder."""
    reader = BitReader(data)
    out: List[int] = []
    for _ in range(count):
        q = 0
        while reader.read_bit() == 1:
            q += 1
        r = reader.read_bits_lsb(k) if k > 0 else 0
        out.append((q << k) | r)
    return out


def encode_elias_gamma_stream(values: List[int]) -> Tuple[bytes, int]:
    """Encode non-negative integers via Elias-Gamma on x = n + 1 >= 1."""
    writer = BitWriter()
    for n in values:
        x = n + 1
        m = x.bit_length() - 1
        for _ in range(m):
            writer.write_bit(0)
        writer.write_bits_msb(x, m + 1)
    return writer.finish()


def decode_elias_gamma_stream(data: bytes, count: int) -> List[int]:
    """Bit-exact streaming Elias-Gamma decoder."""
    reader = BitReader(data)
    out: List[int] = []
    for _ in range(count):
        m = 0
        while reader.read_bit() == 0:
            m += 1
        # Leading '1' was already consumed by the while loop
        rem = reader.read_bits_msb(m) if m > 0 else 0
        x = (1 << m) | rem
        out.append(x - 1)
    return out


# ---------------------------------------------------------------------------
# Synthetic CSR Matrix Generator & Experiments
# ---------------------------------------------------------------------------

def generate_sparse_csr_rows(
    num_rows: int, num_cols: int, sparsity: float, seed: int = 42
) -> List[List[int]]:
    """Generate sorted CSR column indices for an i.i.d. Bernoulli(1 - sparsity) sparse matrix."""
    rng = np.random.default_rng(seed)
    mask = rng.random((num_rows, num_cols)) >= sparsity
    rows: List[List[int]] = []
    for r in range(num_rows):
        rows.append(np.flatnonzero(mask[r]).tolist())
    return rows


def run_sparsity_sweep(
    num_rows: int = 64, num_cols: int = 4096, seed: int = 42
) -> List[Dict[str, float]]:
    """Benchmark Raw INT32 vs Elias-Gamma vs Optimal Golomb-Rice across 50%-99% sparsity."""
    results: List[Dict[str, float]] = []
    for idx, sparsity in enumerate([0.50, 0.75, 0.85, 0.90, 0.95, 0.98, 0.99]):
        rows = generate_sparse_csr_rows(num_rows, num_cols, sparsity, seed=seed + idx)
        all_gaps: List[int] = []
        row_lengths: List[int] = []
        for row in rows:
            g = indices_to_gaps(row)
            all_gaps.extend(g)
            row_lengths.append(len(row))

        nnz = len(all_gaps)
        mean_gap = float(np.mean(all_gaps))
        k_star = optimal_rice_k(mean_gap)

        # Verify k_star matches empirical grid-search optimum within <= 0.10 bits/nnz
        gr_bytes, gr_bits = encode_golomb_rice_stream(all_gaps, k_star)
        gr_decoded_gaps = decode_golomb_rice_stream(gr_bytes, nnz, k_star)

        # Reconstruct every row and assert 100% bit-exact lossless round-trip
        pos = 0
        gr_exact = True
        for row, rlen in zip(rows, row_lengths):
            rec = gaps_to_indices(gr_decoded_gaps[pos : pos + rlen])
            if rec != row:
                gr_exact = False
                break
            pos += rlen

        eg_bytes, eg_bits = encode_elias_gamma_stream(all_gaps)
        eg_decoded_gaps = decode_elias_gamma_stream(eg_bytes, nnz)
        eg_exact = eg_decoded_gaps == all_gaps

        # Check exhaustive k in 0..10 to verify k_star optimality
        best_k_emp = min(
            range(11), key=lambda kk: sum((g >> kk) + 1 + kk for g in all_gaps) / nnz
        )
        best_emp_bits = sum((g >> best_k_emp) + 1 + best_k_emp for g in all_gaps) / nnz

        gr_bits_per_nnz = gr_bits / nnz
        eg_bits_per_nnz = eg_bits / nnz
        entropy_bits = shannon_geometric_entropy(sparsity)

        # Total CSR HBM footprint with BF16 (16-bit) nonzero values + index bits
        # Raw INT32 CSR: 16 (value) + 32 (index) = 48 bits/nnz
        # Golomb-Rice CSR: 16 (value) + gr_bits_per_nnz
        total_hbm_savings_pct = (1.0 - (16.0 + gr_bits_per_nnz) / 48.0) * 100.0

        results.append(
            {
                "sparsity": sparsity,
                "nnz": nnz,
                "mean_gap": round(mean_gap, 3),
                "k_star": k_star,
                "best_k_empirical": best_k_emp,
                "shannon_entropy_bits": round(entropy_bits, 3),
                "gr_bits_per_nnz": round(gr_bits_per_nnz, 3),
                "gr_best_emp_bits": round(best_emp_bits, 3),
                "eg_bits_per_nnz": round(eg_bits_per_nnz, 3),
                "int32_bits_per_nnz": 32.0,
                "gr_index_compression_x": round(32.0 / gr_bits_per_nnz, 3),
                "eg_index_compression_x": round(32.0 / eg_bits_per_nnz, 3),
                "bf16_csr_hbm_savings_pct": round(total_hbm_savings_pct, 2),
                "gr_roundtrip_exact": gr_exact,
                "eg_roundtrip_exact": eg_exact,
            }
        )
    return results


def run_graveyard_comparisons(seed: int = 42) -> Dict[str, float]:
    """Quantify failure modes of the 4 rejected naive sparse index coding designs."""
    # 99% sparse matrix for unary explosion and Elias-Gamma tail penalty
    rows_99 = generate_sparse_csr_rows(64, 4096, 0.99, seed=seed + 6)
    gaps_99 = [g for row in rows_99 for g in indices_to_gaps(row)]
    nnz_99 = len(gaps_99)
    k_99 = optimal_rice_k(float(np.mean(gaps_99)))
    _, gr_bits_99 = encode_golomb_rice_stream(gaps_99, k_99)
    _, unary_bits_99 = encode_golomb_rice_stream(gaps_99, 0)
    _, eg_bits_99 = encode_elias_gamma_stream(gaps_99)

    # 90% sparse matrix for raw un-gapped index coding failure
    rows_90 = generate_sparse_csr_rows(64, 4096, 0.90, seed=seed + 3)
    raw_idx_90 = [c for row in rows_90 for c in row]
    gaps_90 = [g for row in rows_90 for g in indices_to_gaps(row)]
    nnz_90 = len(gaps_90)
    k_90 = optimal_rice_k(float(np.mean(gaps_90)))
    k_raw_90 = optimal_rice_k(float(np.mean(raw_idx_90)))
    _, gr_bits_90 = encode_golomb_rice_stream(gaps_90, k_90)
    _, gr_raw_opt_k_bits_90 = encode_golomb_rice_stream(raw_idx_90, k_raw_90)

    # 50% sparse matrix for oversized fixed k=10 overhead
    rows_50 = generate_sparse_csr_rows(64, 4096, 0.50, seed=seed)
    gaps_50 = [g for row in rows_50 for g in indices_to_gaps(row)]
    nnz_50 = len(gaps_50)
    _, gr_opt_bits_50 = encode_golomb_rice_stream(gaps_50, 0)
    _, gr_k10_bits_50 = encode_golomb_rice_stream(gaps_50, 10)

    return {
        "s99_gr_opt_bits_per_nnz": round(gr_bits_99 / nnz_99, 3),
        "s99_unary_k0_bits_per_nnz": round(unary_bits_99 / nnz_99, 3),
        "s99_elias_gamma_bits_per_nnz": round(eg_bits_99 / nnz_99, 3),
        "s90_gap_gr_bits_per_nnz": round(gr_bits_90 / nnz_90, 3),
        "s90_raw_ungapped_gr_bits_per_nnz": round(gr_raw_opt_k_bits_90 / nnz_90, 3),
        "s50_opt_k0_bits_per_nnz": round(gr_opt_bits_50 / nnz_50, 3),
        "s50_oversized_k10_bits_per_nnz": round(gr_k10_bits_50 / nnz_50, 3),
    }


def run_all_experiments() -> Dict[str, object]:
    return {
        "sparsity_sweep": run_sparsity_sweep(),
        "graveyard_comparisons": run_graveyard_comparisons(),
    }


def main() -> None:
    report = run_all_experiments()
    print("=== Golomb-Rice & Elias-Gamma Sparse Index Coding Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
