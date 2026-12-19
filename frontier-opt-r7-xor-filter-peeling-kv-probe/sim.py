#!/usr/bin/env python3
"""
Graf-Lemire Xor Filters (3-Hypergraph Peeling Construction) vs Standard Bloom Filters
for static/frozen KV-prefix and RAG chunk membership probing.

Implements:
  - SplitMix64 deterministic 64-bit mixing (fast, avalanche-complete).
  - XorFilter (Xor8 and Xor16) with 3-block disjoint partitioning, O(n) 3-hypergraph
    peeling queue, and reverse XOR assignment.
  - OptimalBloomFilter with m = ceil(n * k / ln(2)) bits (~1.4427 * k * n) and k probes.
  - Benchmark suite verifying:
      * 0% false negatives across all inserted KV-prefix / RAG keys
      * Empirical FPR < 2^{-8} (Xor8) and < 2^{-16} (Xor16)
      * ~14.7% lower memory footprint (1.23*k vs 1.44*k bits/key)
      * Strictly 3 memory accesses vs k=8 / k=16 Bloom probes
      * Peeling failure below the 3-hypergraph orientability threshold (~1.222)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np

MASK64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    """Deterministic 64-bit SplitMix64 mixer."""
    z = (x + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def splitmix64_vec(arr: np.ndarray, seed: int) -> np.ndarray:
    """Vectorized SplitMix64 over a uint64 NumPy array."""
    with np.errstate(over="ignore"):
        z = arr + np.uint64((seed + 0x9E3779B97F4A7C15) & MASK64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


class PeelingFailureError(RuntimeError):
    """Raised when the 3-hypergraph cannot be peeled (non-empty 2-core)."""


class XorFilter:
    """
    Graf-Lemire Xor8 / Xor16 Filter using 3-block disjoint 3-hypergraph peeling.
    """

    def __init__(
        self,
        keys: np.ndarray,
        fingerprint_bits: int = 8,
        load_factor: float = 1.23,
        additive_margin: int = 32,
        max_retries: int = 16,
        base_seed: int = 0x243F6A8885A308D3,
    ) -> None:
        if fingerprint_bits not in (8, 16):
            raise ValueError("fingerprint_bits must be 8 or 16")
        self.fingerprint_bits = fingerprint_bits
        self.fp_mask = np.uint64((1 << fingerprint_bits) - 1)
        self.dtype = np.uint8 if fingerprint_bits == 8 else np.uint16
        self.n = int(len(keys))
        if self.n == 0:
            raise ValueError("keys must be non-empty")

        # Total array capacity c = floor(load_factor * n) + additive_margin,
        # rounded up to a multiple of 3 for 3 disjoint blocks.
        raw_cap = int(math.floor(load_factor * self.n)) + additive_margin
        self.block_len = max(1, (raw_cap + 2) // 3)
        self.capacity = 3 * self.block_len
        self.seed = base_seed
        self.retries_used = 0
        self.fingerprints = np.zeros(self.capacity, dtype=self.dtype)

        keys_u64 = np.asarray(keys, dtype=np.uint64)
        self._build(keys_u64, max_retries=max_retries, base_seed=base_seed)

    def _hash_slots_and_fp(
        self, keys_u64: np.ndarray, seed: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute (h0, h1, h2, fp) in 3 disjoint blocks of size block_len."""
        h = splitmix64_vec(keys_u64, seed)
        b = np.uint64(self.block_len)
        # Extract independent 21-bit / 20-bit slices for fast modulo mapping
        r0 = (h & np.uint64(0x1FFFFF)) % b
        r1 = ((h >> np.uint64(21)) & np.uint64(0x1FFFFF)) % b
        r2 = ((h >> np.uint64(42)) & np.uint64(0x1FFFFF)) % b
        h0 = r0.astype(np.int64)
        h1 = (r1 + b).astype(np.int64)
        h2 = (r2 + np.uint64(2) * b).astype(np.int64)
        # Mix again with a distinct domain constant for independent fingerprint
        fp_hash = splitmix64_vec(h, seed ^ 0xA5A5A5A55A5A5A5A)
        fp = (fp_hash & self.fp_mask).astype(self.dtype)
        return h0, h1, h2, fp

    def _build(self, keys_u64: np.ndarray, max_retries: int, base_seed: int) -> None:
        n = self.n
        cap = self.capacity

        for attempt in range(max_retries):
            seed = splitmix64((base_seed + attempt * 0x9E3779B97F4A7C15) & MASK64)
            h0, h1, h2, fp = self._hash_slots_and_fp(keys_u64, seed)

            # Build incidence XOR-sum and degree tables for O(n) peeling
            # (XOR-trick: t2count[v] = degree, t2hash[v] = XOR of incident key indices)
            t2count = [0] * cap
            t2idx = [0] * cap
            h0_l = h0.tolist()
            h1_l = h1.tolist()
            h2_l = h2.tolist()

            for i in range(n):
                a = h0_l[i]
                b = h1_l[i]
                c = h2_l[i]
                t2count[a] += 1
                t2idx[a] ^= i
                t2count[b] += 1
                t2idx[b] ^= i
                t2count[c] += 1
                t2idx[c] ^= i

            # Peeling queue of degree-1 vertices
            q = [v for v in range(cap) if t2count[v] == 1]
            q_head = 0
            stack_key = [0] * n
            stack_slot = [0] * n
            stack_pos = 0

            while q_head < len(q):
                v = q[q_head]
                q_head += 1
                if t2count[v] != 1:
                    continue
                key_idx = t2idx[v]
                stack_key[stack_pos] = key_idx
                stack_slot[stack_pos] = v
                stack_pos += 1

                a = h0_l[key_idx]
                b = h1_l[key_idx]
                c = h2_l[key_idx]

                t2count[a] -= 1
                t2idx[a] ^= key_idx
                if t2count[a] == 1:
                    q.append(a)

                t2count[b] -= 1
                t2idx[b] ^= key_idx
                if t2count[b] == 1:
                    q.append(b)

                t2count[c] -= 1
                t2idx[c] ^= key_idx
                if t2count[c] == 1:
                    q.append(c)

            if stack_pos == n:
                # Reverse assignment pass: B[slot] = fp(key) ^ B[h0] ^ B[h1] ^ B[h2]
                # (since B[slot] starts at 0, XORing all 3 slots leaves only the other 2!)
                table = [0] * cap
                fp_l = fp.tolist()
                for pos in range(n - 1, -1, -1):
                    k_idx = stack_key[pos]
                    slot = stack_slot[pos]
                    a = h0_l[k_idx]
                    b = h1_l[k_idx]
                    c = h2_l[k_idx]
                    table[slot] = fp_l[k_idx] ^ table[a] ^ table[b] ^ table[c]

                self.fingerprints = np.asarray(table, dtype=self.dtype)
                self.seed = seed
                self.retries_used = attempt
                return

        raise PeelingFailureError(
            f"3-hypergraph peeling failed after {max_retries} seeds "
            f"(n={n}, cap={cap}, load_factor={cap / n:.3f})"
        )

    def contains_batch(self, keys: np.ndarray) -> np.ndarray:
        """Vectorized membership query — always exactly 3 table reads per key."""
        keys_u64 = np.asarray(keys, dtype=np.uint64)
        h0, h1, h2, fp = self._hash_slots_and_fp(keys_u64, self.seed)
        probe = self.fingerprints[h0] ^ self.fingerprints[h1] ^ self.fingerprints[h2]
        return probe == fp

    @property
    def total_bits(self) -> int:
        return self.capacity * self.fingerprint_bits

    @property
    def bits_per_key(self) -> float:
        return self.total_bits / self.n

    @property
    def memory_accesses_per_query(self) -> int:
        return 3


class OptimalBloomFilter:
    """
    Standard optimal Bloom Filter sized for target FPR = 2^{-target_bits}:
      m = ceil(n * target_bits / ln(2)) ≈ 1.4427 * target_bits * n
      k = round((m / n) * ln(2)) = target_bits hash functions
    """

    def __init__(
        self,
        keys: np.ndarray,
        target_bits: int = 8,
        seed: int = 0x13198A2E03707344,
    ) -> None:
        self.n = int(len(keys))
        self.target_bits = target_bits
        self.m = int(math.ceil(self.n * target_bits / math.log(2.0)))
        self.k = max(1, int(round((self.m / self.n) * math.log(2.0))))
        self.seed = seed
        self.bits = np.zeros(self.m, dtype=np.bool_)

        keys_u64 = np.asarray(keys, dtype=np.uint64)
        h1 = splitmix64_vec(keys_u64, seed)
        h2 = splitmix64_vec(h1, seed ^ 0x5555555555555555) | np.uint64(1)
        m_u64 = np.uint64(self.m)
        with np.errstate(over="ignore"):
            for j in range(self.k):
                idx = ((h1 + np.uint64(j) * h2) % m_u64).astype(np.int64)
                self.bits[idx] = True

    def contains_batch(self, keys: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Returns (membership_bool_array, avg_memory_accesses_per_query) using
        short-circuit evaluation on the first 0-bit (exact cache-line access model).
        """
        keys_u64 = np.asarray(keys, dtype=np.uint64)
        q_len = len(keys_u64)
        h1 = splitmix64_vec(keys_u64, self.seed)
        h2 = splitmix64_vec(h1, self.seed ^ 0x5555555555555555) | np.uint64(1)
        m_u64 = np.uint64(self.m)

        active = np.ones(q_len, dtype=np.bool_)
        total_probes = 0
        with np.errstate(over="ignore"):
            for j in range(self.k):
                active_idx = np.nonzero(active)[0]
                if len(active_idx) == 0:
                    break
                total_probes += len(active_idx)
                pos = (
                    (h1[active_idx] + np.uint64(j) * h2[active_idx]) % m_u64
                ).astype(np.int64)
                active[active_idx] = self.bits[pos]

        return active, total_probes / max(1, q_len)

    @property
    def total_bits(self) -> int:
        return self.m

    @property
    def bits_per_key(self) -> float:
        return self.m / self.n


@dataclass
class BenchmarkRow:
    variant: str
    n_keys: int
    xor_bits_per_key: float
    bloom_bits_per_key: float
    memory_savings_pct: float
    xor_fn_rate: float
    bloom_fn_rate: float
    xor_fpr: float
    bloom_fpr: float
    theoretical_fpr: float
    xor_probes_pos: int
    bloom_probes_pos: int
    bloom_probes_neg_avg: float
    xor_build_ms: float
    xor_query_ns: float
    bloom_query_ns: float


def run_benchmark(
    n_keys: int = 50_000,
    n_neg_queries_8: int = 200_000,
    n_neg_queries_16: int = 500_000,
) -> Tuple[List[BenchmarkRow], bool]:
    """Run deterministic KV-prefix / RAG membership benchmark for Xor8 and Xor16."""
    # Deterministic unique 64-bit KV-prefix / RAG chunk hashes
    pos_keys = np.arange(1, n_keys + 1, dtype=np.uint64)
    neg_keys_8 = np.arange(10_000_000, 10_000_000 + n_neg_queries_8, dtype=np.uint64)
    neg_keys_16 = np.arange(20_000_000, 20_000_000 + n_neg_queries_16, dtype=np.uint64)

    rows: List[BenchmarkRow] = []
    for bits, neg_keys in ((8, neg_keys_8), (16, neg_keys_16)):
        t0 = time.perf_counter()
        xf = XorFilter(pos_keys, fingerprint_bits=bits)
        xor_build_ms = (time.perf_counter() - t0) * 1e3

        bf = OptimalBloomFilter(pos_keys, target_bits=bits)

        # Positive queries (false negatives check)
        t0 = time.perf_counter()
        xor_pos = xf.contains_batch(pos_keys)
        xor_q_ns = ((time.perf_counter() - t0) * 1e9) / len(pos_keys)

        t0 = time.perf_counter()
        bloom_pos, bloom_pos_probes = bf.contains_batch(pos_keys)
        bloom_q_ns = ((time.perf_counter() - t0) * 1e9) / len(pos_keys)

        xor_fn = 1.0 - float(np.mean(xor_pos))
        bloom_fn = 1.0 - float(np.mean(bloom_pos))

        # Negative queries (false positives check)
        xor_neg = xf.contains_batch(neg_keys)
        bloom_neg, bloom_neg_probes = bf.contains_batch(neg_keys)

        xor_fpr = float(np.mean(xor_neg))
        bloom_fpr = float(np.mean(bloom_neg))
        theo_fpr = 2.0 ** (-bits)

        savings_pct = (1.0 - xf.bits_per_key / bf.bits_per_key) * 100.0

        rows.append(
            BenchmarkRow(
                variant=f"Xor{bits} vs Bloom-{bits}",
                n_keys=n_keys,
                xor_bits_per_key=xf.bits_per_key,
                bloom_bits_per_key=bf.bits_per_key,
                memory_savings_pct=savings_pct,
                xor_fn_rate=xor_fn,
                bloom_fn_rate=bloom_fn,
                xor_fpr=xor_fpr,
                bloom_fpr=bloom_fpr,
                theoretical_fpr=theo_fpr,
                xor_probes_pos=xf.memory_accesses_per_query,
                bloom_probes_pos=int(round(bloom_pos_probes)),
                bloom_probes_neg_avg=bloom_neg_probes,
                xor_build_ms=xor_build_ms,
                xor_query_ns=xor_q_ns,
                bloom_query_ns=bloom_q_ns,
            )
        )

    # Probe sub-threshold peeling failure (load_factor = 1.10 < 1.222 orientability cliff)
    peeling_failed_below_threshold = False
    try:
        XorFilter(
            pos_keys[:5000],
            fingerprint_bits=8,
            load_factor=1.10,
            additive_margin=0,
            max_retries=3,
        )
    except PeelingFailureError:
        peeling_failed_below_threshold = True

    return rows, peeling_failed_below_threshold


def main() -> None:
    rows, sub_thresh_failed = run_benchmark()
    print(
        f"{'Variant':<18} {'Xor b/k':>8} {'Blm b/k':>8} {'MemSave':>8} "
        f"{'XorFN':>7} {'XorFPR':>10} {'BlmFPR':>10} {'2^-k':>10} "
        f"{'XorPrb':>6} {'BlmPrb+':>7} {'BuildMs':>8}"
    )
    print("-" * 110)
    for r in rows:
        print(
            f"{r.variant:<18} {r.xor_bits_per_key:>8.3f} {r.bloom_bits_per_key:>8.3f} "
            f"{r.memory_savings_pct:>7.2f}% {r.xor_fn_rate:>7.4f} "
            f"{r.xor_fpr:>10.6f} {r.bloom_fpr:>10.6f} {r.theoretical_fpr:>10.6f} "
            f"{r.xor_probes_pos:>6d} {r.bloom_probes_pos:>7d} {r.xor_build_ms:>8.1f}"
        )
    print(f"\nSub-threshold peeling failure cleanly detected (c/n=1.10 < 1.222): {sub_thresh_failed}")


if __name__ == "__main__":
    main()
