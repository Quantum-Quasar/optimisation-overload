"""Flajolet HyperLogLog (HLL) & HLL++ Harmonic-Mean Cardinality Estimation Simulator.

Compares:
  1. Exact 64-bit Hash Set — O(N) memory (8 bytes/item packed, ~72 bytes/item Python set)
  2. Arithmetic-Mean LogLog — vulnerable to extreme right-tail outlier variance
  3. Geometric-Mean LogLog (Durand-Flajolet 2003) — theoretical RSE ~ 1.30 / sqrt(m)
  4. HyperLogLog Harmonic Mean + HLL++ LinearCounting — theoretical RSE ~ 1.04 / sqrt(m),
     exact register-wise `max` mergeability, and O(m log log N) bytes (1.5 KB for m=2048).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


def splitmix64(keys: np.ndarray, seed: int = 0) -> np.ndarray:
    """Vectorized 64-bit SplitMix64 bijective hash (deterministic, uniform across uint64)."""
    with np.errstate(over="ignore"):
        z = (np.asarray(keys, dtype=np.uint64) ^ (np.uint64(seed) * np.uint64(0xD6E8FEB86659FD93))) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def exact_rho_64(w: np.ndarray, width: int) -> np.ndarray:
    """Exact 1-indexed position of the leftmost 1-bit in the lowest `width` bits of uint64 array `w`.

    Returns values in [1, width + 1] using exact branchless binary-search bit-shifts (zero float drift).
    """
    # Shift w left so the `width` bits sit at the MSB of uint64
    shift_top = np.uint64(64 - width)
    x = w << shift_top
    n = np.zeros(x.shape, dtype=np.uint8)
    is_zero = x == np.uint64(0)

    for bits, mask in (
        (32, np.uint64(0xFFFFFFFF00000000)),
        (16, np.uint64(0xFFFF000000000000)),
        (8, np.uint64(0xFF00000000000000)),
        (4, np.uint64(0xF000000000000000)),
        (2, np.uint64(0xC000000000000000)),
        (1, np.uint64(0x8000000000000000)),
    ):
        top_zero = (x & mask) == np.uint64(0)
        n += top_zero.astype(np.uint8) * np.uint8(bits)
        x = np.where(top_zero, x << np.uint64(bits), x)

    rho = n + np.uint8(1)
    return np.where(is_zero, np.uint8(width + 1), rho)


def hll_alpha(m: int) -> float:
    """Flajolet et al. (2007) bias-correction constant alpha_m."""
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1.0 + 1.079 / m)


class HyperLogLog:
    """Flajolet HyperLogLog + HLL++ small-range LinearCounting with exact `max` mergeability."""

    def __init__(self, precision: int = 11, seed: int = 0) -> None:
        if not (4 <= precision <= 16):
            raise ValueError(f"Precision p must be in [4, 16], got {precision}")
        self.p = precision
        self.m = 1 << precision
        self.seed = seed
        self.registers = np.zeros(self.m, dtype=np.uint8)

    @property
    def memory_bytes(self) -> float:
        """Packed 6-bit register storage: m * 6 / 8 bytes (e.g., 1,536 B = 1.5 KB for p=11)."""
        return (self.m * 6) / 8.0

    def add_batch(self, keys: np.ndarray) -> None:
        """Ingest a batch of uint64 item IDs into the HLL registers."""
        if len(keys) == 0:
            return
        h = splitmix64(keys, seed=self.seed)
        idx = (h >> np.uint64(64 - self.p)).astype(np.int64)
        w = h & np.uint64((1 << (64 - self.p)) - 1)
        rho = exact_rho_64(w, width=64 - self.p)
        np.maximum.at(self.registers, idx, rho)

    def merge(self, other: "HyperLogLog") -> "HyperLogLog":
        """Exact register-wise max merge (commutative, associative, idempotent monoid)."""
        if self.p != other.p or self.seed != other.seed:
            raise ValueError("Cannot merge HLL sketches with different precision or hash seed.")
        merged = HyperLogLog(precision=self.p, seed=self.seed)
        merged.registers = np.maximum(self.registers, other.registers)
        return merged

    def estimate_raw_harmonic(self) -> float:
        """Raw Flajolet harmonic-mean estimator without small-range LinearCounting."""
        inv_sum = float(np.sum(np.ldexp(1.0, -self.registers.astype(np.int32))))
        return hll_alpha(self.m) * (self.m * self.m) / inv_sum

    def estimate(self) -> float:
        """HLL++ estimator: harmonic mean + LinearCounting for small cardinalities (E <= 2.5 m)."""
        est = self.estimate_raw_harmonic()
        if est <= 2.5 * self.m:
            v_zeros = int(np.sum(self.registers == 0))
            if v_zeros > 0:
                return float(self.m * np.log(self.m / v_zeros))
        return est

    def estimate_geometric_loglog(self) -> float:
        """Durand-Flajolet (2003) geometric-mean LogLog estimator on the same registers."""
        # Bias constant alpha_loglog ~ 0.39701 for large m
        return 0.39701 * self.m * float(2.0 ** float(np.mean(self.registers)))

    def estimate_arithmetic_loglog(self) -> float:
        """Naive arithmetic-mean estimator on 2^M[j] (demonstrates catastrophic outlier variance)."""
        # E[2^M] is heavy-tailed; naive scale factor 0.5 * m * mean(2^M) explodes on single high-rho collisions
        vals = np.ldexp(1.0, self.registers.astype(np.int32))
        return 0.5 * self.m * float(np.mean(vals))


@dataclass(frozen=True)
class PrecisionRseRow:
    """Multi-trial RSE comparison across estimators for precision p (m = 2^p)."""

    p: int
    m: int
    mem_bytes: float
    theoretical_hll_rse: float
    hll_rse: float
    loglog_geom_rse: float
    loglog_arith_rse: float
    hll_mean_rel_bias: float


@dataclass(frozen=True)
class CardinalitySweepRow:
    """Single cardinality N comparison: Exact vs Raw HLL vs HLL++ (LinearCounting) & memory savings."""

    N: int
    hll_raw_est: float
    hll_pp_est: float
    raw_rel_err: float
    pp_rel_err: float
    exact_packed_bytes: int
    hll_bytes: float
    memory_compression_x: float


def run_precision_rse_benchmark(
    precisions: Tuple[int, ...] = (8, 10, 11, 12),
    n_distinct: int = 50_000,
    n_trials: int = 50,
    base_seed: int = 2026,
) -> List[PrecisionRseRow]:
    """Compare empirical RSE of HLL Harmonic Mean vs Geometric LogLog vs Arithmetic LogLog."""
    rows: List[PrecisionRseRow] = []
    for p in precisions:
        hll_errs = []
        geom_errs = []
        arith_errs = []
        for t in range(n_trials):
            keys = np.arange(n_distinct, dtype=np.uint64) + np.uint64(t * n_distinct)
            hll = HyperLogLog(precision=p, seed=base_seed + t + 1)
            hll.add_batch(keys)
            hll_errs.append((hll.estimate() - n_distinct) / n_distinct)
            geom_errs.append((hll.estimate_geometric_loglog() - n_distinct) / n_distinct)
            arith_errs.append((hll.estimate_arithmetic_loglog() - n_distinct) / n_distinct)
        m = 1 << p
        rows.append(
            PrecisionRseRow(
                p=p,
                m=m,
                mem_bytes=(m * 6) / 8.0,
                theoretical_hll_rse=1.04 / np.sqrt(m),
                hll_rse=float(np.sqrt(np.mean(np.square(hll_errs)))),
                loglog_geom_rse=float(np.sqrt(np.mean(np.square(geom_errs)))),
                loglog_arith_rse=float(np.sqrt(np.mean(np.square(arith_errs)))),
                hll_mean_rel_bias=float(np.mean(hll_errs)),
            )
        )
    return rows


def run_cardinality_sweep(
    cardinalities: Tuple[int, ...] = (100, 1_000, 10_000, 100_000, 500_000),
    precision: int = 11,
    seed: int = 42,
) -> List[CardinalitySweepRow]:
    """Evaluate Raw HLL vs HLL++ (LinearCounting) & memory collapse across N = 100..500,000."""
    rows: List[CardinalitySweepRow] = []
    for N in cardinalities:
        keys = np.arange(N, dtype=np.uint64)
        hll = HyperLogLog(precision=precision, seed=seed)
        hll.add_batch(keys)
        raw_est = hll.estimate_raw_harmonic()
        pp_est = hll.estimate()
        exact_bytes = N * 8  # packed 64-bit element IDs
        rows.append(
            CardinalitySweepRow(
                N=N,
                hll_raw_est=raw_est,
                hll_pp_est=pp_est,
                raw_rel_err=abs(raw_est - N) / N,
                pp_rel_err=abs(pp_est - N) / N,
                exact_packed_bytes=exact_bytes,
                hll_bytes=hll.memory_bytes,
                memory_compression_x=exact_bytes / hll.memory_bytes,
            )
        )
    return rows


def verify_distributed_shard_mergeability(
    n_shards: int = 8,
    unique_per_shard: int = 10_000,
    shared_overlap: int = 20_000,
    precision: int = 11,
    seed: int = 777,
) -> Dict[str, float]:
    """Verify exact register-wise mergeability across 8 distributed shards with heavy duplicate overlap."""
    shared = np.arange(shared_overlap, dtype=np.uint64)
    shards: List[np.ndarray] = []
    sketches: List[HyperLogLog] = []
    offset = shared_overlap
    for s in range(n_shards):
        uniq = np.arange(offset, offset + unique_per_shard, dtype=np.uint64)
        offset += unique_per_shard
        # Mix shared duplicates (present in every shard) + shard-local uniques + intra-shard duplicates
        shard_stream = np.concatenate([shared, uniq, uniq[:2000]])
        shards.append(shard_stream)
        sk = HyperLogLog(precision=precision, seed=seed)
        sk.add_batch(shard_stream)
        sketches.append(sk)

    # Merge shards in forward order and reverse order
    merged_fwd = sketches[0]
    for sk in sketches[1:]:
        merged_fwd = merged_fwd.merge(sk)

    merged_rev = sketches[-1]
    for sk in reversed(sketches[:-1]):
        merged_rev = merged_rev.merge(sk)

    # Ground-truth single-stream HLL on union
    all_stream = np.concatenate(shards)
    single = HyperLogLog(precision=precision, seed=seed)
    single.add_batch(all_stream)

    exact_card = int(len(np.unique(all_stream)))
    max_reg_diff_single = int(np.max(np.abs(merged_fwd.registers.astype(np.int32) - single.registers.astype(np.int32))))
    max_reg_diff_order = int(np.max(np.abs(merged_fwd.registers.astype(np.int32) - merged_rev.registers.astype(np.int32))))
    est = merged_fwd.estimate()
    return {
        "exact_cardinality": float(exact_card),
        "merged_estimate": est,
        "rel_error": abs(est - exact_card) / exact_card,
        "max_reg_diff_vs_single": float(max_reg_diff_single),
        "max_reg_diff_fwd_vs_rev": float(max_reg_diff_order),
        "naive_sum_of_shards": float(sum(sk.estimate() for sk in sketches)),
    }


def main() -> None:
    print("=== HyperLogLog Harmonic Mean vs LogLog RSE Benchmark (N=50,000, 50 trials) ===\n")
    rse_rows = run_precision_rse_benchmark()
    header = (
        f"{'p':>2} | {'m':>5} | {'Mem (B)':>7} | {'1.04/√m':>8} | "
        f"{'HLL RSE':>8} | {'GeomLog':>8} | {'ArithLog RSE':>12}"
    )
    print(header)
    print("-" * len(header))
    for r in rse_rows:
        print(
            f"{r.p:2d} | {r.m:5d} | {r.mem_bytes:7.0f} | {r.theoretical_hll_rse*100:7.2f}% | "
            f"{r.hll_rse*100:7.2f}% | {r.loglog_geom_rse*100:7.2f}% | {r.loglog_arith_rse*100:11.1f}%"
        )

    print("\n=== Cardinality Sweep & Memory Collapse (p=11, m=2048, 1.5 KB HLL++) ===")
    for cr in run_cardinality_sweep():
        print(
            f"  N={cr.N:7d}: Raw HLL={cr.hll_raw_est:9.1f} ({cr.raw_rel_err*100:5.2f}%) | "
            f"HLL++={cr.hll_pp_est:9.1f} ({cr.pp_rel_err*100:5.2f}%) | "
            f"Mem={cr.memory_compression_x:8.1f}x smaller"
        )
    # Analytical 10^9 scale projection
    mem_1b_x = (1_000_000_000 * 8) / 1536.0
    print(f"  N=10^9 (8 GB packed uint64): HLL++ = 1.5 KB -> {mem_1b_x:,.0f}x memory collapse!")

    print("\n=== Distributed 8-Shard Mergeability Verification (with 20K shared duplicates) ===")
    dm = verify_distributed_shard_mergeability()
    print(
        f"  Exact union={int(dm['exact_cardinality'])}, Merged HLL={dm['merged_estimate']:.1f} "
        f"(rel_err={dm['rel_error']*100:.2f}%), reg_diff_vs_single={int(dm['max_reg_diff_vs_single'])}, "
        f"reg_diff_fwd_vs_rev={int(dm['max_reg_diff_fwd_vs_rev'])}, "
        f"naive_sum_of_shards={dm['naive_sum_of_shards']:.1f} (double-counted!)"
    )


if __name__ == "__main__":
    main()
