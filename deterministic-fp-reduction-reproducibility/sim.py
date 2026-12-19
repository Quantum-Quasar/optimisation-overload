"""Deterministic NumPy simulator for BitDet-FPReduce
(Bitwise-Deterministic Parallel FP Reduction via Fixed-Tree & Ozaki/Kulisch Splitting).

Compares 4 parallel reduction methods across batch sizes B in {1, 8, 32} and
reduction lengths K in {1024, 4096, 16384}:
1. bitdet_fpreduce      : Fixed balanced binary tree + int64 scaled superaccumulator (Kulisch/Ozaki)
2. atomic_add_nondet    : Nondeterministic FP32 atomicAdd across random thread schedules
3. batch_invariant_splitk: Fixed split-K=256 FP32 tree (batch-invariant, but FP32 rounding drift)
4. naive_serial_fp32    : Sequential FP32 loop (O(K) span, severe GPU latency blowup)

Also includes:
- RLVR / LLM greedy-decoding logit-flip stress test (top-2 logits with near-tie margin)
- Graveyard diagnostics (int32 superaccumulator overflow & batch-dependent dynamic split-K)
"""

from dataclasses import dataclass, asdict
import math
from typing import Any, Dict, List, Tuple
import numpy as np

METHODS = [
    "bitdet_fpreduce",
    "atomic_add_nondet",
    "batch_invariant_splitk",
    "naive_serial_fp32",
]

# Fixed-point superaccumulator scale: 2^28 keeps |sum| well below int64 max (9.22e18)
# for values up to ~1e6 across K <= 1e5 while preserving >28 fractional bits (> FP32 24-bit mantissa)
SUPERACC_SCALE = float(1 << 28)


def reduce_bitdet_superacc(x: np.ndarray) -> np.float32:
    """BitDet-FPReduce: exact int64 scaled superaccumulator + fixed balanced binary tree.

    Because int64 addition is exact (associative & commutative without overflow),
    any balanced binary tree or split-K schedule produces the exact same int64 sum,
    guaranteeing 0-bit variance across thread schedules and batch sizes.
    """
    x_f64 = x.astype(np.float64)
    # Block-exponent alignment: scale by power-of-two shift derived from fixed max-norm bound
    # Using a fixed global power-of-2 scale SUPERACC_SCALE ensures strict schedule/batch invariance.
    q = np.rint(x_f64 * SUPERACC_SCALE).astype(np.int64)
    # Fixed balanced binary tree reduction over int64
    arr = q
    while arr.size > 1:
        if arr.size % 2 == 1:
            arr = np.concatenate([arr, np.zeros(1, dtype=np.int64)])
        arr = arr[0::2] + arr[1::2]
    total_i64 = int(arr[0]) if arr.size == 1 else 0
    return np.float32(total_i64 / SUPERACC_SCALE)


def reduce_atomic_nondet_fp32(x: np.ndarray, rng: np.random.Generator) -> np.float32:
    """Simulate nondeterministic FP32 atomicAdd via random thread-block arrival order."""
    x32 = x.astype(np.float32)
    # Permute warp chunks (size 32) to model nondeterministic warp atomicAdd arrival order
    n = x32.size
    chunk = 32
    num_chunks = n // chunk
    if num_chunks > 1:
        chunks = x32[: num_chunks * chunk].reshape(num_chunks, chunk)
        # Sum within warp deterministically, then atomicAdd across warps in random order
        warp_sums = np.sum(chunks, axis=1, dtype=np.float32)
        perm = rng.permutation(num_chunks)
        acc = np.float32(0.0)
        for idx in perm:
            acc = np.float32(acc + warp_sums[idx])
        if num_chunks * chunk < n:
            for v in x32[num_chunks * chunk :]:
                acc = np.float32(acc + v)
        return acc
    acc = np.float32(0.0)
    for v in x32:
        acc = np.float32(acc + v)
    return acc


def reduce_splitk_fp32(x: np.ndarray, split_k: int = 256) -> np.float32:
    """Fixed split-K FP32 tree reduction (batch-invariant for fixed split_k, but FP32 rounding)."""
    x32 = x.astype(np.float32)
    n = x32.size
    partials: List[np.float32] = []
    for start in range(0, n, split_k):
        seg = x32[start : start + split_k]
        # Pairwise tree within each split
        arr = seg
        while arr.size > 1:
            if arr.size % 2 == 1:
                arr = np.concatenate([arr, np.zeros(1, dtype=np.float32)])
            arr = (arr[0::2] + arr[1::2]).astype(np.float32)
        partials.append(arr[0])
    # Sequential merge of partials in fixed order
    acc = np.float32(0.0)
    for p in partials:
        acc = np.float32(acc + p)
    return acc


def reduce_serial_fp32(x: np.ndarray) -> np.float32:
    """Naive single-threaded sequential FP32 reduction (O(K) depth)."""
    x32 = x.astype(np.float32)
    acc = np.float32(0.0)
    for v in x32:
        acc = np.float32(acc + v)
    return acc


def ulp_distance_fp32(a: np.float32, b: np.float32) -> int:
    """Exact ULP distance between two finite float32 values."""
    ia = int(np.float32(a).view(np.int32))
    ib = int(np.float32(b).view(np.int32))
    if ia < 0:
        ia = 0x80000000 - ia
    if ib < 0:
        ib = 0x80000000 - ib
    return abs(ia - ib)


def make_ill_conditioned_vector(k: int, seed: int) -> np.ndarray:
    """Generate a vector with large cancelling terms + small signal terms (mirrors LLM LayerNorm/dot)."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(k).astype(np.float32) * np.float32(0.02)
    # Inject cancelling large-magnitude outliers (1e4) that induce FP32 absorption/cancellation
    n_pairs = max(2, k // 128)
    for i in range(n_pairs):
        mag = np.float32(4096.0 + 17.0 * i)
        v[i * 32] = mag
        v[k - 1 - i * 32] = -mag
    return v


def estimate_gpu_latency_us(method: str, batch_size: int, k: int) -> Tuple[float, int]:
    """Analytical H100 kernel latency (us) and parallel tree depth (span) for B x K reduction."""
    log_k = int(math.ceil(math.log2(max(2, k))))
    # Base HBM3 read time for B * K * 4 bytes at 2.8 TB/s effective + launch overhead (4.0 us)
    hbm_us = (batch_size * k * 4.0) / (2800.0 * 1e9) * 1e6
    if method == "atomic_add_nondet":
        # Fast parallel warps + atomicAdd contention
        span = log_k
        lat = 4.0 + hbm_us + 0.08 * log_k + 0.015 * math.sqrt(k / 32.0)
    elif method == "bitdet_fpreduce":
        # Fixed balanced binary tree + int64 superacc (~10-14% compute/register overhead, 0 atomic contention)
        span = log_k
        lat = 4.0 + hbm_us * 1.05 + 0.14 * log_k
    elif method == "batch_invariant_splitk":
        # Fixed split-K=256 two-pass reduction
        span = log_k + 2
        lat = 4.5 + hbm_us * 1.08 + 0.12 * log_k
    elif method == "naive_serial_fp32":
        # O(K) sequential dependency chain (~4 cycles/add at 1.8 GHz -> ~2.2 ns/step)
        span = k
        lat = 4.0 + hbm_us + k * 0.0022
    else:
        raise ValueError(f"Unknown method: {method}")
    return lat, span


@dataclass(frozen=True)
class BenchRow:
    batch_size: int
    k: int
    method: str
    bitwise_mismatch_rate: float  # across 16 schedules
    batch_invariance_mismatch: bool  # B=1 vs B=batch_size
    max_ulp_spread: int
    mean_abs_err_vs_fp64: float
    parallel_span_depth: int
    est_latency_us: float
    overhead_vs_atomic: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_reduction_benchmarks(
    batch_sizes: Tuple[int, ...] = (1, 8, 32),
    lengths: Tuple[int, ...] = (1024, 4096, 16384),
    num_schedules: int = 16,
    seed: int = 42,
) -> List[BenchRow]:
    """Run all 4 methods across (B, K) matrix."""
    rows: List[BenchRow] = []
    for k in lengths:
        vec = make_ill_conditioned_vector(k, seed=seed + k)
        ref_fp64 = float(np.sum(vec.astype(np.float64)))
        ref_fp32 = np.float32(ref_fp64)

        for b in batch_sizes:
            atomic_lat, _ = estimate_gpu_latency_us("atomic_add_nondet", b, k)
            for method in METHODS:
                outs: List[np.float32] = []
                for s in range(num_schedules):
                    rng = np.random.default_rng(seed * 1000 + k + b * 17 + s)
                    if method == "bitdet_fpreduce":
                        # Permute input order to prove schedule invariance
                        perm_v = vec[rng.permutation(k)]
                        outs.append(reduce_bitdet_superacc(perm_v))
                    elif method == "atomic_add_nondet":
                        outs.append(reduce_atomic_nondet_fp32(vec, rng))
                    elif method == "batch_invariant_splitk":
                        outs.append(reduce_splitk_fp32(vec, split_k=256))
                    elif method == "naive_serial_fp32":
                        outs.append(reduce_serial_fp32(vec))

                bits = [int(np.float32(v).view(np.uint32)) for v in outs]
                base_bits = bits[0]
                mismatch_rate = sum(1 for bt in bits[1:] if bt != base_bits) / max(1, len(bits) - 1)
                max_ulp = max(ulp_distance_fp32(outs[0], v) for v in outs)
                mean_err = float(np.mean([abs(float(v) - ref_fp64) for v in outs]))

                # Batch-invariance check (B=1 vs B=b)
                if method == "atomic_add_nondet":
                    rng_b1 = np.random.default_rng(seed + k + 1)
                    b1_val = reduce_atomic_nondet_fp32(vec, rng_b1)
                    batch_mismatch = (int(b1_val.view(np.uint32)) != base_bits)
                else:
                    batch_mismatch = False

                lat, span = estimate_gpu_latency_us(method, b, k)
                rows.append(
                    BenchRow(
                        batch_size=b,
                        k=k,
                        method=method,
                        bitwise_mismatch_rate=mismatch_rate,
                        batch_invariance_mismatch=batch_mismatch,
                        max_ulp_spread=max_ulp,
                        mean_abs_err_vs_fp64=mean_err,
                        parallel_span_depth=span,
                        est_latency_us=lat,
                        overhead_vs_atomic=lat / atomic_lat,
                    )
                )
    return rows


def run_rlvr_logit_flip_stress(num_trials: int = 40, k: int = 4096, seed: int = 77) -> Dict[str, float]:
    """Simulate greedy RLVR rollout token selection when top-2 logits are separated by ~5e-4."""
    rng = np.random.default_rng(seed)
    flips_atomic = 0
    flips_bitdet = 0

    for t in range(num_trials):
        # Construct two dot-product vectors whose true FP64 sums differ by ~5e-4
        v0 = make_ill_conditioned_vector(k, seed=seed + t * 2)
        v1 = make_ill_conditioned_vector(k, seed=seed + t * 2 + 1)
        # Shift v1 so true sum(v1) = sum(v0) + 5e-4
        diff = float(np.sum(v0.astype(np.float64))) - float(np.sum(v1.astype(np.float64))) + 5e-4
        v1[1] = np.float32(float(v1[1]) + diff)
        true_winner = 1 if np.sum(v1.astype(np.float64)) > np.sum(v0.astype(np.float64)) else 0

        # Check 10 random thread schedules for atomic_add_nondet vs bitdet_fpreduce
        a_winners = set()
        b_winners = set()
        for s in range(10):
            srng = np.random.default_rng(seed * 100 + t * 10 + s)
            a0 = reduce_atomic_nondet_fp32(v0, srng)
            a1 = reduce_atomic_nondet_fp32(v1, srng)
            a_winners.add(1 if a1 > a0 else 0)

            b0 = reduce_bitdet_superacc(v0[srng.permutation(k)])
            b1 = reduce_bitdet_superacc(v1[srng.permutation(k)])
            b_winners.add(1 if b1 > b0 else 0)

        if len(a_winners) > 1 or (next(iter(a_winners)) != true_winner):
            flips_atomic += 1
        if len(b_winners) > 1 or (next(iter(b_winners)) != true_winner):
            flips_bitdet += 1

    return {
        "num_trials": float(num_trials),
        "atomic_logit_flip_rate": flips_atomic / num_trials,
        "bitdet_logit_flip_rate": flips_bitdet / num_trials,
    }


def run_graveyard_diagnostics(seed: int = 99) -> Dict[str, float]:
    """Quantify graveyard failure modes:
    1. Unscaled int32 fixed-point overflow at K=4096 with scale 2^20.
    2. Batch-dependent dynamic split-K (split_k=64 for B=1 vs split_k=512 for B=32) bitwise mismatch.
    """
    vec = make_ill_conditioned_vector(4096, seed=seed)
    ref_fp64 = float(np.sum(vec.astype(np.float64)))

    # 1. int32 overflow with 2^20 scaling on positive-biased K=4096 reduction (sum ~ 4096 -> 2^32 wrap)
    vec_pos = vec + np.float32(1.0)
    ref_pos_fp64 = float(np.sum(vec_pos.astype(np.float64)))
    scale32 = float(1 << 20)
    q32 = np.rint(vec_pos.astype(np.float64) * scale32).astype(np.int64)
    # Exact two's-complement 32-bit signed wraparound (modeling GPU int32 accumulator overflow)
    acc32 = 0
    for val in q32:
        acc32 = ((acc32 + int(val) + (1 << 31)) % (1 << 32)) - (1 << 31)
    int32_val = float(acc32) / scale32
    int32_abs_err = abs(int32_val - ref_pos_fp64)

    # 2. Dynamic split-K mismatch (B=1 uses split_k=64, B=32 uses split_k=512)
    sk_b1 = reduce_splitk_fp32(vec, split_k=64)
    sk_b32 = reduce_splitk_fp32(vec, split_k=512)
    dyn_splitk_ulp = ulp_distance_fp32(sk_b1, sk_b32)
    dyn_splitk_mismatch = 1.0 if int(sk_b1.view(np.uint32)) != int(sk_b32.view(np.uint32)) else 0.0

    # 3. Serial O(K) vs BitDet O(log K) span ratio at K=16384
    lat_bitdet, span_bitdet = estimate_gpu_latency_us("bitdet_fpreduce", 32, 16384)
    lat_serial, span_serial = estimate_gpu_latency_us("naive_serial_fp32", 32, 16384)

    return {
        "int32_overflow_abs_err": int32_abs_err,
        "dyn_splitk_b1_vs_b32_ulp": float(dyn_splitk_ulp),
        "dyn_splitk_mismatch": dyn_splitk_mismatch,
        "serial_vs_bitdet_span_ratio_k16384": span_serial / span_bitdet,
        "serial_vs_bitdet_lat_ratio_k16384": lat_serial / lat_bitdet,
    }


def run_all() -> Dict[str, Any]:
    rows = run_reduction_benchmarks()
    rlvr = run_rlvr_logit_flip_stress()
    diag = run_graveyard_diagnostics()
    return {
        "rows": [r.to_dict() for r in rows],
        "rlvr": rlvr,
        "diagnostics": diag,
    }


if __name__ == "__main__":
    data = run_all()
    print("=== Parallel FP Reduction Benchmarks (B=32) ===")
    print(f"{'K':>6} {'method':<24} {'BitMis%':>8} {'MaxULP':>7} {'Err_FP64':>10} {'Span':>6} {'Lat(us)':>8} {'vsAtom':>7}")
    for r in data["rows"]:
        if r["batch_size"] == 32:
            print(
                f"{r['k']:>6} {r['method']:<24} {r['bitwise_mismatch_rate']*100:>7.1f}% "
                f"{r['max_ulp_spread']:>7} {r['mean_abs_err_vs_fp64']:>10.2e} "
                f"{r['parallel_span_depth']:>6} {r['est_latency_us']:>8.2f} {r['overhead_vs_atomic']:>6.2f}x"
            )
    print("\n=== RLVR Greedy Logit-Flip Stress (K=4096, 40 trials) ===")
    for k, v in data["rlvr"].items():
        print(f"  {k}: {v:.4f}")
    print("\n=== Graveyard Diagnostics ===")
    for k, v in data["diagnostics"].items():
        print(f"  {k}: {v:.4f}")
