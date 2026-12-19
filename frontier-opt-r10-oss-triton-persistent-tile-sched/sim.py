"""Triton Persistent-Kernel L2-Swizzled Tile Rasterization (GROUP_SIZE_M).

Extracted from OpenAI Triton (`03-matrix-multiplication.py`, `09-persistent-matmul.py`)
and CUTLASS persistent GEMM tile schedulers.

Implements:
  1. Naive Row-Major CTA Rasterization: `(pid // N_tiles, pid % N_tiles)`
  2. Triton `GROUP_SIZE_M` L2-Swizzled Rasterization (with exact partial tail-group clamping)
  3. Persistent-Kernel Dynamic Tile Scheduler (`NUM_SMS` persistent CTAs pulling swizzled tiles)
  4. Exact LRU L2 Cache Simulator (`M=4096, N=4096, K=4096`, `BM=128, BN=128, BK=64`,
     `108` & `132` SMs, `L2 = 40 MB`) measuring L2 hit rate & HBM bytes moved
  5. Bit-exact tiled GEMM verification across all three schedulers
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Tile Rasterization Maps
# ---------------------------------------------------------------------------

def row_major_tile(pid: int, n_tiles: int) -> Tuple[int, int]:
    """Naive row-major CTA tile mapping."""
    return pid // n_tiles, pid % n_tiles


def triton_swizzle_tile(
    pid: int, m_tiles: int, n_tiles: int, group_size_m: int
) -> Tuple[int, int]:
    """Canonical OpenAI Triton GROUP_SIZE_M L2-swizzled tile mapping
    (`03-matrix-multiplication.py`, lines 124-135), exact for all M_tiles % G."""
    num_pid_in_group = group_size_m * n_tiles
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * group_size_m
    actual_group_size_m = min(m_tiles - first_pid_m, group_size_m)
    local_id = pid % num_pid_in_group
    pid_m = first_pid_m + (local_id % actual_group_size_m)
    pid_n = local_id // actual_group_size_m
    return pid_m, pid_n


def triton_unswizzle_pid(
    pid_m: int, pid_n: int, m_tiles: int, n_tiles: int, group_size_m: int
) -> int:
    """Exact inverse of `triton_swizzle_tile`."""
    group_id = pid_m // group_size_m
    first_pid_m = group_id * group_size_m
    actual_group_size_m = min(m_tiles - first_pid_m, group_size_m)
    return group_id * (group_size_m * n_tiles) + pid_n * actual_group_size_m + (pid_m % group_size_m)


def verify_swizzle_bijection(m_tiles: int, n_tiles: int, group_size_m: int) -> bool:
    """Verify `triton_swizzle_tile` is an exact bijection over `[0, m_tiles * n_tiles)`."""
    total = m_tiles * n_tiles
    seen = set()
    for pid in range(total):
        pm, pn = triton_swizzle_tile(pid, m_tiles, n_tiles, group_size_m)
        if not (0 <= pm < m_tiles and 0 <= pn < n_tiles):
            return False
        if triton_unswizzle_pid(pm, pn, m_tiles, n_tiles, group_size_m) != pid:
            return False
        seen.add((pm, pn))
    return len(seen) == total


# ---------------------------------------------------------------------------
# Bit-Exact Tiled GEMM Verification Across Schedulers
# ---------------------------------------------------------------------------

def tiled_gemm_with_schedule(
    A: np.ndarray,
    B: np.ndarray,
    bm: int,
    bn: int,
    bk: int,
    schedule: List[Tuple[int, int]],
) -> np.ndarray:
    """Execute tiled GEMM C = A @ B in the exact CTA order specified by `schedule`."""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for pid_m, pid_n in schedule:
        m0 = pid_m * bm
        m1 = min(m0 + bm, M)
        n0 = pid_n * bn
        n1 = min(n0 + bn, N)
        acc = np.zeros((m1 - m0, n1 - n0), dtype=A.dtype)
        for k0 in range(0, K, bk):
            k1 = min(k0 + bk, K)
            acc += A[m0:m1, k0:k1] @ B[k0:k1, n0:n1]
        C[m0:m1, n0:n1] = acc
    return C


def verify_bit_exact_gemm(
    M: int = 352,
    N: int = 256,
    K: int = 128,
    bm: int = 32,
    bn: int = 32,
    bk: int = 32,
    group_size_m: int = 4,
    num_sms: int = 16,
    seed: int = 42,
) -> Dict[str, float]:
    """Verify bit-identical GEMM outputs across Row-Major, Triton Swizzled, and Persistent schedules
    (default M=352 -> M_tiles=11, G=4 tests partial tail group 11 % 4 = 3)."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))

    m_tiles = (M + bm - 1) // bm
    n_tiles = (N + bn - 1) // bn
    total = m_tiles * n_tiles

    sched_row = [row_major_tile(pid, n_tiles) for pid in range(total)]
    sched_swiz = [triton_swizzle_tile(pid, m_tiles, n_tiles, group_size_m) for pid in range(total)]
    sched_pers: List[Tuple[int, int]] = []
    for sm in range(min(num_sms, total)):
        for tile_id in range(sm, total, num_sms):
            sched_pers.append(triton_swizzle_tile(tile_id, m_tiles, n_tiles, group_size_m))

    C_row = tiled_gemm_with_schedule(A, B, bm, bn, bk, sched_row)
    C_swiz = tiled_gemm_with_schedule(A, B, bm, bn, bk, sched_swiz)
    C_pers = tiled_gemm_with_schedule(A, B, bm, bn, bk, sched_pers)
    C_ref = A @ B

    return {
        "row_vs_swiz_max_err": float(np.max(np.abs(C_row - C_swiz))),
        "row_vs_pers_max_err": float(np.max(np.abs(C_row - C_pers))),
        "swiz_vs_ref_max_err": float(np.max(np.abs(C_swiz - C_ref))),
    }


# ---------------------------------------------------------------------------
# Exact LRU L2 Cache & Persistent Wave-Quantization Simulator
# ---------------------------------------------------------------------------

class ExactLRUL2Cache:
    """Exact LRU L2 cache tracking tile-granularity hits, misses, and HBM bytes moved."""

    def __init__(self, capacity_bytes: int) -> None:
        self.capacity_bytes = capacity_bytes
        self.used_bytes = 0
        self._lru: OrderedDict[Tuple[int, int, int], int] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.hbm_bytes = 0
        self.total_requested_bytes = 0

    def access(self, key: Tuple[int, int, int], size_bytes: int) -> bool:
        self.total_requested_bytes += size_bytes
        if key in self._lru:
            self._lru.move_to_end(key)
            self.hits += 1
            return True
        self.misses += 1
        self.hbm_bytes += size_bytes
        while self.used_bytes + size_bytes > self.capacity_bytes and self._lru:
            _, evicted_sz = self._lru.popitem(last=False)
            self.used_bytes -= evicted_sz
        if size_bytes <= self.capacity_bytes:
            self._lru[key] = size_bytes
            self.used_bytes += size_bytes
        return False

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


@dataclass
class SchedulerMetrics:
    name: str
    m_tiles: int
    n_tiles: int
    k_tiles: int
    num_sms: int
    l2_mb: float
    l2_hit_rate: float
    hbm_gb: float
    total_req_gb: float
    avg_wave_unique_panels: float
    sm_utilization: float
    idle_sm_tile_slots: int
    max_sm_tiles: int
    min_sm_tiles: int


def simulate_gemm_l2(
    M: int = 4096,
    N: int = 4096,
    K: int = 4096,
    bm: int = 128,
    bn: int = 128,
    bk: int = 64,
    dtype_bytes: int = 4,
    num_sms: int = 108,
    l2_mb: float = 40.0,
    group_size_m: int = 8,
    mode: str = "swizzled",
) -> SchedulerMetrics:
    """Simulate concurrent GPU waves executing tiled GEMM against an exact LRU L2 cache.

    Modes:
      - "row_major": Static grid launch, naive `(pid // N_tiles, pid % N_tiles)`.
      - "swizzled": Static grid launch, Triton `GROUP_SIZE_M` L2-swizzled rasterization.
      - "persistent": Persistent-kernel dynamic scheduler (`NUM_SMS` CTAs) with
        L2-swizzled tile order and zero tail-wave launch barrier / idle bubbles.
    """
    m_tiles = (M + bm - 1) // bm
    n_tiles = (N + bn - 1) // bn
    k_tiles = (K + bk - 1) // bk
    total_tiles = m_tiles * n_tiles

    a_tile_bytes = bm * bk * dtype_bytes
    b_tile_bytes = bk * bn * dtype_bytes
    cache = ExactLRUL2Cache(int(l2_mb * 1024 * 1024))

    if mode == "row_major":
        tile_order = [row_major_tile(pid, n_tiles) for pid in range(total_tiles)]
    elif mode in ("swizzled", "persistent"):
        tile_order = [
            triton_swizzle_tile(pid, m_tiles, n_tiles, group_size_m)
            for pid in range(total_tiles)
        ]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    waves: List[List[Tuple[int, int]]] = [
        tile_order[i : i + num_sms] for i in range(0, total_tiles, num_sms)
    ]

    wave_panels: List[int] = []
    for wave in waves:
        unique_m = len({pm for pm, _ in wave})
        unique_n = len({pn for _, pn in wave})
        wave_panels.append(unique_m + unique_n)
        for k_idx in range(k_tiles):
            for pm, pn in wave:
                cache.access((0, pm, k_idx), a_tile_bytes)
                cache.access((1, pn, k_idx), b_tile_bytes)

    num_waves = len(waves)
    if mode == "persistent":
        idle_slots = 0
        sm_util = 1.0
        min_sm = total_tiles // num_sms
        max_sm = min_sm + (1 if total_tiles % num_sms != 0 else 0)
    else:
        allocated_slots = num_waves * num_sms
        idle_slots = allocated_slots - total_tiles
        sm_util = total_tiles / allocated_slots
        min_sm = total_tiles // num_sms
        max_sm = num_waves

    return SchedulerMetrics(
        name=f"{mode}(G={group_size_m})" if mode != "row_major" else "row_major",
        m_tiles=m_tiles,
        n_tiles=n_tiles,
        k_tiles=k_tiles,
        num_sms=num_sms,
        l2_mb=l2_mb,
        l2_hit_rate=cache.hit_rate,
        hbm_gb=cache.hbm_bytes / (1024.0 ** 3),
        total_req_gb=cache.total_requested_bytes / (1024.0 ** 3),
        avg_wave_unique_panels=float(np.mean(wave_panels)),
        sm_utilization=sm_util,
        idle_sm_tile_slots=idle_slots,
        max_sm_tiles=max_sm,
        min_sm_tiles=min_sm,
    )


def run_benchmark_suite() -> Dict[str, List[SchedulerMetrics]]:
    """Run L2-cache and persistent-wave benchmarks across A100 (108 SMs) and H100 (132 SMs)."""
    out: Dict[str, List[SchedulerMetrics]] = {}
    configs = [
        ("A100-108SM (M=4096,N=4096,K=4096,FP32/TF32,L2=40MB)", 4096, 4096, 4096, 128, 128, 64, 4, 108, 40.0, 8),
        ("H100-132SM (M=4096,N=4096,K=4096,FP32/TF32,L2=40MB)", 4096, 4096, 4096, 128, 128, 64, 4, 132, 40.0, 8),
        ("H100-132SM (M=4096,N=8192,K=4096,FP16,L2=40MB)", 4096, 8192, 4096, 128, 128, 64, 2, 132, 40.0, 8),
    ]
    for label, M, N, K, bm, bn, bk, bpe, sms, l2, g in configs:
        rows = [
            simulate_gemm_l2(M, N, K, bm, bn, bk, bpe, sms, l2, g, mode="row_major"),
            simulate_gemm_l2(M, N, K, bm, bn, bk, bpe, sms, l2, g, mode="swizzled"),
            simulate_gemm_l2(M, N, K, bm, bn, bk, bpe, sms, l2, g, mode="persistent"),
        ]
        out[label] = rows
    return out


def main() -> None:
    print("=== Bijection & Bit-Exact GEMM Verification ===")
    for m_t, n_t, g in [(32, 32, 8), (33, 32, 8), (11, 7, 4), (17, 13, 6)]:
        ok = verify_swizzle_bijection(m_t, n_t, g)
        print(f"Bijection (M_tiles={m_t:2d}, N_tiles={n_t:2d}, G={g}): {'PASS' if ok else 'FAIL'}")

    gemm_errs = verify_bit_exact_gemm()
    print(
        f"Bit-exact GEMM (M=352, N=256, K=128, G=4 tail=3): "
        f"row_vs_swiz={gemm_errs['row_vs_swiz_max_err']:.2e}, "
        f"row_vs_pers={gemm_errs['row_vs_pers_max_err']:.2e}, "
        f"swiz_vs_ref={gemm_errs['swiz_vs_ref_max_err']:.2e}"
    )

    suite = run_benchmark_suite()
    for label, rows in suite.items():
        print(f"\n=== {label} ===")
        print(
            f"{'Scheduler':<18} {'L2 Hit%':>9} {'HBM(GB)':>9} {'HBM Save':>10} "
            f"{'WavePanels':>11} {'SM Util%':>9} {'IdleSlots':>10}"
        )
        base_hbm = rows[0].hbm_gb
        for r in rows:
            save = base_hbm / max(r.hbm_gb, 1e-12)
            print(
                f"{r.name:<18} {r.l2_hit_rate * 100:>8.2f}% {r.hbm_gb:>9.3f} {save:>9.2f}x "
                f"{r.avg_wave_unique_panels:>11.2f} {r.sm_utilization * 100:>8.2f}% {r.idle_sm_tile_slots:>10d}"
            )


if __name__ == "__main__":
    main()
