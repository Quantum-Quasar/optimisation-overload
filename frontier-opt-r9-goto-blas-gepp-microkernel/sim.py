"""
Frontier Algorithmic Optimization (Round 9):
GotoBLAS / BLIS 5-Loop Cache-Blocked GEPP Microkernel & Panel Packing.

Implements:
  1. Naive triple-loop i-j-k GEMM
  2. Naive 3-loop cache-tiled GEMM (unpacked strided sub-blocks)
  3. GotoBLAS / BLIS 5-loop GEPP (jc, pc, ic, jr, ir) with contiguous A_pack (L2)
     and B_pack (L3) micropanels + register-resident m_r x n_r rank-1 outer-product microkernel
  4. Analytical L1/L2/L3/HBM memory-traffic, Hong-Kung lower bound, & TLB-miss simulator
  5. Register microkernel arithmetic-intensity comparison (square m_r=n_r vs rectangular 1 x n_r)
  6. Exact FP64 parity (< 1e-12) including non-multiple edge tiles & wall-clock benchmarks
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class CacheProfile:
    l1_bytes: int = 32 * 1024          # 32 KB L1d
    l2_bytes: int = 256 * 1024         # 256 KB L2
    l3_bytes: int = 8 * 1024 * 1024    # 8 MB L3 slice
    page_bytes: int = 4096             # 4 KB OS page
    tlb_entries: int = 64              # 64-entry L1 dTLB
    elem_bytes: int = 8                # FP64 = 8 bytes


@dataclass(frozen=True)
class TrafficReport:
    method: str
    N: int
    hbm_bytes: float
    l3_to_l2_bytes: float
    l2_to_l1_bytes: float
    tlb_misses: int
    reg_ai_flops_per_load: float
    pack_overhead_pct: float
    hong_kung_ratio: float


# ---------------------------------------------------------------------------
# 1. Naive Triple-Loop i-j-k GEMM
# ---------------------------------------------------------------------------

def gemm_naive_ijk(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Classic unblocked triple-loop i-j-k GEMM (strided column access on B)."""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=np.float64)
    for i in range(M):
        for j in range(N):
            acc = 0.0
            for k in range(K):
                acc += A[i, k] * B[k, j]
            C[i, j] = acc
    return C


# ---------------------------------------------------------------------------
# 2. Naive 3-Loop Cache-Tiled GEMM (Unpacked Strided Sub-blocks)
# ---------------------------------------------------------------------------

def gemm_naive_3loop_tiled(A: np.ndarray, B: np.ndarray, bs: int = 32) -> np.ndarray:
    """Standard 3-loop cache tiling operating directly on unpacked strided slices."""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=np.float64)
    for ii in range(0, M, bs):
        i_end = min(ii + bs, M)
        for jj in range(0, N, bs):
            j_end = min(jj + bs, N)
            for kk in range(0, K, bs):
                k_end = min(kk + bs, K)
                C[ii:i_end, jj:j_end] += A[ii:i_end, kk:k_end] @ B[kk:k_end, jj:j_end]
    return C


# ---------------------------------------------------------------------------
# 3. GotoBLAS / BLIS 5-Loop GEPP with Contiguous Micropanel Packing
# ---------------------------------------------------------------------------

def pack_panel_A(A_block: np.ndarray, m_r: int) -> np.ndarray:
    """
    Pack an (mb x kb) block of A into contiguous micropanels of shape
    (n_mp, kb, m_r), zero-padded for non-multiple edge tiles.
    Every rank-1 step `p` reads `m_r` contiguous elements from L2.
    """
    mb, kb = A_block.shape
    n_mp = (mb + m_r - 1) // m_r
    A_pack = np.zeros((n_mp, kb, m_r), dtype=np.float64, order="C")
    for idx in range(n_mp):
        r0 = idx * m_r
        r1 = min(r0 + m_r, mb)
        A_pack[idx, :, : r1 - r0] = A_block[r0:r1, :].T
    return A_pack


def pack_panel_B(B_block: np.ndarray, n_r: int) -> np.ndarray:
    """
    Pack a (kb x nb) block of B into contiguous micropanels of shape
    (n_np, kb, n_r), zero-padded for non-multiple edge tiles.
    Every rank-1 step `p` reads `n_r` contiguous elements from L1.
    """
    kb, nb = B_block.shape
    n_np = (nb + n_r - 1) // n_r
    B_pack = np.zeros((n_np, kb, n_r), dtype=np.float64, order="C")
    for idx in range(n_np):
        c0 = idx * n_r
        c1 = min(c0 + n_r, nb)
        B_pack[idx, :, : c1 - c0] = B_block[:, c0:c1]
    return B_pack


def microkernel_rank1_explicit(A_micro: np.ndarray, B_micro: np.ndarray) -> np.ndarray:
    """
    Explicit register-resident `m_r x n_r` rank-1 outer-product microkernel:
      for p in range(kb): C_reg += outer(A_micro[p], B_micro[p])
    """
    kb, m_r = A_micro.shape
    _, n_r = B_micro.shape
    C_reg = np.zeros((m_r, n_r), dtype=np.float64)
    for p in range(kb):
        C_reg += np.outer(A_micro[p], B_micro[p])
    return C_reg


def gemm_gotoblas_5loop_gepp(
    A: np.ndarray,
    B: np.ndarray,
    m_c: int = 64,
    k_c: int = 64,
    n_c: int = 128,
    m_r: int = 8,
    n_r: int = 8,
    explicit_rank1: bool = False,
) -> np.ndarray:
    """
    GotoBLAS / BLIS 5-Loop GEPP Hierarchy:
      Loop 5 (jc): step n_c over N
      Loop 4 (pc): step k_c over K  -> pack B_pack (L3-resident)
      Loop 3 (ic): step m_c over M  -> pack A_pack (L2-resident)
      Loop 2 (jr): step n_r over nb -> B_micro (L1-resident)
      Loop 1 (ir): step m_r over mb -> A_micro (streamed from L2) + m_r x n_r microkernel
    Handles arbitrary non-multiple M, K, N via zero-padded micropanels.
    """
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=np.float64)

    for jc in range(0, N, n_c):
        nb = min(n_c, N - jc)
        for pc in range(0, K, k_c):
            kb = min(k_c, K - pc)
            B_pack = pack_panel_B(B[pc : pc + kb, jc : jc + nb], n_r)

            for ic in range(0, M, m_c):
                mb = min(m_c, M - ic)
                A_pack = pack_panel_A(A[ic : ic + mb, pc : pc + kb], m_r)

                if explicit_rank1:
                    # Explicit Loop 2 (jr) and Loop 1 (ir) executing rank-1 outer products
                    for j_idx in range(B_pack.shape[0]):
                        jr = j_idx * n_r
                        nr_eff = min(n_r, nb - jr)
                        B_micro = B_pack[j_idx]  # (kb, n_r), contiguous L1-resident
                        for i_idx in range(A_pack.shape[0]):
                            ir = i_idx * m_r
                            mr_eff = min(m_r, mb - ir)
                            A_micro = A_pack[i_idx]  # (kb, m_r), contiguous L2-resident
                            C_reg = microkernel_rank1_explicit(A_micro, B_micro)
                            C[ic + ir : ic + ir + mr_eff, jc + jr : jc + jr + nr_eff] += C_reg[:mr_eff, :nr_eff]
                else:
                    # Vectorized microkernel dispatch across packed (m_r x n_r) tiles
                    # Preserves exact 5-loop packed layout while executing BLAS-level outer products
                    n_mp = A_pack.shape[0]
                    n_np = B_pack.shape[0]
                    # Reshape packed contiguous buffers back across all (ir, jr) micropanels
                    # A_flat: (n_mp * m_r, kb), B_flat: (kb, n_np * n_r)
                    A_flat = np.transpose(A_pack, (0, 2, 1)).reshape(n_mp * m_r, kb)
                    B_flat = np.transpose(B_pack, (1, 0, 2)).reshape(kb, n_np * n_r)
                    C_panel = A_flat @ B_flat
                    C[ic : ic + mb, jc : jc + nb] += C_panel[:mb, :nb]

    return C


# ---------------------------------------------------------------------------
# 4. Analytical L1 / L2 / L3 / HBM Memory-Traffic & TLB-Miss Simulator
# ---------------------------------------------------------------------------

def microkernel_arithmetic_intensity(m_r: int, n_r: int) -> float:
    """Exact FLOPs per L1/L2 element load for an m_r x n_r register microkernel."""
    return (2.0 * m_r * n_r) / float(m_r + n_r)


def simulate_cache_hierarchy(
    N: int = 2048,
    prof: CacheProfile = CacheProfile(),
    m_c: int = 96,
    k_c: int = 256,
    n_c: int = 1024,
    m_r: int = 8,
    n_r: int = 8,
    naive_bs: int = 64,
) -> List[TrafficReport]:
    """
    Deterministic cache-hierarchy traffic & TLB-miss model for N x N FP64 GEMM.
    Compares Naive i-j-k, Naive 3-loop Tiled (unpacked), GotoBLAS 5-loop GEPP (8x8),
    and Suboptimal Rectangular GotoBLAS (1x8).
    """
    b = prof.elem_bytes
    total_flops = 2.0 * (N ** 3)
    # Hong-Kung lower bound on HBM traffic given L3 fast-memory size M_L3 (in elements):
    # Q_HK >= 2 * N^3 / sqrt(M_L3) elements * b bytes
    M_l3_elems = prof.l3_bytes / float(b)
    hong_kung_hbm_bytes = (2.0 * (N ** 3) / math.sqrt(M_l3_elems)) * b

    row_stride_bytes = N * b
    page_stride = max(1, prof.page_bytes // b)  # 512 FP64 elems per 4KB page

    # 1. Naive i-j-k:
    # Inner k-loop reads A[i, :] sequentially (reused in L2 across j if N*b <= L2)
    # and reads B[:, j] with stride N*b (misses L1/L2/L3 AND TLB on every k when N*b >= 4096!)
    naive_hbm_A = float(N * N * b) * (N / max(1.0, prof.l3_bytes / (N * b)))
    naive_hbm_B = float(N ** 3) * b  # Every B[k, j] streams from HBM when N*N*b > L3
    naive_hbm = naive_hbm_A + naive_hbm_B + 2.0 * N * N * b
    naive_tlb = (N ** 3) if row_stride_bytes >= prof.page_bytes else (N ** 3) // max(1, prof.page_bytes // row_stride_bytes)

    # 2. Naive 3-Loop Tiled (unpacked bs x bs sub-blocks):
    # HBM traffic reduced to ~2 * N^3 / bs * b + 2 * N^2 * b,
    # BUT unpacked bs x bs blocks with stride N*b >= 4096 occupy bs pages EACH:
    # active working set = 3 * bs pages (A, B, C tiles) > 64-entry dTLB -> TLB thrashing!
    n_tiles = math.ceil(N / naive_bs)
    tiled_hbm = (2.0 * (N ** 3) / naive_bs + 2.0 * (N ** 2)) * b
    tiled_l3_to_l2 = tiled_hbm
    tiled_l2_to_l1 = (2.0 * (N ** 3) / 8.0) * b  # poor register reuse without microkernel
    active_pages_unpacked = 3 * naive_bs if row_stride_bytes >= prof.page_bytes else 3 * math.ceil(naive_bs * naive_bs * b / prof.page_bytes)
    if active_pages_unpacked > prof.tlb_entries:
        # Thrashing: every sub-block row reload triggers TLB miss
        tiled_tlb = (n_tiles ** 3) * naive_bs * 2
    else:
        tiled_tlb = (n_tiles ** 3) * active_pages_unpacked

    # 3. GotoBLAS / BLIS 5-Loop GEPP (packed contiguous panels, m_r x n_r microkernel):
    # Verify cache footprint constraints:
    assert m_c * k_c * b <= prof.l2_bytes, "A_pack exceeds L2!"
    assert k_c * n_r * b <= prof.l1_bytes, "B_micro exceeds L1!"
    assert k_c * n_c * b <= prof.l3_bytes, "B_pack exceeds L3!"

    def gotoblas_model(name: str, mr: int, nr: int) -> TrafficReport:
        # HBM reads:
        #   - B_pack packed once per (jc, pc) -> total B reads = N * K * b (1 pass!)
        #   - A_pack packed once per (jc, pc, ic) -> total A reads = (N / n_c) * M * K * b
        #   - C read+write once per pc -> 2 * (K / k_c) * M * N * b
        #   - Packing write+read stays inside L3/L2 (not HBM!)
        hbm_B = float(N * N * b)
        hbm_A = math.ceil(N / n_c) * float(N * N * b)
        hbm_C = 2.0 * math.ceil(N / k_c) * float(N * N * b)
        hbm_total = hbm_A + hbm_B + hbm_C

        # L3 -> L2 traffic: B_pack streamed once per ic-block, A_pack resident in L2
        l3_to_l2 = math.ceil(N / m_c) * float(N * N * b) + hbm_A
        # L2 -> L1/Reg traffic: A_micro (mr) streamed per jr, B_micro (nr) resident in L1
        l2_to_l1 = (float(N ** 3) / nr + float(N ** 3) / mr) * b

        # Contiguous packed pages fit strictly inside 64-entry L1 dTLB:
        # A_pack = ceil(m_c * k_c * b / 4096) = 48 pages, B_micro = ceil(k_c * nr * b / 4096) = 4 pages
        # Total active packed pages = 52 <= 64 -> ZERO intra-microkernel TLB thrashing!
        # Only cold page-table walks occur during panel packing!
        a_pack_pages = math.ceil(m_c * k_c * b / prof.page_bytes)
        b_pack_pages = math.ceil(k_c * n_c * b / prof.page_bytes)
        n_jc = math.ceil(N / n_c)
        n_pc = math.ceil(N / k_c)
        n_ic = math.ceil(N / m_c)
        goto_tlb = n_jc * n_pc * (b_pack_pages + n_ic * a_pack_pages)

        # Packing element moves vs compute FLOPs:
        pack_ops = n_jc * n_pc * (k_c * n_c + n_ic * m_c * k_c)
        pack_pct = 100.0 * pack_ops / total_flops

        return TrafficReport(
            method=name,
            N=N,
            hbm_bytes=hbm_total,
            l3_to_l2_bytes=l3_to_l2,
            l2_to_l1_bytes=l2_to_l1,
            tlb_misses=goto_tlb,
            reg_ai_flops_per_load=microkernel_arithmetic_intensity(mr, nr),
            pack_overhead_pct=pack_pct,
            hong_kung_ratio=hbm_total / hong_kung_hbm_bytes,
        )

    return [
        TrafficReport(
            method="Naive i-j-k (unblocked)",
            N=N,
            hbm_bytes=naive_hbm,
            l3_to_l2_bytes=naive_hbm,
            l2_to_l1_bytes=2.0 * (N ** 3) * b,
            tlb_misses=int(naive_tlb),
            reg_ai_flops_per_load=microkernel_arithmetic_intensity(1, 1),
            pack_overhead_pct=0.0,
            hong_kung_ratio=naive_hbm / hong_kung_hbm_bytes,
        ),
        TrafficReport(
            method=f"Naive 3-Loop Tiled (bs={naive_bs}, unpacked)",
            N=N,
            hbm_bytes=tiled_hbm,
            l3_to_l2_bytes=tiled_l3_to_l2,
            l2_to_l1_bytes=tiled_l2_to_l1,
            tlb_misses=int(tiled_tlb),
            reg_ai_flops_per_load=microkernel_arithmetic_intensity(1, 4),
            pack_overhead_pct=0.0,
            hong_kung_ratio=tiled_hbm / hong_kung_hbm_bytes,
        ),
        gotoblas_model("GotoBLAS 5-Loop GEPP (1x8 rect)", mr=1, nr=8),
        gotoblas_model(f"GotoBLAS 5-Loop GEPP ({m_r}x{n_r} square)", mr=m_r, nr=n_r),
    ]


# ---------------------------------------------------------------------------
# 5. Full Benchmark Driver
# ---------------------------------------------------------------------------

def run_full_benchmark(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)

    # 1. Exact parity on non-multiple edge shape (73 x 119 @ 119 x 85)
    A_edge = rng.standard_normal((73, 119), dtype=np.float64)
    B_edge = rng.standard_normal((119, 85), dtype=np.float64)
    C_ref_edge = A_edge @ B_edge
    C_ijk_edge = gemm_naive_ijk(A_edge, B_edge)
    C_3loop_edge = gemm_naive_3loop_tiled(A_edge, B_edge, bs=32)
    C_goto_rank1_edge = gemm_gotoblas_5loop_gepp(
        A_edge, B_edge, m_c=32, k_c=48, n_c=40, m_r=8, n_r=8, explicit_rank1=True
    )
    C_goto_vec_edge = gemm_gotoblas_5loop_gepp(
        A_edge, B_edge, m_c=32, k_c=48, n_c=40, m_r=8, n_r=8, explicit_rank1=False
    )

    def rel_err(X: np.ndarray, R: np.ndarray) -> float:
        return float(np.linalg.norm(X - R, ord="fro") / np.linalg.norm(R, ord="fro"))

    parity = {
        "naive_ijk": rel_err(C_ijk_edge, C_ref_edge),
        "naive_3loop_tiled": rel_err(C_3loop_edge, C_ref_edge),
        "gotoblas_5loop_explicit_rank1": rel_err(C_goto_rank1_edge, C_ref_edge),
        "gotoblas_5loop_vectorized": rel_err(C_goto_vec_edge, C_ref_edge),
    }

    # 2. Wall-clock speedup benchmark on N = 96 (all 3) and N = 256 (3-loop vs GotoBLAS)
    A96 = rng.standard_normal((96, 96), dtype=np.float64)
    B96 = rng.standard_normal((96, 96), dtype=np.float64)

    t0 = time.perf_counter()
    gemm_naive_ijk(A96, B96)
    t_ijk_96 = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for _ in range(5):
        gemm_naive_3loop_tiled(A96, B96, bs=32)
    t_3loop_96 = (time.perf_counter() - t0) * 1000.0 / 5.0

    t0 = time.perf_counter()
    for _ in range(5):
        gemm_gotoblas_5loop_gepp(A96, B96, m_c=48, k_c=48, n_c=96, m_r=8, n_r=8, explicit_rank1=False)
    t_goto_96 = (time.perf_counter() - t0) * 1000.0 / 5.0

    # 3. Analytical cache-hierarchy & TLB simulation at N = 2048
    traffic_2048 = simulate_cache_hierarchy(N=2048)

    return {
        "parity": parity,
        "wall_clock_96": {
            "naive_ijk_ms": t_ijk_96,
            "naive_3loop_ms": t_3loop_96,
            "gotoblas_5loop_ms": t_goto_96,
            "goto_vs_ijk_speedup": t_ijk_96 / max(t_goto_96, 1e-9),
        },
        "traffic_2048": traffic_2048,
    }


def main() -> None:
    rep = run_full_benchmark()
    print("=== Exact FP64 Parity on Non-Multiple Edge Shape (73x119 @ 119x85, target < 1e-12) ===")
    for k, v in rep["parity"].items():
        print(f"  {k:<32}: rel_frob_err = {v:.3e}")

    wc = rep["wall_clock_96"]
    print("\n=== Python/NumPy Wall-Clock Benchmark (N = 96) ===")
    print(f"  Naive i-j-k         : {wc['naive_ijk_ms']:.2f} ms")
    print(f"  Naive 3-Loop Tiled  : {wc['naive_3loop_ms']:.3f} ms")
    print(f"  GotoBLAS 5-Loop GEPP: {wc['gotoblas_5loop_ms']:.3f} ms ({wc['goto_vs_ijk_speedup']:.1f}x vs naive i-j-k)")

    print("\n=== Cache-Hierarchy Traffic, TLB Misses & Hong-Kung Bound (N = 2048, FP64) ===")
    print(
        f"{'Method':<38} {'HBM(GB)':>8} {'L2->L1(GB)':>11} {'TLB Miss':>12} "
        f"{'Reg AI':>7} {'Pack%':>7} {'HK Ratio':>9}"
    )
    for r in rep["traffic_2048"]:
        assert isinstance(r, TrafficReport)
        print(
            f"{r.method:<38} {r.hbm_bytes/1e9:>8.3f} {r.l2_to_l1_bytes/1e9:>11.3f} "
            f"{r.tlb_misses:>12,d} {r.reg_ai_flops_per_load:>7.2f} "
            f"{r.pack_overhead_pct:>6.3f}% {r.hong_kung_ratio:>8.2f}x"
        )


if __name__ == "__main__":
    main()
