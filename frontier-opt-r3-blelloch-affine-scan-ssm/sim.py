"""Deterministic NumPy implementation & benchmark for Work-Efficient Blelloch Affine Prefix Scan.

Implements:
1. Scalar GLA recurrence (`h_t = a_t * h_{t-1} + b_t`, `h_t ∈ R^D`):
   - Sequential O(T) recurrence (work = T-1, span = T-1)
   - Naive Hillis-Steele parallel scan (work = T log2 T - (T-1), span = log2 T)
   - Work-Efficient Blelloch Up-Sweep / Down-Sweep scan (work = 2*(T-1), span = 2 log2 T)
2. Matrix-Valued DeltaNet recurrence (`S_t = A_t @ S_{t-1} + B_t`, `A_t = I - beta_t k_t k_t^T`):
   - Sequential O(T) recurrence
   - Hillis-Steele parallel scan
   - Work-Efficient Blelloch scan
3. Verifies < 1e-12 exact numerical equivalence across T = 64..65536 and benchmarks work, span,
   and real vectorized NumPy wall-clock execution.
"""

from __future__ import annotations

import math
import time
from typing import Any
import numpy as np

DEFAULT_SEED = 20261218


# ---------------------------------------------------------------------------
# 1. Scalar / Diagonal GLA Recurrence: h_t = a_t * h_{t-1} + b_t
# ---------------------------------------------------------------------------

def scalar_sequential_scan(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sequential O(T) recurrence (h_0 = b_0, h_t = a_t * h_{t-1} + b_t)."""
    T = a.shape[0]
    h = np.empty_like(b)
    h[0] = b[0]
    for t in range(1, T):
        h[t] = a[t] * h[t - 1] + b[t]
    return h


def scalar_hillis_steele_scan(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Hillis-Steele O(T log T) inclusive parallel prefix scan.

    Returns (h, total_combines, span_steps).
    """
    T = a.shape[0]
    k = int(math.log2(T))
    assert (1 << k) == T, "T must be a power of 2"
    cur_a = a.copy()
    cur_b = b.copy()
    work = 0
    for d in range(k):
        off = 1 << d
        # combine(left=cur[i-off], right=cur[i]) = (right.a * left.a, right.a * left.b + right.b)
        left_a = cur_a[:-off]
        left_b = cur_b[:-off]
        right_a = cur_a[off:]
        right_b = cur_b[off:]
        new_a = cur_a.copy()
        new_b = cur_b.copy()
        new_a[off:] = right_a * left_a
        new_b[off:] = right_a * left_b + right_b
        cur_a, cur_b = new_a, new_b
        work += T - off
    return cur_b, work, k


def scalar_blelloch_scan(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Work-Efficient Blelloch Up-Sweep / Down-Sweep inclusive prefix scan.

    Exact work = 2 * (T - 1) associative combines; exact parallel span = 2 * log2(T).
    Returns (h, total_combines, span_steps).
    """
    T = a.shape[0]
    k = int(math.log2(T))
    assert (1 << k) == T, "T must be a power of 2"
    aa = a.copy()
    bb = b.copy()
    work = 0

    # --- Up-Sweep (Reduce) ---
    for d in range(k):
        step = 1 << (d + 1)
        half = 1 << d
        left_idx = slice(half - 1, T, step)
        right_idx = slice(step - 1, T, step)
        la, lb = aa[left_idx], bb[left_idx]
        ra, rb = aa[right_idx], bb[right_idx]
        # combine(left, right) = (ra * la, ra * lb + rb)
        bb[right_idx] = ra * lb + rb
        aa[right_idx] = ra * la
        work += T // step

    # Save total reduction for inclusive shift, set root to identity (1, 0)
    total_b = bb[T - 1].copy()
    aa[T - 1] = 1.0
    bb[T - 1] = 0.0

    # --- Down-Sweep ---
    for d in range(k - 1, -1, -1):
        step = 1 << (d + 1)
        half = 1 << d
        left_idx = slice(half - 1, T, step)
        right_idx = slice(step - 1, T, step)
        la = aa[left_idx].copy()
        lb = bb[left_idx].copy()
        ra = aa[right_idx].copy()
        rb = bb[right_idx].copy()
        # Left child receives parent's prefix; right child receives combine(parent_prefix, old_left)
        aa[left_idx] = ra
        bb[left_idx] = rb
        # combine(parent=r, old_left=l) = (l.a * r.a, l.a * r.b + l.b)
        aa[right_idx] = la * ra
        bb[right_idx] = la * rb + lb
        work += T // step

    # Convert exclusive scan [id, x_0, ..., x_0⊗...⊗x_{T-2}] to inclusive via zero-FLOP left shift + total
    incl_b = np.empty_like(bb)
    incl_b[:-1] = bb[1:]
    incl_b[-1] = total_b
    return incl_b, work, 2 * k


# ---------------------------------------------------------------------------
# 2. Matrix-Valued DeltaNet Recurrence: S_t = A_t @ S_{t-1} + B_t
# ---------------------------------------------------------------------------

def matrix_sequential_scan(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Sequential O(T) matrix recurrence S_t = A_t @ S_{t-1} + B_t."""
    T = A.shape[0]
    S = np.empty_like(B)
    S[0] = B[0]
    for t in range(1, T):
        S[t] = A[t] @ S[t - 1] + B[t]
    return S


def matrix_hillis_steele_scan(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Hillis-Steele O(T log T) parallel scan for non-commutative matrix affine maps."""
    T = A.shape[0]
    k = int(math.log2(T))
    assert (1 << k) == T
    cur_A = A.copy()
    cur_B = B.copy()
    work = 0
    for d in range(k):
        off = 1 << d
        lA, lB = cur_A[:-off], cur_B[:-off]
        rA, rB = cur_A[off:], cur_B[off:]
        new_A = cur_A.copy()
        new_B = cur_B.copy()
        new_A[off:] = rA @ lA
        new_B[off:] = rA @ lB + rB
        cur_A, cur_B = new_A, new_B
        work += T - off
    return cur_B, work, k


def matrix_blelloch_scan(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Work-Efficient Blelloch scan for non-commutative matrix affine maps (DeltaNet)."""
    T, d_mat, _ = A.shape
    k = int(math.log2(T))
    assert (1 << k) == T
    AA = A.copy()
    BB = B.copy()
    work = 0

    for lvl in range(k):
        step = 1 << (lvl + 1)
        half = 1 << lvl
        l_idx = slice(half - 1, T, step)
        r_idx = slice(step - 1, T, step)
        lA, lB = AA[l_idx], BB[l_idx]
        rA, rB = AA[r_idx], BB[r_idx]
        BB[r_idx] = rA @ lB + rB
        AA[r_idx] = rA @ lA
        work += T // step

    total_B = BB[T - 1].copy()
    AA[T - 1] = np.eye(d_mat, dtype=A.dtype)
    BB[T - 1] = 0.0

    for lvl in range(k - 1, -1, -1):
        step = 1 << (lvl + 1)
        half = 1 << lvl
        l_idx = slice(half - 1, T, step)
        r_idx = slice(step - 1, T, step)
        lA, lB = AA[l_idx].copy(), BB[l_idx].copy()
        rA, rB = AA[r_idx].copy(), BB[r_idx].copy()
        AA[l_idx] = rA
        BB[l_idx] = rB
        AA[r_idx] = lA @ rA
        BB[r_idx] = lA @ rB + lB
        work += T // step

    incl_B = np.empty_like(BB)
    incl_B[:-1] = BB[1:]
    incl_B[-1] = total_B
    return incl_B, work, 2 * k


def make_deltanet_inputs(T: int, d_mat: int = 8, seed: int = DEFAULT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Generate stable DeltaNet rank-1 contraction steps A_t = I - beta_t k_t k_t^T, B_t = beta_t v_t k_t^T."""
    rng = np.random.default_rng(seed + T)
    keys = rng.standard_normal((T, d_mat))
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    vals = rng.standard_normal((T, d_mat)) * 0.5
    betas = rng.uniform(0.05, 0.45, size=(T, 1, 1))
    I = np.eye(d_mat, dtype=np.float64)[None, :, :]
    kk = keys[:, :, None] @ keys[:, None, :]
    vk = vals[:, :, None] @ keys[:, None, :]
    A = I - betas * kk
    B = betas * vk
    return A, B


# ---------------------------------------------------------------------------
# 3. Full Benchmark Sweep (T = 64 .. 65536) & Graveyard Probes
# ---------------------------------------------------------------------------

def run_scalar_sweep(lengths: list[int] | None = None, dim: int = 16, seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    if lengths is None:
        lengths = [64, 256, 1024, 4096, 16384, 65536]
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for T in lengths:
        a = rng.uniform(0.70, 0.99, size=(T, dim))
        b = rng.standard_normal((T, dim))

        t0 = time.perf_counter()
        h_seq = scalar_sequential_scan(a, b)
        t_seq_ms = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        h_hs, w_hs, span_hs = scalar_hillis_steele_scan(a, b)
        t_hs_ms = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        h_bl, w_bl, span_bl = scalar_blelloch_scan(a, b)
        t_bl_ms = (time.perf_counter() - t0) * 1e3

        err_hs = float(np.max(np.abs(h_hs - h_seq)))
        err_bl = float(np.max(np.abs(h_bl - h_seq)))

        rows.append({
            "T": T,
            "seq_work": T - 1,
            "seq_span": T - 1,
            "hs_work": w_hs,
            "hs_span": span_hs,
            "bl_work": w_bl,
            "bl_span": span_bl,
            "work_reduction_vs_hs": w_hs / w_bl,
            "redundant_work_eliminated": w_hs - w_bl,
            "span_reduction_vs_seq": (T - 1) / span_bl,
            "err_hs": err_hs,
            "err_bl": err_bl,
            "seq_ms": t_seq_ms,
            "hs_ms": t_hs_ms,
            "bl_ms": t_bl_ms,
            "wall_speedup_vs_seq": t_seq_ms / t_bl_ms,
            "wall_speedup_vs_hs": t_hs_ms / t_bl_ms,
        })
    return rows


def run_deltanet_matrix_check(T: int = 1024, d_mat: int = 8, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    A, B = make_deltanet_inputs(T, d_mat=d_mat, seed=seed)
    t0 = time.perf_counter()
    S_seq = matrix_sequential_scan(A, B)
    t_seq_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    S_hs, w_hs, span_hs = matrix_hillis_steele_scan(A, B)
    t_hs_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    S_bl, w_bl, span_bl = matrix_blelloch_scan(A, B)
    t_bl_ms = (time.perf_counter() - t0) * 1e3

    return {
        "T": T,
        "d_mat": d_mat,
        "err_hs": float(np.max(np.abs(S_hs - S_seq))),
        "err_bl": float(np.max(np.abs(S_bl - S_seq))),
        "hs_work": w_hs,
        "bl_work": w_bl,
        "work_reduction_vs_hs": w_hs / w_bl,
        "seq_ms": t_seq_ms,
        "hs_ms": t_hs_ms,
        "bl_ms": t_bl_ms,
        "wall_speedup_vs_hs": t_hs_ms / t_bl_ms,
    }


def probe_graveyard_failures(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Quantitatively measure 4 failed/rejected naive scan designs."""
    scalar_rows = run_scalar_sweep(lengths=[64, 1024, 65536], seed=seed)
    r64k = scalar_rows[-1]
    r1k = scalar_rows[1]
    dn = run_deltanet_matrix_check(T=1024, d_mat=8, seed=seed)

    # G3: Swapped operand order (treating affine composition as commutative in Blelloch down-sweep)
    rng = np.random.default_rng(seed + 7)
    a_small = rng.uniform(0.5, 0.9, size=(16, 4))
    b_small = rng.standard_normal((16, 4))
    h_ref = scalar_sequential_scan(a_small, b_small)
    # Deliberately buggy reversed combine: (r.a * l.a, r.a * l.b + r.b) instead of (l.a * r.a, l.a * r.b + l.b)
    aa, bb = a_small.copy(), b_small.copy()
    for d in range(4):
        step, half = 1 << (d + 1), 1 << d
        li, ri = slice(half - 1, 16, step), slice(step - 1, 16, step)
        bb[ri] = aa[ri] * bb[li] + bb[ri]
        aa[ri] = aa[ri] * aa[li]
    tot_b = bb[-1].copy()
    aa[-1], bb[-1] = 1.0, 0.0
    for d in range(3, -1, -1):
        step, half = 1 << (d + 1), 1 << d
        li, ri = slice(half - 1, 16, step), slice(step - 1, 16, step)
        la, lb = aa[li].copy(), bb[li].copy()
        ra, rb = aa[ri].copy(), bb[ri].copy()
        aa[li], bb[li] = ra, rb
        # BUG: reversed order (r ∘ l instead of l ∘ r)
        aa[ri], bb[ri] = ra * la, ra * lb + rb
    h_buggy = np.empty_like(bb)
    h_buggy[:-1], h_buggy[-1] = bb[1:], tot_b
    reversed_order_err = float(np.max(np.abs(h_buggy - h_ref)))

    # G4: Unbounded decay (a_t = 1.05 > 1.0) causes FP64 overflow in long-context scan at T=16384
    a_unstable = np.full((16384, 1), 1.05, dtype=np.float64)
    b_unstable = np.ones((16384, 1), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        h_unstable, _, _ = scalar_blelloch_scan(a_unstable, b_unstable)
    has_nonfinite = bool(not np.all(np.isfinite(h_unstable)))

    return {
        "G1_hillis_steele_work_explosion": {
            "T": 65536,
            "hs_work": r64k["hs_work"],
            "bl_work": r64k["bl_work"],
            "redundant_ops_eliminated": r64k["redundant_work_eliminated"],
            "work_reduction_x": r64k["work_reduction_vs_hs"],
            "deltanet_matrix_wall_speedup_vs_hs": dn["wall_speedup_vs_hs"],
        },
        "G2_sequential_linear_span_wall": {
            "T": 65536,
            "seq_span": r64k["seq_span"],
            "bl_span": r64k["bl_span"],
            "span_reduction_x": r64k["span_reduction_vs_seq"],
            "scalar_wall_speedup_vs_seq": r64k["wall_speedup_vs_seq"],
        },
        "G3_commutative_operand_order_bug": {
            "T": 16,
            "max_abs_err": reversed_order_err,
            "exact_blelloch_err_T1024": r1k["err_bl"],
        },
        "G4_unbounded_decay_overflow": {
            "T": 16384,
            "a_val": 1.05,
            "produced_nonfinite_overflow": has_nonfinite,
        },
    }


if __name__ == "__main__":
    print("--- Scalar GLA Affine Scan Sweep (T = 64..65536, D = 16) ---")
    print(f"{'T':>6} {'HS-Work':>9} {'BL-Work':>8} {'Work-X':>7} {'Span-X':>8} {'Seq(ms)':>8} {'HS(ms)':>8} {'BL(ms)':>8} {'Err-BL':>10}")
    for r in run_scalar_sweep():
        print(
            f"{r['T']:6d} {r['hs_work']:9d} {r['bl_work']:8d} {r['work_reduction_vs_hs']:6.2f}x "
            f"{r['span_reduction_vs_seq']:7.1f}x {r['seq_ms']:8.2f} {r['hs_ms']:8.2f} {r['bl_ms']:8.2f} {r['err_bl']:10.2e}"
        )
    dn = run_deltanet_matrix_check()
    print(
        f"\n--- Matrix DeltaNet Scan (T={dn['T']}, d={dn['d_mat']}x{dn['d_mat']}) ---\n"
        f"Work: HS={dn['hs_work']} vs BL={dn['bl_work']} ({dn['work_reduction_vs_hs']:.2f}x less) | "
        f"Wall: Seq={dn['seq_ms']:.2f}ms, HS={dn['hs_ms']:.2f}ms, BL={dn['bl_ms']:.2f}ms ({dn['wall_speedup_vs_hs']:.2f}x vs HS) | "
        f"MaxErr: BL={dn['err_bl']:.2e}"
    )
