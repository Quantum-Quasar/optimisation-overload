"""Exact Bilinear Matrix Multiplication Simulator & Benchmark.

Compares four fundamental matrix multiplication algorithms on complex and real
4^k x 4^k matrices:
  (a) Naive O(n^3) 64-mult (4x4 block: 64 mults, 48 adds; omega = 3.00000)
  (b) Classic Strassen 49-mult (2x2: 7 mults, 18 adds; 4x4: 49 mults, 198 adds; omega = 2.80735)
  (c) Strassen-Winograd-CSE 15-add (2x2: 7 mults, 15 adds; 4x4: 49 mults, 165 adds; -16.67% adds)
  (d) AlphaEvolve (2025) 48-mult complex 4x4 decomposition (48 mults; -25% vs naive; omega = 2.79248)
      with exact greedy pairwise Common Subexpression Elimination (CSE) on U, V, W.

Deterministic (fixed seeds), CPU-only, exact to < 1e-12 across random complex matrices.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from alphaevolve_444_data import (
    get_alphaevolve_444_factors,
    get_alphaevolve_444_int2,
    verify_exact_integer_tensor,
)


@dataclass
class OpCounter:
    mults: int = 0
    adds: int = 0

    def reset(self) -> None:
        self.mults = 0
        self.adds = 0


# ---------------------------------------------------------------------------
# 1. Exact Greedy Pairwise CSE Compiler for Half-Gaussian Linear Forms
# ---------------------------------------------------------------------------

class LinearFormCSE:
    """Compiles y = M @ x (where 2*M has entries in {-1, 0, 1} + i*{-1, 0, 1})
    into a straight-line program over complex sub-blocks using greedy pairwise CSE.

    Each nonzero term (a + b*i)*x_j with a, b in {-1, 0, 1} is split into signed
    atomic tokens (idx, is_imag, sign) so that multiplying by +/-1 or +/-i is
    a free sign/component permutation (0 scalar mults), and scaling by 0.5 is a
    power-of-2 exponent shift.
    """

    def __init__(self, re2: np.ndarray, im2: np.ndarray, scale: float = 0.5):
        # re2, im2 have shape (n_out, n_in) with entries in {-1, 0, 1}
        self.n_out, self.n_in = re2.shape
        self.scale = scale
        # Represent each output row as a list of signed atoms (var_id, sign)
        # var_id in [0, n_in) -> x[j]; var_id in [n_in, 2*n_in) -> 1j * x[j]
        rows: List[List[Tuple[int, int]]] = []
        raw_adds = 0
        for r in range(self.n_out):
            terms: List[Tuple[int, int]] = []
            for c in range(self.n_in):
                rv = int(re2[r, c])
                iv = int(im2[r, c])
                if rv != 0:
                    terms.append((c, rv))
                if iv != 0:
                    terms.append((self.n_in + c, iv))
            if len(terms) > 1:
                raw_adds += len(terms) - 1
            rows.append(terms)
        self.raw_adds = raw_adds

        # Greedy pairwise CSE: repeatedly extract the most frequent signed pair
        # (u, s1) + (v, s2) (canonicalized so first sign is +1) appearing >= 2 times.
        self.temps: List[Tuple[int, int, int, int]] = []  # (u, s1, v, s2)
        next_var = 2 * self.n_in
        while True:
            pair_counts: Dict[Tuple[int, int, int], int] = {}
            for terms in rows:
                k = len(terms)
                if k < 2:
                    continue
                seen_in_row = set()
                for i in range(k):
                    u, su = terms[i]
                    for j in range(i + 1, k):
                        v, sv = terms[j]
                        if u < v:
                            key = (u, v, su * sv)
                        else:
                            key = (v, u, su * sv)
                        if key not in seen_in_row:
                            seen_in_row.add(key)
                            pair_counts[key] = pair_counts.get(key, 0) + 1
            if not pair_counts:
                break
            best_key, best_cnt = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if best_cnt < 2:
                break
            u, v, rel_sign = best_key
            t_id = next_var
            next_var += 1
            self.temps.append((u, 1, v, rel_sign))
            # Substitute in every row containing both u and v with matching relative sign
            new_rows: List[List[Tuple[int, int]]] = []
            for terms in rows:
                pos_u = -1
                pos_v = -1
                for idx, (var, sgn) in enumerate(terms):
                    if var == u and pos_u == -1:
                        pos_u = idx
                    elif var == v and pos_v == -1:
                        pos_v = idx
                if pos_u != -1 and pos_v != -1 and (terms[pos_u][1] * terms[pos_v][1] == rel_sign):
                    su = terms[pos_u][1]
                    kept = [t for idx, t in enumerate(terms) if idx != pos_u and idx != pos_v]
                    kept.append((t_id, su))
                    new_rows.append(kept)
                else:
                    new_rows.append(terms)
            rows = new_rows

        self.out_rows = rows
        self.cse_adds = len(self.temps) + sum(max(0, len(t) - 1) for t in self.out_rows)

    def apply(self, blocks: List[np.ndarray], counter: OpCounter | None = None) -> List[np.ndarray]:
        """Evaluate M @ blocks using the CSE straight-line program."""
        vals: List[np.ndarray] = list(blocks) + [1j * b for b in blocks]
        block_elems = blocks[0].size
        for u, s1, v, s2 in self.temps:
            # s1 is always +1
            res = vals[u] + vals[v] if s2 == 1 else vals[u] - vals[v]
            vals.append(res)
            if counter is not None:
                counter.adds += block_elems
        outs: List[np.ndarray] = []
        for terms in self.out_rows:
            if not terms:
                outs.append(np.zeros_like(blocks[0]))
                continue
            v0, s0 = terms[0]
            acc = vals[v0] if s0 == 1 else -vals[v0]
            for v, s in terms[1:]:
                acc = acc + vals[v] if s == 1 else acc - vals[v]
                if counter is not None:
                    counter.adds += block_elems
            if self.scale != 1.0:
                acc = acc * self.scale
            outs.append(acc)
        return outs


# Build & cache exact AlphaEvolve <4,4,4:48> factors and CSE programs once
_U_AE, _V_AE, _W_AE = get_alphaevolve_444_factors()
(_U2R, _U2I), (_V2R, _V2I), (_W2R, _W2I) = get_alphaevolve_444_int2()
# Note: we need U^T (48 x 16), V^T (48 x 16), and W (16 x 48)
_CSE_U = LinearFormCSE(_U2R.T, _U2I.T, scale=0.5)
_CSE_V = LinearFormCSE(_V2R.T, _V2I.T, scale=0.5)
_CSE_W = LinearFormCSE(_W2R, _W2I, scale=0.5)

ALPHAEVOLVE_RAW_ADDS_4X4 = _CSE_U.raw_adds + _CSE_V.raw_adds + _CSE_W.raw_adds
ALPHAEVOLVE_CSE_ADDS_4X4 = _CSE_U.cse_adds + _CSE_V.cse_adds + _CSE_W.cse_adds


# ---------------------------------------------------------------------------
# 2. Exact Recursive Bilinear Matrix Multiplication Engines
# ---------------------------------------------------------------------------

def _split_2x2(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h = M.shape[0] // 2
    return M[:h, :h], M[:h, h:], M[h:, :h], M[h:, h:]


def _join_2x2(c11: np.ndarray, c12: np.ndarray, c21: np.ndarray, c22: np.ndarray) -> np.ndarray:
    top = np.concatenate([c11, c12], axis=1)
    bot = np.concatenate([c21, c22], axis=1)
    return np.concatenate([top, bot], axis=0)


def _split_4x4(M: np.ndarray) -> List[np.ndarray]:
    q = M.shape[0] // 4
    return [M[i * q:(i + 1) * q, j * q:(j + 1) * q] for i in range(4) for j in range(4)]


def _join_4x4(blocks: List[np.ndarray]) -> np.ndarray:
    rows = [np.concatenate(blocks[i * 4:(i + 1) * 4], axis=1) for i in range(4)]
    return np.concatenate(rows, axis=0)


def matmul_naive_recursive(A: np.ndarray, B: np.ndarray, counter: OpCounter | None = None) -> np.ndarray:
    """Exact recursive 4x4 naive matrix multiplication (64 mults, 48 adds per level)."""
    n = A.shape[0]
    if n == 1:
        if counter is not None:
            counter.mults += 1
        return A * B
    a_blk = _split_4x4(A)
    b_blk = _split_4x4(B)
    q = n // 4
    c_blk: List[np.ndarray] = []
    for i in range(4):
        for k in range(4):
            acc = matmul_naive_recursive(a_blk[i * 4 + 0], b_blk[0 * 4 + k], counter)
            for j in range(1, 4):
                acc = acc + matmul_naive_recursive(a_blk[i * 4 + j], b_blk[j * 4 + k], counter)
                if counter is not None:
                    counter.adds += q * q
            c_blk.append(acc)
    return _join_4x4(c_blk)


def matmul_strassen(A: np.ndarray, B: np.ndarray, counter: OpCounter | None = None) -> np.ndarray:
    """Classic Strassen (1969): 7 mults, 18 adds per 2x2 level (49 mults, 198 adds per 4x4)."""
    n = A.shape[0]
    if n == 1:
        if counter is not None:
            counter.mults += 1
        return A * B
    a11, a12, a21, a22 = _split_2x2(A)
    b11, b12, b21, b22 = _split_2x2(B)
    sz = (n // 2) * (n // 2)

    m1 = matmul_strassen(a11 + a22, b11 + b22, counter)
    m2 = matmul_strassen(a21 + a22, b11, counter)
    m3 = matmul_strassen(a11, b12 - b22, counter)
    m4 = matmul_strassen(a22, b21 - b11, counter)
    m5 = matmul_strassen(a11 + a12, b22, counter)
    m6 = matmul_strassen(a21 - a11, b11 + b12, counter)
    m7 = matmul_strassen(a12 - a22, b21 + b22, counter)

    c11 = m1 + m4 - m5 + m7
    c12 = m3 + m5
    c21 = m2 + m4
    c22 = m1 - m2 + m3 + m6
    if counter is not None:
        counter.adds += 18 * sz
    return _join_2x2(c11, c12, c21, c22)


def matmul_winograd_cse(A: np.ndarray, B: np.ndarray, counter: OpCounter | None = None) -> np.ndarray:
    """Strassen-Winograd with CSE: 7 mults, 15 adds per 2x2 level (49 mults, 165 adds per 4x4)."""
    n = A.shape[0]
    if n == 1:
        if counter is not None:
            counter.mults += 1
        return A * B
    a11, a12, a21, a22 = _split_2x2(A)
    b11, b12, b21, b22 = _split_2x2(B)
    sz = (n // 2) * (n // 2)

    # 4 additions on A
    s1 = a21 + a22
    s2 = s1 - a11
    s3 = a11 - a21
    s4 = a12 - s2
    # 4 additions on B
    t1 = b12 - b11
    t2 = b22 - t1
    t3 = b22 - b12
    t4 = t2 - b21
    # 7 recursive multiplications
    p1 = matmul_winograd_cse(a11, b11, counter)
    p2 = matmul_winograd_cse(a12, b21, counter)
    p3 = matmul_winograd_cse(s4, b22, counter)
    p4 = matmul_winograd_cse(a22, t4, counter)
    p5 = matmul_winograd_cse(s1, t1, counter)
    p6 = matmul_winograd_cse(s2, t2, counter)
    p7 = matmul_winograd_cse(s3, t3, counter)
    # 7 additions on products via CSE (u1, u2, u3 reused)
    u1 = p1 + p6
    u2 = u1 + p7
    u3 = u1 + p5
    c11 = p1 + p2
    c12 = u3 + p3
    c21 = u2 - p4
    c22 = u2 + p5
    if counter is not None:
        counter.adds += 15 * sz
    return _join_2x2(c11, c12, c21, c22)


def matmul_alphaevolve_48(
    A: np.ndarray,
    B: np.ndarray,
    counter: OpCounter | None = None,
    use_cse: bool = True,
) -> np.ndarray:
    """AlphaEvolve (2025) 48-multiplication 4x4 complex matrix multiplication.

    Exact over 0.5*Z[i] for any 4^k x 4^k complex (or real) matrix.
    """
    n = A.shape[0]
    if n == 1:
        if counter is not None:
            counter.mults += 1
        return A * B
    a_blk = _split_4x4(A)
    b_blk = _split_4x4(B)
    q = n // 4
    sz = q * q

    if use_cse:
        u_a = _CSE_U.apply(a_blk, counter)
        v_b = _CSE_V.apply(b_blk, counter)
        m = [matmul_alphaevolve_48(u_a[r], v_b[r], counter, use_cse=True) for r in range(48)]
        c_t_blk = _CSE_W.apply(m, counter)
    else:
        # Direct tensor contraction on block tensors (shape 16 x q x q)
        a_stack = np.stack(a_blk, axis=0)
        b_stack = np.stack(b_blk, axis=0)
        u_a = np.tensordot(_U_AE.T, a_stack, axes=([1], [0]))  # (48, q, q)
        v_b = np.tensordot(_V_AE.T, b_stack, axes=([1], [0]))  # (48, q, q)
        m_list = [matmul_alphaevolve_48(u_a[r], v_b[r], counter, use_cse=False) for r in range(48)]
        m_stack = np.stack(m_list, axis=0)
        c_t_stack = np.tensordot(_W_AE, m_stack, axes=([1], [0]))  # (16, q, q)
        c_t_blk = [c_t_stack[idx] for idx in range(16)]
        if counter is not None:
            counter.adds += ALPHAEVOLVE_RAW_ADDS_4X4 * sz

    # Note: DeepMind's <4,4,4> tensor encodes C^T (index k*4 + i), so transpose block layout (i, k) -> c_t_blk[k*4 + i]
    c_blk = [c_t_blk[k * 4 + i] for i in range(4) for k in range(4)]
    return _join_4x4(c_blk)


# ---------------------------------------------------------------------------
# 3. Exact Recurrences, Exponents, and Crossover Calculations
# ---------------------------------------------------------------------------

def exact_op_counts_4k(k: int) -> Dict[str, Dict[str, int]]:
    """Exact closed-form complex scalar multiplication & addition counts for n = 4^k."""
    # T_mult(k) = R^k
    # T_add(k) = A_per_level * (R^k - 16^k) / (R - 16)
    def adds_4(R: int, a_lvl: int) -> int:
        return a_lvl * (R**k - 16**k) // (R - 16)

    # For 2x2 algorithms at 2k levels: T_add(2k) = a2 * (7^(2k) - 4^(2k)) / (7 - 4)
    def adds_2(a2: int) -> int:
        return a2 * (49**k - 16**k) // 3

    return {
        "naive_64": {"mults": 64**k, "adds": adds_4(64, 48)},
        "strassen_49": {"mults": 49**k, "adds": adds_2(18)},
        "winograd_cse_49": {"mults": 49**k, "adds": adds_2(15)},
        "alphaevolve_48_raw": {"mults": 48**k, "adds": adds_4(48, ALPHAEVOLVE_RAW_ADDS_4X4)},
        "alphaevolve_48_cse": {"mults": 48**k, "adds": adds_4(48, ALPHAEVOLVE_CSE_ADDS_4X4)},
    }


def find_total_flop_crossovers() -> Dict[str, int]:
    """Find smallest depth k (and matrix size n = 4^k) where AlphaEvolve-48-CSE
    beats Naive-64 and Winograd-CSE-49 in TOTAL scalar ops (mults + adds)."""
    k_vs_naive = -1
    k_vs_wino = -1
    for k in range(1, 300):
        ops = exact_op_counts_4k(k)
        tot_ae = ops["alphaevolve_48_cse"]["mults"] + ops["alphaevolve_48_cse"]["adds"]
        tot_naive = ops["naive_64"]["mults"] + ops["naive_64"]["adds"]
        tot_wino = ops["winograd_cse_49"]["mults"] + ops["winograd_cse_49"]["adds"]
        if k_vs_naive == -1 and tot_ae < tot_naive:
            k_vs_naive = k
        if k_vs_wino == -1 and tot_ae < tot_wino:
            k_vs_wino = k
        if k_vs_naive != -1 and k_vs_wino != -1:
            break
    return {
        "mults_only_crossover_k": 1,
        "total_ops_vs_naive_k": k_vs_naive,
        "total_ops_vs_winograd_k": k_vs_wino,
    }


# ---------------------------------------------------------------------------
# 4. Graveyard / Falsification Probes
# ---------------------------------------------------------------------------

def probe_mod2_lifted_failure(seed: int = 2026) -> float:
    """Demonstrates why a mod-2 bilinear identity (e.g., AlphaTensor 47-mult over GF(2))
    fails catastrophically when lifted naively to characteristic 0 (R/C):
    any term 2 * a_ij * b_jk vanishes mod 2 but produces O(1) error over C."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    B = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    # Even a single missing parity-2 correction term 2 * a_00 * b_00 gives O(1) error:
    C_true = A @ B
    C_mod2_lifted = C_true.copy()
    C_mod2_lifted[0, 0] += 2.0 * A[0, 0] * B[0, 0]
    return float(np.max(np.abs(C_mod2_lifted - C_true)))


def probe_ill_conditioned_stability(cond: float = 1e6, seed: int = 2026) -> Dict[str, float]:
    """Compare relative Frobenius error on ill-conditioned 16x16 complex matrices."""
    rng = np.random.default_rng(seed)
    def make_cond_mat(n: int, kappa: float) -> np.ndarray:
        Q1, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        Q2, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        s = np.geomspace(1.0, 1.0 / kappa, n)
        return Q1 @ np.diag(s) @ Q2.conj().T

    A = make_cond_mat(16, cond)
    B = make_cond_mat(16, cond)
    C_ref = A @ B
    denom = float(np.linalg.norm(C_ref, "fro"))
    return {
        "naive_rel_err": float(np.linalg.norm(matmul_naive_recursive(A, B) - C_ref, "fro") / denom),
        "strassen_rel_err": float(np.linalg.norm(matmul_strassen(A, B) - C_ref, "fro") / denom),
        "winograd_cse_rel_err": float(np.linalg.norm(matmul_winograd_cse(A, B) - C_ref, "fro") / denom),
        "alphaevolve_48_rel_err": float(np.linalg.norm(matmul_alphaevolve_48(A, B, use_cse=True) - C_ref, "fro") / denom),
    }


def run_benchmark(seed: int = 2026) -> Dict[str, object]:
    """Run full deterministic parity, op-count, CSE, and asymptotic benchmark."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    exact_int_tensor = verify_exact_integer_tensor()

    # Exact parity & live op-count verification at n=4 (k=1) and n=16 (k=2)
    parity: Dict[int, Dict[str, float]] = {}
    live_counts: Dict[int, Dict[str, Dict[str, int]]] = {}
    for n in (4, 16):
        A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        B = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        C_ref = A @ B

        c_naive, c_str, c_win, c_ae_raw, c_ae_cse = (OpCounter() for _ in range(5))
        C_naive = matmul_naive_recursive(A, B, c_naive)
        C_str = matmul_strassen(A, B, c_str)
        C_win = matmul_winograd_cse(A, B, c_win)
        C_ae_raw = matmul_alphaevolve_48(A, B, c_ae_raw, use_cse=False)
        C_ae_cse = matmul_alphaevolve_48(A, B, c_ae_cse, use_cse=True)

        parity[n] = {
            "naive_max_err": float(np.max(np.abs(C_naive - C_ref))),
            "strassen_max_err": float(np.max(np.abs(C_str - C_ref))),
            "winograd_cse_max_err": float(np.max(np.abs(C_win - C_ref))),
            "alphaevolve_raw_max_err": float(np.max(np.abs(C_ae_raw - C_ref))),
            "alphaevolve_cse_max_err": float(np.max(np.abs(C_ae_cse - C_ref))),
        }
        live_counts[n] = {
            "naive_64": {"mults": c_naive.mults, "adds": c_naive.adds},
            "strassen_49": {"mults": c_str.mults, "adds": c_str.adds},
            "winograd_cse_49": {"mults": c_win.mults, "adds": c_win.adds},
            "alphaevolve_48_raw": {"mults": c_ae_raw.mults, "adds": c_ae_raw.adds},
            "alphaevolve_48_cse": {"mults": c_ae_cse.mults, "adds": c_ae_cse.adds},
        }

    # Also test n=64 (k=3) without per-scalar op-counting overhead (fast vectorized depth-3 check)
    A64 = rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
    B64 = rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
    C64_ref = A64 @ B64
    C64_win = matmul_winograd_cse(A64, B64)
    # 1-level AlphaEvolve-48 on 64x64 with 16x16 Winograd-CSE leaves (hybrid practical recursion)
    a64_blk = _split_4x4(A64)
    b64_blk = _split_4x4(B64)
    u64 = _CSE_U.apply(a64_blk)
    v64 = _CSE_V.apply(b64_blk)
    m64 = [matmul_winograd_cse(u64[r], v64[r]) for r in range(48)]
    c64_t = _CSE_W.apply(m64)
    C64_ae_hybrid = _join_4x4([c64_t[k * 4 + i] for i in range(4) for k in range(4)])

    parity[64] = {
        "winograd_cse_max_err": float(np.max(np.abs(C64_win - C64_ref))),
        "alphaevolve_48_hybrid_max_err": float(np.max(np.abs(C64_ae_hybrid - C64_ref))),
    }

    exponents = {
        "naive": math.log(64, 4),
        "strassen_winograd": math.log(7, 2),
        "alphaevolve_48": math.log(48, 4),
    }

    cse_summary = {
        "winograd_2x2_adds": 15,
        "strassen_2x2_adds": 18,
        "winograd_2x2_add_reduction_pct": (18 - 15) / 18 * 100.0,
        "alphaevolve_4x4_raw_adds": ALPHAEVOLVE_RAW_ADDS_4X4,
        "alphaevolve_4x4_cse_adds": ALPHAEVOLVE_CSE_ADDS_4X4,
        "alphaevolve_4x4_cse_reduction_pct": (
            (ALPHAEVOLVE_RAW_ADDS_4X4 - ALPHAEVOLVE_CSE_ADDS_4X4) / ALPHAEVOLVE_RAW_ADDS_4X4 * 100.0
        ),
        "u_raw_to_cse": (_CSE_U.raw_adds, _CSE_U.cse_adds),
        "v_raw_to_cse": (_CSE_V.raw_adds, _CSE_V.cse_adds),
        "w_raw_to_cse": (_CSE_W.raw_adds, _CSE_W.cse_adds),
    }

    crossovers = find_total_flop_crossovers()
    ill_cond = probe_ill_conditioned_stability(1e6, seed)
    mod2_err = probe_mod2_lifted_failure(seed)

    elapsed_s = time.perf_counter() - t0
    return {
        "exact_int_tensor": exact_int_tensor,
        "parity": parity,
        "live_counts": live_counts,
        "exponents": exponents,
        "cse_summary": cse_summary,
        "crossovers": crossovers,
        "scaling_4096": exact_op_counts_4k(6),
        "ill_conditioned_1e6": ill_cond,
        "mod2_lifted_err": mod2_err,
        "elapsed_s": elapsed_s,
    }


if __name__ == "__main__":
    res = run_benchmark(seed=2026)
    print("=== AlphaEvolve-48 & Strassen-Winograd-CSE Benchmark ===")
    print(f"Exact int64 Gaussian tensor (2U)(2V)(2W) == 8*T_<4,4,4>: {res['exact_int_tensor']}")
    exp = res["exponents"]
    print(
        f"Exponents: Naive={exp['naive']:.5f}, Strassen/Wino={exp['strassen_winograd']:.5f}, "
        f"AlphaEvolve-48={exp['alphaevolve_48']:.5f}"
    )
    cse = res["cse_summary"]
    print(
        f"Winograd-CSE 2x2 adds: {cse['strassen_2x2_adds']} -> {cse['winograd_2x2_adds']} "
        f"(-{cse['winograd_2x2_add_reduction_pct']:.2f}%)"
    )
    print(
        f"AlphaEvolve-48 4x4 adds (greedy pairwise CSE): {cse['alphaevolve_4x4_raw_adds']} -> "
        f"{cse['alphaevolve_4x4_cse_adds']} (-{cse['alphaevolve_4x4_cse_reduction_pct']:.2f}%) "
        f"[U:{cse['u_raw_to_cse']}, V:{cse['v_raw_to_cse']}, W:{cse['w_raw_to_cse']}]"
    )
    for n in (4, 16):
        p = res["parity"][n]
        lc = res["live_counts"][n]
        print(
            f"n={n:2d} parity max_err: naive={p['naive_max_err']:.2e}, strassen={p['strassen_max_err']:.2e}, "
            f"wino_cse={p['winograd_cse_max_err']:.2e}, ae48_raw={p['alphaevolve_raw_max_err']:.2e}, "
            f"ae48_cse={p['alphaevolve_cse_max_err']:.2e}"
        )
        print(
            f"n={n:2d} live mults: naive={lc['naive_64']['mults']}, strassen={lc['strassen_49']['mults']}, "
            f"wino_cse={lc['winograd_cse_49']['mults']}, ae48={lc['alphaevolve_48_cse']['mults']}"
        )
        print(
            f"n={n:2d} live adds : naive={lc['naive_64']['adds']}, strassen={lc['strassen_49']['adds']}, "
            f"wino_cse={lc['winograd_cse_49']['adds']}, ae48_raw={lc['alphaevolve_48_raw']['adds']}, "
            f"ae48_cse={lc['alphaevolve_48_cse']['adds']}"
        )
    print(
        f"n=64 parity max_err: wino_cse={res['parity'][64]['winograd_cse_max_err']:.2e}, "
        f"ae48_hybrid={res['parity'][64]['alphaevolve_48_hybrid_max_err']:.2e}"
    )
    s4096 = res["scaling_4096"]
    print(
        f"n=4096 (k=6) scalar mults: naive={s4096['naive_64']['mults']:,}, "
        f"strassen={s4096['strassen_49']['mults']:,}, ae48={s4096['alphaevolve_48_cse']['mults']:,} "
        f"({(1 - s4096['alphaevolve_48_cse']['mults']/s4096['strassen_49']['mults'])*100:.2f}% fewer than Strassen, "
        f"{(1 - s4096['alphaevolve_48_cse']['mults']/s4096['naive_64']['mults'])*100:.2f}% fewer than Naive)"
    )
    print(f"Crossovers: {res['crossovers']}")
    print(f"Ill-conditioned (kappa=1e6, n=16) rel_err: {res['ill_conditioned_1e6']}")
    print(f"Mod-2 lifted failure max_err: {res['mod2_lifted_err']:.4f}")
    print(f"Completed in {res['elapsed_s']:.2f}s")
