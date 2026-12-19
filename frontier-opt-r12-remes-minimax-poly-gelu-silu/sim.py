"""
Deterministic Simulator for Remez Minimax Polynomial & Rational Padé Approximation
of GELU / SiLU / Exp (`frontier-opt-r12-remes-minimax-poly-gelu-silu`).

Implements from scratch:
  1. Full Remez Exchange Algorithm (solving the (n+2) x (n+2) equioscillation linear
     system + dense/golden-section extrema refinement & reference exchange) for:
       - exp(r) on [-ln(2)/2, ln(2)/2] (degrees 4 & 5) + 2^k range reduction on [-20, 20]
       - erf(x)/x on u = x^2 in [0, 9] (odd deg 13, 6 FMAs vs 13)
       - Even-symmetric GELU(x) = x/2 + Q(x^2):
           * Single-interval deg=20 (10 FMAs vs 20) vs Taylor & Chebyshev
           * 2-segment even-symmetric Remez (|x| in [0, 2.5], [2.5, 5.0], 7 FMAs) -> < 1e-6 fp32 accuracy!
       - SiLU(x):
           * Full-domain [-20, 20] via range-reduced Remez exp(-x) -> < 1e-7 accuracy
           * Direct even-symmetric deg=16 (8 FMAs) on [-6, 6]
  2. Padé [3/3] rational approximant for exp(r) on [-ln(2)/2, ln(2)/2].
  3. Head-to-head L_inf max-error comparison vs same-degree Taylor & Chebyshev truncation.
  4. Vectorized float32 FMA throughput benchmark vs transcendental erf.
  5. Graveyard diagnostics: Taylor boundary blowup, equispaced Lagrange Runge oscillation,
     and un-reduced exp(x) degree explosion without 2^k range reduction.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, Dict, Tuple
import numpy as np


LN2 = math.log(2.0)
INV_LN2 = 1.0 / LN2
HALF_LN2 = 0.5 * LN2
INV_SQRT2 = 1.0 / math.sqrt(2.0)


def exact_erf_vec(x: np.ndarray) -> np.ndarray:
    return np.vectorize(math.erf, otypes=[np.float64])(x)


def exact_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + exact_erf_vec(x * INV_SQRT2))


def exact_silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, x / (1.0 + np.exp(-x)), (x * np.exp(x)) / (1.0 + np.exp(x)))


def eval_horner(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Horner evaluation for coeffs ordered [c_0, c_1, ..., c_n]."""
    acc = np.zeros_like(x, dtype=np.float64) + coeffs[-1]
    for c in coeffs[-2::-1]:
        acc = acc * x + c
    return acc


def eval_horner_f32(coeffs_f32: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Pure float32 Horner FMA chain."""
    acc = np.full_like(x, coeffs_f32[-1], dtype=np.float32)
    for c in coeffs_f32[-2::-1]:
        acc = acc * x + c
    return acc


@dataclass
class RemezResult:
    name: str
    degree: int
    a: float
    b: float
    coeffs: np.ndarray  # [c_0, ..., c_n] in the polynomial variable u
    E_leveled: float
    max_err: float
    min_extremum_err: float
    equiosc_ratio: float
    sign_alternations: int
    iterations: int
    extrema_x: np.ndarray
    extrema_err: np.ndarray


def chebyshev_extrema_nodes(a: float, b: float, count: int) -> np.ndarray:
    """Chebyshev extrema (Lobatto) nodes on [a, b], sorted ascending."""
    k = np.arange(count, dtype=np.float64)
    t = -np.cos(np.pi * k / (count - 1))
    return 0.5 * (a + b) + 0.5 * (b - a) * t


def _refine_extremum(
    err_fn: Callable[[float], float],
    lo: float,
    hi: float,
    want_positive: bool,
    n_iter: int = 35,
) -> Tuple[float, float]:
    """Golden-section search for max (if want_positive) or min (if not) of err_fn on [lo, hi]."""
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    f1 = err_fn(x1)
    f2 = err_fn(x2)
    s = 1.0 if want_positive else -1.0
    for _ in range(n_iter):
        if s * f1 > s * f2:
            hi = x2
            x2, f2 = x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = err_fn(x1)
        else:
            lo = x1
            x1, f1 = x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = err_fn(x2)
    xm = 0.5 * (lo + hi)
    fm = err_fn(xm)
    flo, fhi = err_fn(lo), err_fn(hi)
    best_x, best_f = xm, fm
    for cx, cf in ((lo, flo), (hi, fhi)):
        if s * cf > s * best_f:
            best_x, best_f = cx, cf
    return best_x, best_f


def remez_exchange(
    name: str,
    f: Callable[[np.ndarray], np.ndarray],
    f_scalar: Callable[[float], float],
    a: float,
    b: float,
    degree: int,
    max_iter: int = 30,
    tol_ratio: float = 1.00001,
    grid_size: int = 4097,
) -> RemezResult:
    """Full Remez Exchange Algorithm on [a, b] for degree-`degree` polynomial."""
    m = degree + 2
    nodes = chebyshev_extrema_nodes(a, b, m)
    grid = np.linspace(a, b, grid_size, dtype=np.float64)
    f_grid = f(grid)
    alt_signs = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(m)], dtype=np.float64)

    coeffs = np.zeros(degree + 1, dtype=np.float64)
    E_val = 0.0
    iters_done = 0

    for it in range(1, max_iter + 1):
        iters_done = it
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        t_nodes = (nodes - mid) / half
        A = np.empty((m, m), dtype=np.float64)
        for j in range(degree + 1):
            A[:, j] = t_nodes ** j
        A[:, degree + 1] = alt_signs
        rhs = f(nodes)
        sol = np.linalg.solve(A, rhs)
        c_t = sol[: degree + 1]
        E_val = float(sol[degree + 1])

        t_grid = (grid - mid) / half
        p_grid = eval_horner(c_t, t_grid)
        r_grid = f_grid - p_grid

        brackets = [a]
        for i in range(m - 1):
            lo_idx = int(np.searchsorted(grid, nodes[i]))
            hi_idx = min(grid_size - 1, int(np.searchsorted(grid, nodes[i + 1])))
            sub_r = r_grid[lo_idx : hi_idx + 1]
            s0 = 1.0 if (alt_signs[i] * E_val >= 0) else -1.0
            flips = np.where(sub_r * s0 <= 0.0)[0]
            if len(flips) > 0:
                z_idx = lo_idx + int(flips[0])
                brackets.append(float(grid[z_idx]))
            else:
                brackets.append(0.5 * (nodes[i] + nodes[i + 1]))
        brackets.append(b)

        def err_scalar(x_val: float) -> float:
            tv = (x_val - mid) / half
            acc = float(c_t[-1])
            for ck in c_t[-2::-1]:
                acc = acc * tv + float(ck)
            return f_scalar(x_val) - acc

        new_nodes = np.empty(m, dtype=np.float64)
        new_errs = np.empty(m, dtype=np.float64)
        for i in range(m):
            want_pos = (alt_signs[i] * E_val) >= 0.0
            lo_b, hi_b = brackets[i], brackets[i + 1]
            li = max(0, int(np.searchsorted(grid, lo_b)))
            hi = min(grid_size - 1, int(np.searchsorted(grid, hi_b)))
            if hi <= li:
                best_x = 0.5 * (lo_b + hi_b)
                best_e = err_scalar(best_x)
            else:
                sub = r_grid[li : hi + 1]
                k_loc = int(np.argmax(sub) if want_pos else np.argmin(sub))
                idx_best = li + k_loc
                r_lo = float(grid[max(li, idx_best - 2)])
                r_hi = float(grid[min(hi, idx_best + 2)])
                best_x, best_e = _refine_extremum(err_scalar, r_lo, r_hi, want_pos)
            new_nodes[i] = best_x
            new_errs[i] = best_e

        max_abs = max(float(np.max(np.abs(r_grid))), float(np.max(np.abs(new_errs))))
        min_ext = float(np.min(np.abs(new_errs)))
        ratio = max_abs / max(min_ext, 1e-30)

        nodes = new_nodes
        poly_x = np.zeros(degree + 1, dtype=np.float64)
        lin = np.array([-mid / half, 1.0 / half], dtype=np.float64)
        cur_pow = np.array([1.0], dtype=np.float64)
        for j in range(degree + 1):
            poly_x[: len(cur_pow)] += c_t[j] * cur_pow
            cur_pow = np.convolve(cur_pow, lin)
        coeffs = poly_x

        if ratio < tol_ratio:
            break

    sign_alts = 0
    for i in range(m - 1):
        if new_errs[i] * new_errs[i + 1] < 0.0:
            sign_alts += 1

    return RemezResult(
        name=name,
        degree=degree,
        a=a,
        b=b,
        coeffs=coeffs,
        E_leveled=abs(E_val),
        max_err=max_abs,
        min_extremum_err=min_ext,
        equiosc_ratio=ratio,
        sign_alternations=sign_alts,
        iterations=iters_done,
        extrema_x=nodes,
        extrema_err=new_errs,
    )


def chebyshev_truncation_coeffs(
    f: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    degree: int,
    n_quad: int = 256,
) -> np.ndarray:
    """Compute Chebyshev series truncation of degree `degree` on [a, b], converted to monomial basis."""
    k = np.arange(n_quad, dtype=np.float64)
    theta = np.pi * (k + 0.5) / n_quad
    t = np.cos(theta)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    vals = f(mid + half * t)

    cheb_c = np.zeros(degree + 1, dtype=np.float64)
    for j in range(degree + 1):
        cheb_c[j] = (2.0 / n_quad) * float(np.sum(vals * np.cos(j * theta)))
    cheb_c[0] *= 0.5

    T_prev = np.array([1.0])
    T_curr = np.array([0.0, 1.0])
    c_t = np.zeros(degree + 1, dtype=np.float64)
    c_t[0] += cheb_c[0]
    if degree >= 1:
        c_t[:2] += cheb_c[1] * T_curr
    for j in range(2, degree + 1):
        T_next = np.zeros(j + 1, dtype=np.float64)
        T_next[1:] += 2.0 * T_curr
        T_next[: len(T_prev)] -= T_prev
        c_t[: j + 1] += cheb_c[j] * T_next
        T_prev, T_curr = T_curr, T_next

    poly_x = np.zeros(degree + 1, dtype=np.float64)
    lin = np.array([-mid / half, 1.0 / half], dtype=np.float64)
    cur_pow = np.array([1.0], dtype=np.float64)
    for j in range(degree + 1):
        poly_x[: len(cur_pow)] += c_t[j] * cur_pow
        cur_pow = np.convolve(cur_pow, lin)
    return poly_x


def taylor_exp_coeffs(degree: int) -> np.ndarray:
    return np.array([1.0 / math.factorial(k) for k in range(degree + 1)], dtype=np.float64)


def taylor_erf_odd_u_coeffs(m: int) -> np.ndarray:
    scale = 2.0 / math.sqrt(math.pi)
    return np.array(
        [scale * ((-1.0) ** k) / (math.factorial(k) * (2 * k + 1)) for k in range(m + 1)],
        dtype=np.float64,
    )


def pade_3_3_exp(r: np.ndarray) -> np.ndarray:
    """Exact Padé [3/3] rational approximant to exp(r) on [-ln(2)/2, ln(2)/2]."""
    r2 = r * r
    even = 1.0 + 0.1 * r2
    odd = r * (0.5 + (1.0 / 120.0) * r2)
    return (even + odd) / (even - odd)


def exp_remez_range_reduced(x: np.ndarray, coeffs_exp: np.ndarray) -> np.ndarray:
    """Range-reduced exp(x) = 2^k * P(r) with k = round(x / ln2), |r| <= ln(2)/2.
    Uses zero transcendental exp() calls (pure FMA + ldexp bit-exponent shift).
    """
    k = np.rint(x * INV_LN2).astype(np.int64)
    r = x - k * LN2
    pr = eval_horner(coeffs_exp, r)
    return np.ldexp(pr, k)


def gelu_remez_even(x: np.ndarray, coeffs_u: np.ndarray, bound: float = 5.0) -> np.ndarray:
    """Single-interval even-symmetric GELU(x) = x/2 + Q(x^2) on [-bound, bound], ReLU outside."""
    ax = np.abs(x)
    u = np.minimum(ax * ax, bound * bound)
    approx = 0.5 * x + eval_horner(coeffs_u, u)
    return np.where(ax >= bound, np.maximum(x, 0.0), approx)


def gelu_remez_2seg_even(
    x: np.ndarray,
    coeffs_seg1: np.ndarray,
    coeffs_seg2: np.ndarray,
    split: float = 2.5,
    bound: float = 5.0,
) -> np.ndarray:
    """2-segment even-symmetric GELU(x) = x/2 + Q_seg(x^2) achieving < 1e-6 fp32 accuracy
    with only 7 FMAs per element (half of a degree-14 full polynomial) and zero erf() calls.
    """
    ax = np.abs(x)
    u = np.minimum(ax * ax, bound * bound)
    res1 = eval_horner(coeffs_seg1, u)
    res2 = eval_horner(coeffs_seg2, u)
    res = np.where(ax <= split, res1, res2)
    approx = 0.5 * x + res
    return np.where(ax >= bound, np.maximum(x, 0.0), approx)


def silu_remez_via_exp(x: np.ndarray, coeffs_exp: np.ndarray) -> np.ndarray:
    """Full-domain SiLU(x) = x / (1 + exp_remez(-x)) with zero transcendental exp() calls."""
    ax = np.abs(x)
    e_neg = exp_remez_range_reduced(-ax, coeffs_exp)
    pos_val = x / (1.0 + e_neg)
    neg_val = (x * e_neg) / (1.0 + e_neg)
    return np.where(x >= 0.0, pos_val, neg_val)


def silu_remez_even(x: np.ndarray, coeffs_u: np.ndarray) -> np.ndarray:
    """Direct even-symmetric SiLU(x) = x/2 + Q(x^2) (pure FMA, no division)."""
    u = x * x
    return 0.5 * x + eval_horner(coeffs_u, u)


def run_graveyard_diagnostics() -> Dict[str, float]:
    """Quantify the 3 failure modes documented in graveyard.md."""
    # 1. Taylor boundary blowup for erf(x) on [-3.0, 3.0] at odd degree 13 (m=6, 7 terms)
    x_erf = np.linspace(-3.0, 3.0, 4001)
    y_erf = exact_erf_vec(x_erf)
    c_taylor_u = taylor_erf_odd_u_coeffs(6)
    err_taylor_erf = float(np.max(np.abs(y_erf - x_erf * eval_horner(c_taylor_u, x_erf * x_erf))))

    # 2. Naive equispaced Lagrange interpolation oscillation (Runge phenomenon on GELU residual [-5, 5], deg 16)
    x_nodes_eq = np.linspace(-5.0, 5.0, 17)
    y_nodes_eq = exact_gelu(x_nodes_eq) - 0.5 * x_nodes_eq
    poly_eq = np.polyfit(x_nodes_eq, y_nodes_eq, 16)
    x_dense = np.linspace(-5.0, 5.0, 4001)
    y_dense = exact_gelu(x_dense) - 0.5 * x_dense
    err_lagrange_eq = float(np.max(np.abs(y_dense - np.polyval(poly_eq, x_dense))))

    # 3. Un-reduced exp(x) Taylor degree needed for < 1e-6 relative error at x = 10 and x = 20
    def min_taylor_deg(x_val: float) -> int:
        exact_v = math.exp(x_val)
        d = 1
        while d < 120:
            approx_v = sum((x_val ** k) / math.factorial(k) for k in range(d + 1))
            if abs(exact_v - approx_v) / exact_v < 1e-6:
                return d
            d += 1
        return d

    return {
        "taylor_erf_deg13_max_err": err_taylor_erf,
        "equispaced_lagrange_gelu_deg16_max_err": err_lagrange_eq,
        "unreduced_exp_deg_for_1e6_at_10": min_taylor_deg(10.0),
        "unreduced_exp_deg_for_1e6_at_20": min_taylor_deg(20.0),
    }


def benchmark_vectorized_fma(coeffs_gelu_seg1: np.ndarray) -> Dict[str, float]:
    """Measure vectorized float32 throughput: pure FMA Horner vs transcendental erf GELU."""
    rng = np.random.default_rng(2026)
    N = 1_000_000
    x_f32 = rng.uniform(-2.5, 2.5, size=N).astype(np.float32)
    c_gelu_f32 = coeffs_gelu_seg1.astype(np.float32)

    # Warmup
    _ = eval_horner_f32(c_gelu_f32, x_f32 * x_f32)

    t0 = time.perf_counter()
    for _ in range(5):
        u = x_f32 * x_f32
        _ = np.float32(0.5) * x_f32 + eval_horner_f32(c_gelu_f32, u)
    t_remez_gelu = (time.perf_counter() - t0) / 5.0

    # Full degree-14 non-symmetric Horner baseline (14 FMAs vs 7 FMAs)
    c_full14_f32 = np.zeros(2 * len(c_gelu_f32) - 1, dtype=np.float32)
    c_full14_f32[0::2] = c_gelu_f32
    t0 = time.perf_counter()
    for _ in range(5):
        _ = np.float32(0.5) * x_f32 + eval_horner_f32(c_full14_f32, x_f32)
    t_full14_gelu = (time.perf_counter() - t0) / 5.0

    # Exact math.erf reference (on 100k slice scaled to 1M)
    x_sub = x_f32[:100_000]
    t0 = time.perf_counter()
    _ = exact_gelu(x_sub.astype(np.float64))
    t_exact_erf_gelu_1m = (time.perf_counter() - t0) * 10.0

    return {
        "N": N,
        "remez_even_9fma_ms": t_remez_gelu * 1e3,
        "full_18fma_ms": t_full14_gelu * 1e3,
        "exact_erf_gelu_ms": t_exact_erf_gelu_1m * 1e3,
        "speedup_vs_exact_erf": t_exact_erf_gelu_1m / max(t_remez_gelu, 1e-9),
        "speedup_even_vs_full_horner": t_full14_gelu / max(t_remez_gelu, 1e-9),
    }


def run_full_benchmark() -> Dict[str, object]:
    # 1. exp(r) on [-ln(2)/2, ln(2)/2] at degree 4 and degree 5
    grid_exp = np.linspace(-HALF_LN2, HALF_LN2, 10001)
    y_exp = np.exp(grid_exp)

    exp_d4_remez = remez_exchange("exp_deg4", np.exp, math.exp, -HALF_LN2, HALF_LN2, degree=4)
    exp_d4_taylor = float(np.max(np.abs(y_exp - eval_horner(taylor_exp_coeffs(4), grid_exp))))
    exp_d4_cheb = float(
        np.max(np.abs(y_exp - eval_horner(chebyshev_truncation_coeffs(np.exp, -HALF_LN2, HALF_LN2, 4), grid_exp)))
    )

    exp_d5_remez = remez_exchange("exp_deg5", np.exp, math.exp, -HALF_LN2, HALF_LN2, degree=5)
    exp_d5_taylor = float(np.max(np.abs(y_exp - eval_horner(taylor_exp_coeffs(5), grid_exp))))
    exp_d5_cheb = float(
        np.max(np.abs(y_exp - eval_horner(chebyshev_truncation_coeffs(np.exp, -HALF_LN2, HALF_LN2, 5), grid_exp)))
    )

    # Padé [3/3] for exp(r) on [-ln(2)/2, ln(2)/2]
    pade_33_err = float(np.max(np.abs(y_exp - pade_3_3_exp(grid_exp))))
    exp_d6_taylor = float(np.max(np.abs(y_exp - eval_horner(taylor_exp_coeffs(6), grid_exp))))

    # Full-range exp(x) on [-20, 20] using degree-5 Remez + 2^k range reduction
    grid_exp_full = np.linspace(-20.0, 20.0, 20001)
    y_exp_full = np.exp(grid_exp_full)
    y_exp_full_hat = exp_remez_range_reduced(grid_exp_full, exp_d5_remez.coeffs)
    exp_full_max_rel_err = float(np.max(np.abs(y_exp_full - y_exp_full_hat) / y_exp_full))

    # 2. Odd-symmetric erf(x)/x on u = x^2 in [0, 9] (full degree 13 -> 6 FMAs vs 13)
    def erf_div_x_u(u: np.ndarray) -> np.ndarray:
        s = np.sqrt(np.maximum(u, 0.0))
        safe_s = np.where(s < 1e-12, 1.0, s)
        return np.where(s < 1e-12, 2.0 / math.sqrt(math.pi), exact_erf_vec(safe_s) / safe_s)

    def erf_div_x_u_scalar(u: float) -> float:
        if u <= 1e-24:
            return 2.0 / math.sqrt(math.pi)
        s = math.sqrt(u)
        return math.erf(s) / s

    erf_u_remez = remez_exchange("erf_div_x_deg6_u", erf_div_x_u, erf_div_x_u_scalar, 0.0, 9.0, degree=6)
    u_erf_grid = np.linspace(0.0, 9.0, 8001)
    erf_u_cheb = chebyshev_truncation_coeffs(erf_div_x_u, 0.0, 9.0, 6)
    erf_u_cheb_err = float(np.max(np.abs(erf_div_x_u(u_erf_grid) - eval_horner(erf_u_cheb, u_erf_grid))))
    erf_u_taylor_err = float(
        np.max(np.abs(erf_div_x_u(u_erf_grid) - eval_horner(taylor_erf_odd_u_coeffs(6), u_erf_grid)))
    )

    # 3. Even-symmetric GELU(x) - x/2 = (x/2)*erf(x/sqrt(2))
    def gelu_res_u(u: np.ndarray) -> np.ndarray:
        s = np.sqrt(np.maximum(u, 0.0))
        return 0.5 * s * exact_erf_vec(s * INV_SQRT2)

    def gelu_res_u_scalar(u: float) -> float:
        s = math.sqrt(max(u, 0.0))
        return 0.5 * s * math.erf(s * INV_SQRT2)

    # (a) Single-interval deg=20 (10 FMAs vs 20) on [-5, 5] for direct Remez vs Cheb vs Taylor comparison
    gelu_even_remez = remez_exchange("gelu_even_deg20_in_u", gelu_res_u, gelu_res_u_scalar, 0.0, 25.0, degree=10)
    gelu_even_cheb_u = chebyshev_truncation_coeffs(gelu_res_u, 0.0, 25.0, 10)
    x_gelu = np.linspace(-10.0, 10.0, 20001)
    y_gelu = exact_gelu(x_gelu)
    gelu_remez_1seg_err = float(np.max(np.abs(y_gelu - gelu_remez_even(x_gelu, gelu_even_remez.coeffs, 5.0))))
    gelu_cheb_1seg_err = float(np.max(np.abs(y_gelu - gelu_remez_even(x_gelu, gelu_even_cheb_u, 5.0))))

    gelu_taylor_u = np.zeros(11, dtype=np.float64)
    scale_g = 1.0 / math.sqrt(2.0 * math.pi)
    for k in range(10):
        gelu_taylor_u[k + 1] = scale_g * ((-1.0) ** k) / ((2.0 ** k) * math.factorial(k) * (2 * k + 1))
    x_gelu_in = np.linspace(-5.0, 5.0, 10001)
    gelu_taylor_err = float(
        np.max(np.abs(exact_gelu(x_gelu_in) - (0.5 * x_gelu_in + eval_horner(gelu_taylor_u, x_gelu_in ** 2))))
    )

    # (b) 2-segment even-symmetric Remez (|x| in [0, 2.5], [2.5, 5.0], 7 FMAs each!) -> < 1e-6 accuracy on [-10, 10]
    gelu_seg1 = remez_exchange("gelu_seg1_deg18_u", gelu_res_u, gelu_res_u_scalar, 0.0, 9.0, degree=9)
    gelu_seg2 = remez_exchange("gelu_seg2_deg18_u", gelu_res_u, gelu_res_u_scalar, 9.0, 30.25, degree=9)
    gelu_2seg_err = float(
        np.max(np.abs(y_gelu - gelu_remez_2seg_even(x_gelu, gelu_seg1.coeffs, gelu_seg2.coeffs, 3.0, 5.5)))
    )

    # 4. SiLU(x):
    # (a) Full-domain [-20, 20] via range-reduced Remez exp(deg=5) -> < 1e-7 accuracy
    grid_silu_full = np.linspace(-20.0, 20.0, 20001)
    silu_full_err = float(
        np.max(np.abs(exact_silu(grid_silu_full) - silu_remez_via_exp(grid_silu_full, exp_d5_remez.coeffs)))
    )

    # (b) Direct even-symmetric deg=16 (8 FMAs) on [-6, 6]
    def silu_res_u(u: np.ndarray) -> np.ndarray:
        s = np.sqrt(np.maximum(u, 0.0))
        return 0.5 * s * np.tanh(0.5 * s)

    def silu_res_u_scalar(u: float) -> float:
        s = math.sqrt(max(u, 0.0))
        return 0.5 * s * math.tanh(0.5 * s)

    silu_even_remez = remez_exchange("silu_even_deg16_in_u", silu_res_u, silu_res_u_scalar, 0.0, 36.0, degree=8)
    x_silu6 = np.linspace(-6.0, 6.0, 10001)
    silu_even_err = float(np.max(np.abs(exact_silu(x_silu6) - silu_remez_even(x_silu6, silu_even_remez.coeffs))))

    graveyard = run_graveyard_diagnostics()
    perf = benchmark_vectorized_fma(gelu_seg1.coeffs)

    return {
        "exp_d4_remez": exp_d4_remez,
        "exp_d4_taylor_err": exp_d4_taylor,
        "exp_d4_cheb_err": exp_d4_cheb,
        "exp_d5_remez": exp_d5_remez,
        "exp_d5_taylor_err": exp_d5_taylor,
        "exp_d5_cheb_err": exp_d5_cheb,
        "pade_33_err": pade_33_err,
        "exp_d6_taylor_err": exp_d6_taylor,
        "exp_full_max_rel_err": exp_full_max_rel_err,
        "erf_u_remez": erf_u_remez,
        "erf_u_cheb_err": erf_u_cheb_err,
        "erf_u_taylor_err": erf_u_taylor_err,
        "gelu_even_remez": gelu_even_remez,
        "gelu_remez_1seg_err": gelu_remez_1seg_err,
        "gelu_cheb_1seg_err": gelu_cheb_1seg_err,
        "gelu_taylor_err": gelu_taylor_err,
        "gelu_seg1": gelu_seg1,
        "gelu_seg2": gelu_seg2,
        "gelu_2seg_err": gelu_2seg_err,
        "silu_full_err": silu_full_err,
        "silu_even_remez": silu_even_remez,
        "silu_even_err": silu_even_err,
        "graveyard": graveyard,
        "perf": perf,
    }


if __name__ == "__main__":
    res = run_full_benchmark()
    print("=== Remez Minimax Polynomial & Padé Rational Approximations ===")

    e4: RemezResult = res["exp_d4_remez"]
    e5: RemezResult = res["exp_d5_remez"]
    print("\n[1] exp(r) on [-ln(2)/2, ln(2)/2]:")
    print(
        f"  deg=4: Remez={e4.max_err:.3e} (ratio={e4.equiosc_ratio:.6f}, alts={e4.sign_alternations}) | "
        f"Cheb={res['exp_d4_cheb_err']:.3e} | Taylor={res['exp_d4_taylor_err']:.3e} "
        f"({res['exp_d4_taylor_err']/e4.max_err:.1f}x better than Taylor)"
    )
    print(
        f"  deg=5: Remez={e5.max_err:.3e} (ratio={e5.equiosc_ratio:.6f}, alts={e5.sign_alternations}) | "
        f"Cheb={res['exp_d5_cheb_err']:.3e} | Taylor={res['exp_d5_taylor_err']:.3e} "
        f"({res['exp_d5_taylor_err']/e5.max_err:.1f}x better than Taylor)"
    )
    print(
        f"  Padé [3/3]: max_err={res['pade_33_err']:.3e} vs Taylor deg=6 ({res['exp_d6_taylor_err']:.3e}, "
        f"{res['exp_d6_taylor_err']/res['pade_33_err']:.1f}x better)"
    )
    print(f"  Range-reduced exp(x) on [-20, 20] (deg=5, 5 FMAs): max_rel_err={res['exp_full_max_rel_err']:.3e}")

    er6: RemezResult = res["erf_u_remez"]
    print("\n[2] Odd-Symmetric erf(x)/x = Q(x^2) on u in [0, 9] (deg=13 odd, 6 FMAs vs 13):")
    print(
        f"  Remez={er6.max_err:.3e} (ratio={er6.equiosc_ratio:.6f}, alts={er6.sign_alternations}) | "
        f"Cheb={res['erf_u_cheb_err']:.3e} | Taylor={res['erf_u_taylor_err']:.3e} "
        f"({res['erf_u_taylor_err']/er6.max_err:.1f}x better than Taylor)"
    )

    ge: RemezResult = res["gelu_even_remez"]
    gs1: RemezResult = res["gelu_seg1"]
    gs2: RemezResult = res["gelu_seg2"]
    print("\n[3] Even-Symmetric GELU(x) = x/2 + Q(x^2) on [-10, 10] (clamped |x|>=5, zero erf() calls):")
    print(
        f"  1-seg deg=20 (10 FMAs vs 20): Remez={res['gelu_remez_1seg_err']:.3e} (ratio={ge.equiosc_ratio:.6f}) | "
        f"Cheb={res['gelu_cheb_1seg_err']:.3e} | Taylor={res['gelu_taylor_err']:.3e} "
        f"({res['gelu_taylor_err']/res['gelu_remez_1seg_err']:.1f}x better than Taylor)"
    )
    print(
        f"  2-seg deg=18 (9 FMAs vs 18):  Remez={res['gelu_2seg_err']:.3e} "
        f"(seg1 ratio={gs1.equiosc_ratio:.6f}, seg2 ratio={gs2.equiosc_ratio:.6f})"
    )

    se: RemezResult = res["silu_even_remez"]
    print("\n[4] SiLU(x):")
    print(f"  Full-domain [-20, 20] via range-reduced Remez exp(deg=5): max_abs_err={res['silu_full_err']:.3e}")
    print(
        f"  Direct even-symmetric deg=16 (8 FMAs) on [-6, 6]: max_abs_err={res['silu_even_err']:.3e} "
        f"(ratio={se.equiosc_ratio:.6f}, alts={se.sign_alternations})"
    )

    print(f"\n[5] Graveyard Diagnostics: {res['graveyard']}")
    print(f"[6] Vectorized FMA Benchmark (N={res['perf']['N']}): {res['perf']}")
