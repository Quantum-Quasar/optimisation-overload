"""
Frontier Algorithmic Optimization (Round 5):
Gauss 3-Multiplication Complex GEMM (3M Method) & Higham-Stabilized 3M.

Implements:
  1. Naive 4-GEMM complex matmul (4M)
  2. Gauss-Karatsuba 3M Form A: M1 = AC, M2 = BD, M3 = (A+B)(C+D)
  3. Asymmetric Gauss 3M Form B: K1 = A(C+D), K2 = (A+B)D, K3 = (B-A)C
  4. Higham-Stabilized 3M: selects optimal 3M form (A vs B) via Higham's
     norm-amplification bound and falls back to 4M only under extreme same-side skew.
  5. Wall-clock speedup & exact 25% GEMM-FLOP reduction benchmark across N = 128..1024.
  6. Conditioning / graveyard sweep when ||A|| >> ||B|| (same-side vs opposite-side skew,
     plus FP32 cancellation and tiny-N overhead).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class SizeBenchmark:
    N: int
    time_4m_ms: float
    time_3m_ms: float
    time_higham_ms: float
    speedup_3m_vs_4m: float
    speedup_higham_vs_4m: float
    rel_err_3m_A: float
    rel_err_3m_B: float
    rel_err_higham: float
    gemm_flop_reduction_pct: float
    total_flop_reduction_pct: float


@dataclass(frozen=True)
class SkewPoint:
    skew_ratio: float
    skew_type: str
    rel_err_im_formA: float
    rel_err_re_formB: float
    rel_err_higham_max_comp: float
    higham_path: str


def complex_matmul_4m(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Standard 4-GEMM complex matrix multiplication: (A + iB)(C + iD)."""
    re = A @ C - B @ D
    im = A @ D + B @ C
    return re, im


def complex_matmul_gauss3m_formA(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gauss-Karatsuba 3M (Form A):
      M1 = A @ C
      M2 = B @ D
      M3 = (A + B) @ (C + D)
      Re = M1 - M2
      Im = M3 - M1 - M2
    Executes 3 real GEMMs (25% fewer GEMMs than 4M).
    """
    m1 = A @ C
    m2 = B @ D
    m3 = (A + B) @ (C + D)
    re = m1 - m2
    im = m3 - m1 - m2
    return re, im


def complex_matmul_gauss3m_formB(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Asymmetric Gauss 3M (Form B):
      K1 = A @ (C + D)
      K2 = (A + B) @ D
      K3 = (B - A) @ C
      Re = K1 - K2
      Im = K1 + K3
    Valid for non-commutative matrices; 3 real GEMMs.
    """
    k1 = A @ (C + D)
    k2 = (A + B) @ D
    k3 = (B - A) @ C
    re = k1 - k2
    im = k1 + k3
    return re, im


def higham_amplification_factors(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray
) -> Tuple[float, float]:
    """
    Higham (1992) componentwise norm-amplification ratios for Form A and Form B.
    Measures worst-case cancellation amplification on Re and Im parts.
    """
    nA = float(np.linalg.norm(A, ord="fro"))
    nB = float(np.linalg.norm(B, ord="fro"))
    nC = float(np.linalg.norm(C, ord="fro"))
    nD = float(np.linalg.norm(D, ord="fro"))
    eps = 1e-300

    re_scale = max(nA * nC + nB * nD, eps)
    im_scale = max(nA * nD + nB * nC, eps)

    # Form A: Re = AC - BD (amp = 1), Im = (A+B)(C+D) - AC - BD
    amp_A_im = ((nA + nB) * (nC + nD) + nA * nC + nB * nD) / im_scale
    amp_A = max(1.0, amp_A_im)

    # Form B: Re = A(C+D) - (A+B)D, Im = A(C+D) + (B-A)C
    amp_B_re = (nA * (nC + nD) + (nA + nB) * nD) / re_scale
    amp_B_im = (nA * (nC + nD) + (nA + nB) * nC) / im_scale
    amp_B = max(amp_B_re, amp_B_im)
    return amp_A, amp_B


def complex_matmul_higham_3m(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    amp_threshold: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Higham-Stabilized 3M Complex GEMM:
      1. Evaluates Higham's amplification bounds for Form A and Form B in O(N^2) time.
      2. Selects the lower-amplification 3M form whenever min(amp_A, amp_B) <= amp_threshold
         (preserving the full 25% GEMM reduction on well-balanced & opposite-skew inputs).
      3. Automatically falls back to 4M only when extreme same-side skew causes
         catastrophic cancellation in all 3M forms.
    """
    amp_A, amp_B = higham_amplification_factors(A, B, C, D)
    if min(amp_A, amp_B) <= amp_threshold:
        if amp_A <= amp_B:
            re, im = complex_matmul_gauss3m_formA(A, B, C, D)
            return re, im, "3M-FormA"
        re, im = complex_matmul_gauss3m_formB(A, B, C, D)
        return re, im, "3M-FormB"
    re, im = complex_matmul_4m(A, B, C, D)
    return re, im, "4M-Fallback"


def _rel_complex_err(
    re: np.ndarray, im: np.ndarray, re_ref: np.ndarray, im_ref: np.ndarray
) -> float:
    num = float(np.sqrt(np.sum((re - re_ref) ** 2) + np.sum((im - im_ref) ** 2)))
    den = float(np.sqrt(np.sum(re_ref ** 2) + np.sum(im_ref ** 2)))
    return num / max(den, 1e-300)


def _rel_frob(X: np.ndarray, X_ref: np.ndarray) -> float:
    return float(np.linalg.norm(X - X_ref, ord="fro") / max(float(np.linalg.norm(X_ref, ord="fro")), 1e-300))


def benchmark_sizes(
    sizes: Tuple[int, ...] = (128, 256, 512, 1024),
    seed: int = 42,
) -> List[SizeBenchmark]:
    rng = np.random.default_rng(seed)
    results: List[SizeBenchmark] = []

    for N in sizes:
        A = rng.standard_normal((N, N), dtype=np.float64)
        B = rng.standard_normal((N, N), dtype=np.float64)
        C = rng.standard_normal((N, N), dtype=np.float64)
        D = rng.standard_normal((N, N), dtype=np.float64)

        # Warm-up + exact reference
        re_ref, im_ref = complex_matmul_4m(A, B, C, D)
        re_3a, im_3a = complex_matmul_gauss3m_formA(A, B, C, D)
        re_3b, im_3b = complex_matmul_gauss3m_formB(A, B, C, D)
        re_h, im_h, _ = complex_matmul_higham_3m(A, B, C, D)

        err_3a = _rel_complex_err(re_3a, im_3a, re_ref, im_ref)
        err_3b = _rel_complex_err(re_3b, im_3b, re_ref, im_ref)
        err_h = _rel_complex_err(re_h, im_h, re_ref, im_ref)

        repeats = 11 if N <= 256 else (7 if N == 512 else 5)
        t4_samples, t3_samples, th_samples = [], [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            complex_matmul_4m(A, B, C, D)
            t4_samples.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            complex_matmul_gauss3m_formA(A, B, C, D)
            t3_samples.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            complex_matmul_higham_3m(A, B, C, D)
            th_samples.append((time.perf_counter() - t0) * 1000.0)

        t_4m = float(np.median(t4_samples))
        t_3m = float(np.median(t3_samples))
        t_h = float(np.median(th_samples))

        gemm_4m = 8 * (N ** 3)
        gemm_3m = 6 * (N ** 3)
        tot_4m = gemm_4m + 2 * (N ** 2)
        tot_3m = gemm_3m + 5 * (N ** 2)

        results.append(
            SizeBenchmark(
                N=N,
                time_4m_ms=t_4m,
                time_3m_ms=t_3m,
                time_higham_ms=t_h,
                speedup_3m_vs_4m=t_4m / max(t_3m, 1e-9),
                speedup_higham_vs_4m=t_4m / max(t_h, 1e-9),
                rel_err_3m_A=err_3a,
                rel_err_3m_B=err_3b,
                rel_err_higham=err_h,
                gemm_flop_reduction_pct=100.0 * (gemm_4m - gemm_3m) / gemm_4m,
                total_flop_reduction_pct=100.0 * (tot_4m - tot_3m) / tot_4m,
            )
        )
    return results


def benchmark_conditioning_skew(N: int = 128, seed: int = 101) -> List[SkewPoint]:
    """
    Analyze Higham conditioning when ||A|| >> ||B|| across:
      - Same-side skew: ||A||/||B|| = r AND ||C||/||D|| = r (breaks unguarded 3M Im part!)
      - Opposite-side skew: ||A||/||B|| = r AND ||D||/||C|| = r (Form A stays exact, Form B breaks!)
    """
    rng = np.random.default_rng(seed)
    A0 = rng.standard_normal((N, N), dtype=np.float64)
    B0 = rng.standard_normal((N, N), dtype=np.float64)
    C0 = rng.standard_normal((N, N), dtype=np.float64)
    D0 = rng.standard_normal((N, N), dtype=np.float64)

    points: List[SkewPoint] = []
    for skew_type in ("same-side", "opposite-side"):
        for r in (1.0, 1e2, 1e4, 1e6, 1e8, 1e12):
            if skew_type == "same-side":
                A, B, C, D = A0 * r, B0, C0 * r, D0
            else:
                A, B, C, D = A0 * r, B0, C0, D0 * r

            re_ref, im_ref = complex_matmul_4m(A, B, C, D)
            re_A, im_A = complex_matmul_gauss3m_formA(A, B, C, D)
            re_B, im_B = complex_matmul_gauss3m_formB(A, B, C, D)
            re_H, im_H, path = complex_matmul_higham_3m(A, B, C, D)

            points.append(
                SkewPoint(
                    skew_ratio=r,
                    skew_type=skew_type,
                    rel_err_im_formA=_rel_frob(im_A, im_ref),
                    rel_err_re_formB=_rel_frob(re_B, re_ref),
                    rel_err_higham_max_comp=max(_rel_frob(re_H, re_ref), _rel_frob(im_H, im_ref)),
                    higham_path=path,
                )
            )
    return points


def benchmark_fp32_skew_catastrophe(N: int = 128, seed: int = 7) -> Tuple[float, float]:
    """Demonstrate catastrophic Im-part loss in FP32 unguarded 3M at moderate skew r = 1e4."""
    rng = np.random.default_rng(seed)
    A = (rng.standard_normal((N, N)) * 1e4).astype(np.float32)
    B = rng.standard_normal((N, N)).astype(np.float32)
    C = (rng.standard_normal((N, N)) * 1e4).astype(np.float32)
    D = rng.standard_normal((N, N)).astype(np.float32)

    re_ref, im_ref = complex_matmul_4m(A.astype(np.float64), B.astype(np.float64), C.astype(np.float64), D.astype(np.float64))
    _, im_3m_f32 = complex_matmul_gauss3m_formA(A, B, C, D)
    _, im_4m_f32 = complex_matmul_4m(A, B, C, D)
    return _rel_frob(im_3m_f32.astype(np.float64), im_ref), _rel_frob(im_4m_f32.astype(np.float64), im_ref)


def run_full_benchmark() -> Dict[str, object]:
    sizes = benchmark_sizes((128, 256, 512, 1024), seed=42)
    skew = benchmark_conditioning_skew(N=128, seed=101)
    fp32_3m_err, fp32_4m_err = benchmark_fp32_skew_catastrophe(N=128, seed=7)
    return {
        "sizes": sizes,
        "skew": skew,
        "fp32_skew_3m_im_err": fp32_3m_err,
        "fp32_skew_4m_im_err": fp32_4m_err,
    }


def main() -> None:
    report = run_full_benchmark()
    print("=== Gauss 3M Complex GEMM: Accuracy, FLOP Reduction & Wall-Clock Speedup (FP64) ===")
    print(
        f"{'N':>5} {'4M(ms)':>8} {'3M(ms)':>8} {'Higham':>8} "
        f"{'3M Spd':>7} {'Hi Spd':>7} {'GEMM-Save':>10} {'Tot-Save':>9} {'Err(3M-A)':>11} {'Err(3M-B)':>11}"
    )
    for r in report["sizes"]:
        assert isinstance(r, SizeBenchmark)
        print(
            f"{r.N:>5d} {r.time_4m_ms:>8.3f} {r.time_3m_ms:>8.3f} {r.time_higham_ms:>8.3f} "
            f"{r.speedup_3m_vs_4m:>6.2f}x {r.speedup_higham_vs_4m:>6.2f}x "
            f"{r.gemm_flop_reduction_pct:>9.2f}% {r.total_flop_reduction_pct:>8.2f}% "
            f"{r.rel_err_3m_A:>11.3e} {r.rel_err_3m_B:>11.3e}"
        )

    print("\n=== Higham Conditioning Sweep (||A|| >> ||B||, N=128, FP64) ===")
    print(f"{'SkewType':<14} {'Ratio':>8} {'FormA-ImErr':>12} {'FormB-ReErr':>12} {'Higham-MaxErr':>14} {'Path':<12}")
    for s in report["skew"]:
        assert isinstance(s, SkewPoint)
        print(
            f"{s.skew_type:<14} {s.skew_ratio:>8.0e} {s.rel_err_im_formA:>12.3e} "
            f"{s.rel_err_re_formB:>12.3e} {s.rel_err_higham_max_comp:>14.3e} {s.higham_path:<12}"
        )

    print(
        f"\n=== FP32 Moderate-Skew Catastrophe (r=1e4, same-side) ===\n"
        f"  Unguarded 3M-FormA Im rel_err = {report['fp32_skew_3m_im_err']:.3e} "
        f"vs 4M Im rel_err = {report['fp32_skew_4m_im_err']:.3e}"
    )


if __name__ == "__main__":
    main()
