"""
Pham-Pagh TensorSketch: FFT-Based Polynomial Kernel Sketching.

Deterministic NumPy implementation comparing:
  1. Explicit Outer-Product CountSketch CS(x (x) y) in O(d^p) time & O(d^p) memory
  2. Pham-Pagh FFT TensorSketch IFFT(prod_k FFT(CS_k(v_k))) in O(p (d + D log D)) time & O(p D) memory

Verifies:
  - < 1e-12 exact numerical equivalence between explicit outer-product CS and FFT TensorSketch (p=2, p=3)
  - Unbiased polynomial kernel estimation E[<TS(x), TS(y)>] = (<x, y>)^p and O(1/D) variance decay
  - O(d^2) -> O(D log D) FLOP, memory, and real CPU wall-clock collapse across d = 256..2048
"""

from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np


# =============================================================================
# 1. CountSketch, Explicit Outer-Product CS, and FFT TensorSketch
# =============================================================================

def sample_hashes(
    p: int, d: int, D: int, rng: np.random.Generator
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Sample p independent 2-universal bucket hashes h_k in [0, D) and sign hashes s_k in {-1, +1}."""
    h_list = [rng.integers(0, D, size=d, dtype=np.int64) for _ in range(p)]
    s_list = [rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=d) for _ in range(p)]
    return h_list, s_list


def count_sketch_1d(x: np.ndarray, h: np.ndarray, s: np.ndarray, D: int) -> np.ndarray:
    """O(d) CountSketch of 1D vector x into D buckets."""
    return np.bincount(h, weights=s * x, minlength=D).astype(np.float64, copy=False)


def explicit_outer_countsketch_p2(
    x: np.ndarray,
    y: np.ndarray,
    h1: np.ndarray,
    s1: np.ndarray,
    h2: np.ndarray,
    s2: np.ndarray,
    D: int,
) -> np.ndarray:
    """
    Exact materialized O(d^2) CountSketch of outer product x (x) y
    with index-sum hash H(i, j) = (h1[i] + h2[j]) mod D and sign S(i, j) = s1[i] * s2[j].
    """
    outer_vals = np.outer(s1 * x, s2 * y).ravel()
    outer_hash = ((h1[:, None] + h2[None, :]) % D).ravel()
    return np.bincount(outer_hash, weights=outer_vals, minlength=D).astype(np.float64, copy=False)


def explicit_outer_countsketch_p3(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    h1: np.ndarray,
    s1: np.ndarray,
    h2: np.ndarray,
    s2: np.ndarray,
    h3: np.ndarray,
    s3: np.ndarray,
    D: int,
) -> np.ndarray:
    """
    Exact materialized O(d^3) CountSketch of 3-way outer product x (x) y (x) z
    with H(i, j, k) = (h1[i] + h2[j] + h3[k]) mod D and S(i, j, k) = s1[i] * s2[j] * s3[k].
    """
    wx, wy, wz = s1 * x, s2 * y, s3 * z
    outer_vals = (wx[:, None, None] * wy[None, :, None] * wz[None, None, :]).ravel()
    outer_hash = ((h1[:, None, None] + h2[None, :, None] + h3[None, None, :]) % D).ravel()
    return np.bincount(outer_hash, weights=outer_vals, minlength=D).astype(np.float64, copy=False)


def tensorsketch_fft(
    vectors: Sequence[np.ndarray],
    h_list: Sequence[np.ndarray],
    s_list: Sequence[np.ndarray],
    D: int,
) -> np.ndarray:
    """
    Pham-Pagh TensorSketch via FFT circular convolution:
      TS(v_1 (x) ... (x) v_p) = IFFT( prod_{k=1}^p FFT(CS_k(v_k)) )
    Runs in O(p (d + D log D)) time and O(p D) memory without materializing O(d^p).
    """
    spec = None
    for v, h, s in zip(vectors, h_list, s_list):
        cs = count_sketch_1d(v, h, s, D)
        f_cs = np.fft.rfft(cs, n=D)
        spec = f_cs if spec is None else spec * f_cs
    return np.fft.irfft(spec, n=D)


# =============================================================================
# 2. Unbiasedness & Variance Decay Verification
# =============================================================================

def verify_unbiased_kernel_estimation(
    d: int = 128, D: int = 512, n_trials: int = 2000, seed: int = 2026
) -> Dict[str, Dict[str, float]]:
    """
    Confirm E[<TS(x), TS(y)>] = (<x, y>)^p for p=2 and p=3, and verify O(1/D) variance decay.
    """
    rng = np.random.default_rng(seed)
    # Correlated unit-scale vectors with non-trivial inner product <x, y>
    u = rng.standard_normal(d)
    v = 0.7 * u + 0.5 * rng.standard_normal(d)
    u = u / np.linalg.norm(u) * 2.0
    v = v / np.linalg.norm(v) * 2.0
    exact_dot = float(u @ v)

    results: Dict[str, Dict[str, float]] = {}
    for p in (2, 3):
        exact_kernel = exact_dot ** p
        ests = np.empty(n_trials, dtype=np.float64)
        for t in range(n_trials):
            h_list, s_list = sample_hashes(p, d, D, rng)
            ts_u = tensorsketch_fft([u] * p, h_list, s_list, D)
            ts_v = tensorsketch_fft([v] * p, h_list, s_list, D)
            ests[t] = float(ts_u @ ts_v)
        mean_est = float(np.mean(ests))
        std_err = float(np.std(ests, ddof=1) / np.sqrt(n_trials))
        rel_bias = abs(mean_est - exact_kernel) / abs(exact_kernel)
        results[f"p={p}"] = {
            "exact_kernel": exact_kernel,
            "empirical_mean": mean_est,
            "std_error": std_err,
            "rel_bias": rel_bias,
            "z_score": abs(mean_est - exact_kernel) / max(std_err, 1e-15),
        }

    # Variance decay sweep across D in {128, 512, 2048} for p=2
    var_sweep: Dict[str, float] = {}
    for D_var in (128, 512, 2048):
        ests = np.empty(600, dtype=np.float64)
        for t in range(600):
            h_list, s_list = sample_hashes(2, d, D_var, rng)
            ts_u = tensorsketch_fft([u, u], h_list, s_list, D_var)
            ts_v = tensorsketch_fft([v, v], h_list, s_list, D_var)
            ests[t] = float(ts_u @ ts_v)
        var_sweep[f"D={D_var}"] = float(np.var(ests, ddof=1))
    results["variance_p2"] = var_sweep
    return results


# =============================================================================
# 3. FLOP, Memory, and Real CPU Wall-Clock Scaling Sweep
# =============================================================================

def estimate_ops_and_bytes(d: int, D: int, p: int = 2) -> Dict[str, float]:
    """
    Analytical FLOP and working-memory comparison:
      - Explicit outer-product CS: ~3 * d^p ops (outer mults + mod hash + scatter-add), 8 * d^p bytes
      - FFT TensorSketch: 2*p*d (CountSketches) + (p+1)*2.5*D*log2(D) (real FFT/IFFT) + p*D (pointwise),
        working memory 8 * p * D bytes (no outer product materialized).
    """
    logD = float(np.log2(D))
    explicit_flops = 3.0 * (d ** p)
    ts_flops = 2.0 * p * d + (p + 1) * 2.5 * D * logD + p * D
    explicit_bytes = 8.0 * (d ** p)
    ts_bytes = 8.0 * p * D
    return {
        "explicit_flops": explicit_flops,
        "ts_flops": ts_flops,
        "flop_reduction": explicit_flops / ts_flops,
        "explicit_bytes": explicit_bytes,
        "ts_bytes": ts_bytes,
        "memory_reduction": explicit_bytes / ts_bytes,
    }


def run_benchmark(seed: int = 2026) -> Dict[str, object]:
    """Run exact p=2/p=3 parity, unbiasedness/variance study, and d=256..2048 scaling benchmark."""
    rng = np.random.default_rng(seed)

    # 1. Exact equivalence: explicit CS(x (x) y) vs FFT TensorSketch
    x2 = rng.standard_normal(256)
    y2 = rng.standard_normal(256)
    h2, s2 = sample_hashes(2, 256, 512, rng)
    cs_exp_p2 = explicit_outer_countsketch_p2(x2, y2, h2[0], s2[0], h2[1], s2[1], 512)
    cs_fft_p2 = tensorsketch_fft([x2, y2], h2, s2, 512)
    p2_max_err = float(np.max(np.abs(cs_exp_p2 - cs_fft_p2)))

    x3 = rng.standard_normal(32)
    y3 = rng.standard_normal(32)
    z3 = rng.standard_normal(32)
    h3, s3 = sample_hashes(3, 32, 256, rng)
    cs_exp_p3 = explicit_outer_countsketch_p3(x3, y3, z3, h3[0], s3[0], h3[1], s3[1], h3[2], s3[2], 256)
    cs_fft_p3 = tensorsketch_fft([x3, y3, z3], h3, s3, 256)
    p3_max_err = float(np.max(np.abs(cs_exp_p3 - cs_fft_p3)))

    exact_parity = {
        "p2_d256_D512_max_abs_err": p2_max_err,
        "p3_d32_D256_max_abs_err": p3_max_err,
    }

    # 2. Unbiased inner-product estimation & O(1/D) variance decay
    unbiased = verify_unbiased_kernel_estimation(d=128, D=512, n_trials=2000, seed=seed + 10)

    # 3. Scaling sweep across d in {256, 512, 1024, 2048}, D = 1024, p = 2
    D_bench = 1024
    scaling_rows: List[Dict[str, float]] = []
    for d in (256, 512, 1024, 2048):
        xv = rng.standard_normal(d) / np.sqrt(d)
        yv = rng.standard_normal(d) / np.sqrt(d)
        hs, ss = sample_hashes(2, d, D_bench, rng)

        # Warmup & check exact match at this d
        e_out = explicit_outer_countsketch_p2(xv, yv, hs[0], ss[0], hs[1], ss[1], D_bench)
        f_out = tensorsketch_fft([xv, yv], hs, ss, D_bench)
        err_d = float(np.max(np.abs(e_out - f_out)))

        def _med_ms(fn, reps: int = 5) -> float:
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - t0) * 1e3)
            return float(np.median(ts))

        t_exp = _med_ms(lambda: explicit_outer_countsketch_p2(xv, yv, hs[0], ss[0], hs[1], ss[1], D_bench))
        t_fft = _med_ms(lambda: tensorsketch_fft([xv, yv], hs, ss, D_bench))
        stats = estimate_ops_and_bytes(d=d, D=D_bench, p=2)

        scaling_rows.append({
            "d": d,
            "D": D_bench,
            "explicit_ms": t_exp,
            "fft_ts_ms": t_fft,
            "wall_speedup": t_exp / t_fft,
            "flop_reduction": stats["flop_reduction"],
            "memory_reduction": stats["memory_reduction"],
            "explicit_MB": stats["explicit_bytes"] / (1024.0 ** 2),
            "ts_KB": stats["ts_bytes"] / 1024.0,
            "max_abs_err": err_d,
        })

    # Degree-3 analytical collapse snapshot (d=512, D=1024)
    p3_collapse = estimate_ops_and_bytes(d=512, D=1024, p=3)

    return {
        "exact_parity": exact_parity,
        "unbiased": unbiased,
        "scaling_p2": scaling_rows,
        "p3_d512_D1024_collapse": p3_collapse,
    }


def main() -> None:
    res = run_benchmark(seed=2026)

    print("=== 1. Exact Equivalence: Explicit CS(x (x) y) vs FFT TensorSketch ===")
    for k, v in res["exact_parity"].items():
        print(f"  {k:30s}: {v:.3e}")

    print("\n=== 2. Unbiased Polynomial Kernel Estimation (2000 trials, d=128, D=512) ===")
    for p_key in ("p=2", "p=3"):
        r = res["unbiased"][p_key]
        print(
            f"  {p_key}: exact={r['exact_kernel']:8.4f} | mean={r['empirical_mean']:8.4f} "
            f"(±{r['std_error']:.4f}, rel_bias={r['rel_bias']*100:.2f}%, z={r['z_score']:.2f})"
        )
    vp = res["unbiased"]["variance_p2"]
    print(f"  O(1/D) Variance Decay (p=2): D=128 -> {vp['D=128']:.3f} | D=512 -> {vp['D=512']:.3f} | D=2048 -> {vp['D=2048']:.3f}")

    print("\n=== 3. Scaling Collapse (p=2, D=1024): Explicit O(d^2) vs FFT TensorSketch O(d + D log D) ===")
    print(
        f"  {'d':>5s} | {'Exp ms':>8s} | {'FFT ms':>7s} | {'WallSpd':>8s} | "
        f"{'FLOP Red':>8s} | {'Mem Red':>8s} | {'MaxAbsErr':>10s}"
    )
    for r in res["scaling_p2"]:
        print(
            f"  {r['d']:5d} | {r['explicit_ms']:8.3f} | {r['fft_ts_ms']:7.4f} | {r['wall_speedup']:7.1f}x | "
            f"{r['flop_reduction']:7.1f}x | {r['memory_reduction']:7.0f}x | {r['max_abs_err']:10.2e}"
        )

    p3c = res["p3_d512_D1024_collapse"]
    print(
        f"\n=== 4. Degree-3 Collapse Snapshot (d=512, D=1024) ===\n"
        f"  FLOP Reduction: {p3c['flop_reduction']:.1f}x | Memory Reduction: {p3c['memory_reduction']:.0f}x"
    )


if __name__ == "__main__":
    main()
