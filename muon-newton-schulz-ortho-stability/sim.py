"""Deterministic NumPy simulator for `NS5-MuonOrtho` (Muon Quintic Newton-Schulz).

Compares across condition numbers kappa in {10, 1e2, 1e3, 1e4, 1e5}:
  - Exact SVD polar factor U @ V^T (FP64 reference)
  - NS5-MuonOrtho FP32: 5-step Muon quintic (a=3.4445, b=-4.7750, c=2.0315)
  - NS5-MuonOrtho BF16: 5-step Muon quintic with bit-exact BF16 rounding
  - NS5-MuonOrtho-Polish BF16: 4 Muon steps + 1 Exact Quintic polish (1.875, -1.25, 0.375)
  - Cubic NS (5-step): p_3(s) = 1.5*s - 0.5*s^3
  - Unnormalized NS (5-step): skips Frobenius pre-normalization -> diverges to Inf/NaN
  - FP16 Unscaled NS5 (graveyard): FP16 overflow/underflow on ill-conditioned gradients
"""

from __future__ import annotations

import numpy as np

# Muon (Keller Jordan) tuned quintic coefficients
MUON_COEFFS = (3.4445, -4.7750, 2.0315)
EXACT_QUINTIC_COEFFS = (1.875, -1.25, 0.375)
CUBIC_COEFFS = (1.5, -0.5, 0.0)


def quantize_bf16(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE BFloat16 RTNE round-trip."""
    x32 = np.asarray(x, dtype=np.float32)
    u32 = x32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    is_nan = np.isnan(x32)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000))
    return rounded.view(np.float32).astype(np.float64)


def make_conditioned_matrix(
    m: int = 64,
    n: int = 128,
    kappa: float = 1e3,
    scale: float = 10.0,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic m x n matrix G with exact condition number kappa and polar factor U @ V^T."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, m))
    b = rng.standard_normal((n, m))
    u, _ = np.linalg.qr(a)
    v, _ = np.linalg.qr(b)
    # Log-spaced singular values from scale down to scale / kappa
    s = scale * np.geomspace(1.0, 1.0 / kappa, m)
    g = (u * s[None, :]) @ v.T
    polar_exact = u @ v.T
    return g, polar_exact


def newton_schulz_step(
    x: np.ndarray,
    a: float,
    b: float,
    c: float,
    precision: str = "fp32",
) -> np.ndarray:
    """Single odd-polynomial Newton-Schulz step X <- a*X + (b*A + c*A^2) @ X, A = X @ X^T."""
    if precision == "bf16":
        x_q = quantize_bf16(x)
        gram = quantize_bf16(x_q @ x_q.T)
        if c != 0.0:
            gram2 = quantize_bf16(gram @ gram)
            poly = quantize_bf16(b * gram + c * gram2)
        else:
            poly = quantize_bf16(b * gram)
        return quantize_bf16(a * x_q + quantize_bf16(poly @ x_q))
    if precision == "fp16":
        with np.errstate(over="ignore", invalid="ignore"):
            x16 = x.astype(np.float16)
            gram = (x16 @ x16.T).astype(np.float16)
            if c != 0.0:
                gram2 = (gram @ gram).astype(np.float16)
                poly = (np.float16(b) * gram + np.float16(c) * gram2).astype(np.float16)
            else:
                poly = (np.float16(b) * gram).astype(np.float16)
            out = (np.float16(a) * x16 + (poly @ x16).astype(np.float16)).astype(np.float64)
        return out
    # FP32 / FP64 reference
    with np.errstate(over="ignore", invalid="ignore"):
        gram = x @ x.T
        if c != 0.0:
            poly = b * gram + c * (gram @ gram)
        else:
            poly = b * gram
        return a * x + poly @ x


def run_ns_method(
    g: np.ndarray,
    method: str,
    steps: int = 5,
    eps: float = 1e-7,
) -> np.ndarray:
    """Run specified orthogonalization method on matrix G (m <= n)."""
    if method == "exact_svd":
        u, _, vt = np.linalg.svd(g, full_matrices=False)
        return u @ vt

    if method == "unnormalized_ns":
        x = g.astype(np.float64).copy()
        a, b, c = MUON_COEFFS
        for _ in range(steps):
            x = newton_schulz_step(x, a, b, c, precision="fp32")
        return x

    # Frobenius pre-normalization: guarantees sigma_max(X_0) <= 1.0
    norm_f = float(np.linalg.norm(g, ord="fro"))
    x = g / (norm_f + eps)

    if method == "cubic_ns_fp32":
        a, b, c = CUBIC_COEFFS
        for _ in range(steps):
            x = newton_schulz_step(x, a, b, c, precision="fp32")
        return x

    if method == "exact_quintic_fp32":
        a, b, c = EXACT_QUINTIC_COEFFS
        for _ in range(steps):
            x = newton_schulz_step(x, a, b, c, precision="fp32")
        return x

    if method == "ns5_muon_fp32":
        a, b, c = MUON_COEFFS
        for _ in range(steps):
            x = newton_schulz_step(x, a, b, c, precision="fp32")
        return x

    if method == "ns5_muon_bf16":
        a, b, c = MUON_COEFFS
        for _ in range(steps):
            x = newton_schulz_step(x, a, b, c, precision="bf16")
        return x

    if method == "ns5_muon_polish_bf16":
        a, b, c = MUON_COEFFS
        for _ in range(max(steps - 1, 1)):
            x = newton_schulz_step(x, a, b, c, precision="bf16")
        ap, bp, cp = EXACT_QUINTIC_COEFFS
        x = newton_schulz_step(x, ap, bp, cp, precision="bf16")
        return x

    if method == "fp16_ns5_unscaled":
        # Raw FP16 without Frobenius pre-norm (graveyard: overflows FP16 max 65504)
        x = g.astype(np.float64).copy()
        a, b, c = MUON_COEFFS
        for _ in range(steps):
            x = newton_schulz_step(x, a, b, c, precision="fp16")
        return x

    raise ValueError(f"Unknown method: {method}")


def evaluate_ortho_metrics(x: np.ndarray, polar_exact: np.ndarray) -> dict[str, float]:
    """Compute orthogonalization error, polar-factor error, singular value band, and finiteness."""
    m = x.shape[0]
    if not np.all(np.isfinite(x)):
        return {
            "finite": 0.0,
            "ortho_err": float("inf"),
            "polar_rel_err": float("inf"),
            "sv_min": float("nan"),
            "sv_median": float("nan"),
            "sv_max": float("nan"),
            "sv_in_band_pct": 0.0,
        }
    gram = x @ x.T
    ortho_err = float(np.linalg.norm(gram - np.eye(m), ord="fro") / np.sqrt(float(m)))
    polar_rel_err = float(np.linalg.norm(x - polar_exact, ord="fro") / np.linalg.norm(polar_exact, ord="fro"))
    sv = np.linalg.svd(x, compute_uv=False)
    in_band = float(np.mean((sv >= 0.5) & (sv <= 1.25)) * 100.0)
    return {
        "finite": 1.0,
        "ortho_err": round(ortho_err, 5),
        "polar_rel_err": round(polar_rel_err, 5),
        "sv_min": round(float(sv[-1]), 5),
        "sv_median": round(float(np.median(sv)), 5),
        "sv_max": round(float(sv[0]), 5),
        "sv_in_band_pct": round(in_band, 2),
    }


def flop_and_bandwidth_comparison(m: int = 1024, n: int = 4096, steps: int = 5) -> dict[str, float]:
    """Compare exact FLOPs and BF16 vs FP32 memory traffic on rectangular Transformer MLP weight."""
    ns5_flops = steps * (2 * m * m * n + 2 * m * m * m + 2 * m * m * n)
    # Full Golub-Reinsch SVD FLOPs: 4*m*n^2 + 8*m^2*n + 9*n^3
    full_svd_flops = 4 * m * n * n + 8 * m * m * n + 9 * n * n * n
    # Thin SVD (economy) FLOPs: 14*m^2*n + 8*m^3 (scalar/vector non-TC dominated)
    thin_svd_flops = 14 * m * m * n + 8 * m * m * m
    # Effective H100 wall-clock speedup factor: BF16 TC (989 TFLOPS) vs FP32 scalar SVD (~67 TFLOPS)
    tc_eff_speedup_vs_thin_svd = (thin_svd_flops / 67.0) / (ns5_flops / 989.0)
    return {
        "m": m,
        "n": n,
        "ns5_gflops": round(ns5_flops / 1e9, 3),
        "full_svd_gflops": round(full_svd_flops / 1e9, 3),
        "thin_svd_gflops": round(thin_svd_flops / 1e9, 3),
        "flop_reduction_vs_full_svd_x": round(full_svd_flops / ns5_flops, 2),
        "h100_tc_speedup_vs_thin_svd_x": round(tc_eff_speedup_vs_thin_svd, 2),
        "bf16_vs_fp32_bw_reduction_x": 2.0,
    }


def run_full_benchmark(seed: int = 2026) -> dict:
    kappas = [10.0, 1e2, 1e3, 1e4, 1e5]
    methods = [
        "exact_svd",
        "ns5_muon_fp32",
        "ns5_muon_bf16",
        "ns5_muon_polish_bf16",
        "cubic_ns_fp32",
        "exact_quintic_fp32",
        "unnormalized_ns",
        "fp16_ns5_unscaled",
    ]
    kappa_results: dict[str, dict[str, dict[str, float]]] = {}
    bf16_drifts: dict[str, float] = {}

    for kappa in kappas:
        kkey = f"kappa_{int(kappa)}"
        g, polar = make_conditioned_matrix(m=64, n=128, kappa=kappa, scale=10.0, seed=seed)
        kappa_results[kkey] = {}
        outs = {}
        for mname in methods:
            x_out = run_ns_method(g, method=mname, steps=5)
            outs[mname] = x_out
            kappa_results[kkey][mname] = evaluate_ortho_metrics(x_out, polar)
        # Measure BF16 rounding drift vs FP32 for NS5-MuonOrtho
        drift = float(
            np.linalg.norm(outs["ns5_muon_bf16"] - outs["ns5_muon_fp32"], ord="fro")
            / np.linalg.norm(outs["ns5_muon_fp32"], ord="fro")
        )
        bf16_drifts[kkey] = round(drift, 5)

    return {
        "kappa_sweep": kappa_results,
        "bf16_vs_fp32_drift": bf16_drifts,
        "flops_1024x4096": flop_and_bandwidth_comparison(1024, 4096, steps=5),
    }


if __name__ == "__main__":
    import json
    import time

    t0 = time.perf_counter()
    res = run_full_benchmark()
    dt = time.perf_counter() - t0
    print(f"Completed sim.py in {dt:.2f}s\n")
    print("=== FLOP & Bandwidth Comparison (1024 x 4096 MLP Weight) ===")
    print(json.dumps(res["flops_1024x4096"], indent=2))
    print("\n=== BF16 vs FP32 Relative Rounding Drift (NS5-MuonOrtho) ===")
    print(json.dumps(res["bf16_vs_fp32_drift"], indent=2))
    print("\n=== Condition Number Sweep (kappa = 10 .. 1e5) ===")
    for kkey, mdict in res["kappa_sweep"].items():
        print(f"\n[{kkey}]")
        for mname, v in mdict.items():
            if v["finite"] == 0.0:
                print(f"  {mname:22s}: DIVERGED (Inf/NaN)")
            else:
                print(
                    f"  {mname:22s}: OrthoErr={v['ortho_err']:.4f} | PolarErr={v['polar_rel_err']:.4f} | "
                    f"SV=[{v['sv_min']:.4f}, med={v['sv_median']:.4f}, {v['sv_max']:.4f}] | InBand={v['sv_in_band_pct']:5.1f}%"
                )
