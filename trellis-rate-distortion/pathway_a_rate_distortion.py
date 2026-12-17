"""Pathway A: Information-Theoretic Baseline & Proof.

Analytically and numerically verifies Shannon's Gaussian rate-distortion bound
(D(K) = 4^-K, K_eff = -log_4 D) against:
  - Optimal Lloyd-Max scalar quantizers (exact analytical fixed-point + empirical)
  - Uniform INT2 / INT3 / INT4 (optimal-clipped & block-128 RTN)
  - FP4 E2M1 (global optimal scale, OCP MXFP4 block-32 E8M0, NVFP4 block-16 FP8)
  - NF4 (QLoRA NormalFloat4, global optimal scale & block-64)
  - E8 Lattice Quantizer (QuIP#-style Conway-Sloane spherical-shell E8)
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Tuple

import numpy as np
from scipy import optimize, stats

from tcq_bindings import e8_quantize


def shannon_distortion(K: float) -> float:
    return 4.0 ** (-K)


def effective_bits(mse: float) -> float:
    return -math.log(mse, 4.0)


def panter_dite_distortion(K: float) -> float:
    """High-rate asymptotic scalar quantization MSE for N(0,1): (sqrt(3)*pi/2) * 4^-K."""
    return (math.sqrt(3.0) * math.pi / 2.0) * (4.0 ** (-K))


def solve_lloyd_max_gaussian(n_levels: int, tol: float = 1e-13, max_iter: int = 5000) -> Tuple[np.ndarray, float]:
    """Exact analytical Lloyd-Max quantizer for N(0, 1) via truncated-Gaussian moments."""
    # Symmetric initialization via normal quantiles
    probs = (np.arange(n_levels) + 0.5) / n_levels
    levels = stats.norm.ppf(probs)

    for _ in range(max_iter):
        bounds = 0.5 * (levels[:-1] + levels[1:])
        edges = np.concatenate(([-np.inf], bounds, [np.inf]))
        cdf = stats.norm.cdf(edges)
        pdf = stats.norm.pdf(edges)
        # Handle +/- inf pdf cleanly
        pdf[0] = 0.0
        pdf[-1] = 0.0
        p_bin = np.diff(cdf)
        new_levels = -(np.diff(pdf)) / np.maximum(p_bin, 1e-300)
        if np.max(np.abs(new_levels - levels)) < tol:
            levels = new_levels
            break
        levels = new_levels

    # Exact analytical MSE = E[X^2] - E[Q(X)^2] = 1 - sum_i p_i * y_i^2
    bounds = 0.5 * (levels[:-1] + levels[1:])
    edges = np.concatenate(([-np.inf], bounds, [np.inf]))
    p_bin = np.diff(stats.norm.cdf(edges))
    mse_analytical = float(1.0 - np.sum(p_bin * (levels ** 2)))
    return levels, mse_analytical


def quantize_codebook(x: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """Nearest-neighbor 1D scalar quantization onto sorted codebook."""
    cb = np.sort(codebook)
    midpoints = 0.5 * (cb[:-1] + cb[1:])
    idx = np.searchsorted(midpoints, x)
    return cb[idx]


def analytical_codebook_mse(codebook: np.ndarray) -> float:
    """Exact analytical MSE on N(0,1) for any fixed sorted 1D codebook."""
    cb = np.sort(codebook)
    mid = 0.5 * (cb[:-1] + cb[1:])
    edges = np.concatenate(([-np.inf], mid, [np.inf]))
    cdf = stats.norm.cdf(edges)
    pdf = stats.norm.pdf(edges)
    pdf[0] = 0.0
    pdf[-1] = 0.0
    p = np.diff(cdf)
    # E[X * 1_{a<=X<=b}] = phi(a) - phi(b)
    m1 = -np.diff(pdf)
    # E[X^2 * 1_{a<=X<=b}] = [Phi(b)-Phi(a)] + [a*phi(a) - b*phi(b)]
    e_lo = np.where(np.isfinite(edges[:-1]), edges[:-1], 0.0)
    e_hi = np.where(np.isfinite(edges[1:]), edges[1:], 0.0)
    a_phi = e_lo * pdf[:-1]
    b_phi = e_hi * pdf[1:]
    m2 = p + (a_phi - b_phi)
    mse = np.sum(m2 - 2.0 * cb * m1 + (cb ** 2) * p)
    return float(mse)


def optimize_scale_analytical(base_codebook: np.ndarray, bracket: Tuple[float, float] = (0.1, 4.0)) -> Tuple[float, float]:
    res = optimize.minimize_scalar(
        lambda s: analytical_codebook_mse(base_codebook * s),
        bounds=bracket,
        method="bounded",
        options={"xatol": 1e-10},
    )
    return float(res.x), float(res.fun)


def nf4_codebook() -> np.ndarray:
    """Exact QLoRA NormalFloat4 16-level codebook (Dettmers et al., 2023)."""
    offset = 0.9677083
    neg = stats.norm.ppf(np.linspace(offset, 0.5, 9)[1:])  # 7 negative + 0 -> wait: exact QLoRA formula
    # QLoRA exact construction: 7 negative quantiles, 0, 8 positive quantiles
    q_neg = stats.norm.ppf(np.linspace(1.0 - offset, 0.5, 8))[:-1]  # 7 values
    q_pos = stats.norm.ppf(np.linspace(0.5, offset, 9))[1:]         # 8 values
    cb = np.concatenate((q_neg, [0.0], q_pos))
    cb = cb / np.max(np.abs(cb))
    return cb


def fp4_e2m1_codebook() -> np.ndarray:
    """Exact OCP FP4 E2M1 levels (15 unique values since +0 == -0)."""
    pos = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
    return np.concatenate((-pos[:0:-1], pos))


def quantize_mxfp4_block(x: np.ndarray, block_size: int = 32) -> np.ndarray:
    """OCP MXFP4: FP4 E2M1 with block-32 E8M0 (power-of-two) shared exponent."""
    cb = fp4_e2m1_codebook()
    n = (x.size // block_size) * block_size
    xb = x[:n].reshape(-1, block_size)
    amax = np.max(np.abs(xb), axis=1, keepdims=True)
    # Power-of-two shared scale s = 2^floor(log2(amax / 6.0)) or ceil to prevent overflow
    # OCP MX spec uses floor(log2(amax)) - 2 (since max E2M1 exponent is 2^2 = 4, max val = 6.0)
    # Using ceil(log2(amax / 6.0)) ensures max value <= 6.0 without clipping; test optimal E8M0 rounding
    exp = np.ceil(np.log2(np.maximum(amax / 6.0, 1e-30)))
    scale = np.power(2.0, exp)
    q = quantize_codebook(xb / scale, cb) * scale
    return q.reshape(-1)


def quantize_nvfp4_block(x: np.ndarray, block_size: int = 16) -> np.ndarray:
    """NVFP4: FP4 E2M1 with block-16 FP8 E4M3 shared scale (4.5 bpw)."""
    cb = fp4_e2m1_codebook()
    n = (x.size // block_size) * block_size
    xb = x[:n].reshape(-1, block_size)
    amax = np.max(np.abs(xb), axis=1, keepdims=True)
    # FP8 E4M3 has 3 mantissa bits -> quantize scale to 3 mantissa bits
    raw_scale = np.maximum(amax / 6.0, 1e-30)
    exp = np.floor(np.log2(raw_scale))
    mant = np.round((raw_scale / np.power(2.0, exp)) * 8.0) / 8.0
    scale = mant * np.power(2.0, exp)
    q = quantize_codebook(xb / scale, cb) * scale
    return q.reshape(-1)


def quantize_rtn_block(x: np.ndarray, K: int, block_size: int = 128) -> np.ndarray:
    """Symmetric block-wise absmax RTN INT{K} (e.g., AWQ/GPTQ baseline without scaling)."""
    n = (x.size // block_size) * block_size
    xb = x[:n].reshape(-1, block_size)
    qmax = (1 << (K - 1)) - 1  # e.g., 7 for INT4, 3 for INT3, 1 for INT2
    if K == 2:
        # 2-bit asymmetric/symmetric 4-level: {-1.5, -0.5, 0.5, 1.5}
        levels = np.array([-1.5, -0.5, 0.5, 1.5])
        amax = np.max(np.abs(xb), axis=1, keepdims=True)
        scale = np.maximum(amax / 1.5, 1e-30)
        return (quantize_codebook(xb / scale, levels) * scale).reshape(-1)
    levels = np.arange(-qmax, qmax + 1, dtype=np.float64)
    amax = np.max(np.abs(xb), axis=1, keepdims=True)
    scale = np.maximum(amax / qmax, 1e-30)
    return (quantize_codebook(xb / scale, levels) * scale).reshape(-1)


def quantize_nf4_block(x: np.ndarray, block_size: int = 64) -> np.ndarray:
    cb = nf4_codebook()
    n = (x.size // block_size) * block_size
    xb = x[:n].reshape(-1, block_size)
    amax = np.max(np.abs(xb), axis=1, keepdims=True)
    scale = np.maximum(amax, 1e-30)
    return (quantize_codebook(xb / scale, cb) * scale).reshape(-1)


def e8_theta_count(max_m: int) -> int:
    """Exact number of E8 lattice points with ||c||^2 <= 2*max_m: 1 + 240*sum_{m=1}^{max_m} sigma_3(m)."""
    total = 1
    for m in range(1, max_m + 1):
        s3 = sum(d ** 3 for d in range(1, m + 1) if m % d == 0)
        total += 240 * s3
    return total


def max_e8_shell_for_rate(K: int) -> Tuple[int, float]:
    """Largest integer shell M such that E8 lattice points with ||c||^2 <= 2M fit in 2^(8K)."""
    budget = 1 << (8 * K)
    total = 1
    m = 0
    while True:
        nxt_m = m + 1
        s3 = sum(d ** 3 for d in range(1, nxt_m + 1) if nxt_m % d == 0)
        if total + 240 * s3 > budget:
            break
        total += 240 * s3
        m = nxt_m
    actual_bpw = math.log2(total) / 8.0
    return m, actual_bpw


def benchmark_e8_gaussian(x: np.ndarray, K: int) -> Dict[str, float]:
    """Optimize scale for spherical-shell E8 lattice quantizer at rate <= K bits/weight."""
    max_m, exact_bpw = max_e8_shell_for_rate(K)
    max_norm2 = float(2 * max_m)
    # Use a 200k subset for scale optimization, then evaluate on full 1M sample
    x_sub = x[:200_000].astype(np.float32)

    def obj(scale: float) -> float:
        q = e8_quantize(x_sub, scale=scale, max_norm2=max_norm2)
        return float(np.mean((x_sub - q) ** 2))

    # Good bracket for scale: E[||x||^2] = 8, want E[||x/s||^2] slightly below max_norm2
    s_init = math.sqrt(8.0 / max(max_norm2 * 0.6, 1.0))
    res = optimize.minimize_scalar(obj, bounds=(s_init * 0.3, s_init * 2.5), method="bounded", options={"xatol": 1e-4})
    opt_scale = float(res.x)
    q_full = e8_quantize(x.astype(np.float32), scale=opt_scale, max_norm2=max_norm2)
    mse = float(np.mean((x - q_full) ** 2))
    return {
        "K_nominal": K,
        "exact_bpw": round(exact_bpw, 4),
        "max_shell_norm2": max_norm2,
        "opt_scale": round(opt_scale, 5),
        "mse": mse,
        "k_eff": effective_bits(mse),
        "gap_bits": K - effective_bits(mse),
        "mse_ratio_vs_shannon": mse / shannon_distortion(K),
    }


def run_pathway_a(n_samples: int = 1_000_000, seed: int = 42) -> Dict:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n_samples)

    results: List[Dict] = []

    for K in [2, 3, 4]:
        d_sh = shannon_distortion(K)
        d_pd = panter_dite_distortion(K)

        # 1. Shannon Bound
        results.append({
            "K": K,
            "method": "Shannon Bound (4^-K)",
            "bpw": float(K),
            "mse_analytical": d_sh,
            "mse_empirical": d_sh,
            "k_eff": float(K),
            "gap_bits": 0.0,
            "mse_ratio_vs_shannon": 1.0,
        })

        # 2. Panter-Dite Scalar Asymptote
        results.append({
            "K": K,
            "method": "Panter-Dite Scalar Asymptote",
            "bpw": float(K),
            "mse_analytical": d_pd,
            "mse_empirical": d_pd,
            "k_eff": effective_bits(d_pd),
            "gap_bits": K - effective_bits(d_pd),
            "mse_ratio_vs_shannon": d_pd / d_sh,
        })

        # 3. Optimal Lloyd-Max Scalar
        lm_levels, lm_mse_an = solve_lloyd_max_gaussian(1 << K)
        lm_q = quantize_codebook(x, lm_levels)
        lm_mse_emp = float(np.mean((x - lm_q) ** 2))
        results.append({
            "K": K,
            "method": f"Lloyd-Max Optimal Scalar ({1<<K}-lvl)",
            "bpw": float(K),
            "mse_analytical": lm_mse_an,
            "mse_empirical": lm_mse_emp,
            "k_eff": effective_bits(lm_mse_an),
            "gap_bits": K - effective_bits(lm_mse_an),
            "mse_ratio_vs_shannon": lm_mse_an / d_sh,
        })

        # 4. Optimal-Clipped Uniform INT{K} (2^K symmetric levels)
        n_lvl = 1 << K
        base_unif = np.arange(n_lvl, dtype=np.float64) - (n_lvl - 1) / 2.0
        opt_delta, unif_mse_an = optimize_scale_analytical(base_unif, (0.05, 3.0))
        unif_q = quantize_codebook(x, base_unif * opt_delta)
        unif_mse_emp = float(np.mean((x - unif_q) ** 2))
        results.append({
            "K": K,
            "method": f"Uniform INT{K} (optimal clip)",
            "bpw": float(K),
            "mse_analytical": unif_mse_an,
            "mse_empirical": unif_mse_emp,
            "k_eff": effective_bits(unif_mse_an),
            "gap_bits": K - effective_bits(unif_mse_an),
            "mse_ratio_vs_shannon": unif_mse_an / d_sh,
        })

        # 5. Block-128 RTN INT{K} (FP16 scale -> +0.125 bpw)
        rtn_q = quantize_rtn_block(x, K, block_size=128)
        rtn_mse = float(np.mean((x[:rtn_q.size] - rtn_q) ** 2))
        bpw_rtn = K + 16.0 / 128.0
        results.append({
            "K": K,
            "method": f"Uniform INT{K} RTN (blk-128)",
            "bpw": bpw_rtn,
            "mse_analytical": None,
            "mse_empirical": rtn_mse,
            "k_eff": effective_bits(rtn_mse),
            "gap_bits": bpw_rtn - effective_bits(rtn_mse),
            "mse_ratio_vs_shannon": rtn_mse / shannon_distortion(bpw_rtn),
        })

        # 6. E8 Lattice (QuIP#-style spherical shell)
        e8_res = benchmark_e8_gaussian(x, K)
        results.append({
            "K": K,
            "method": f"E8 Lattice (QuIP#-style, {e8_res['exact_bpw']:.2f} bpw)",
            "bpw": e8_res["exact_bpw"],
            "mse_analytical": None,
            "mse_empirical": e8_res["mse"],
            "k_eff": e8_res["k_eff"],
            "gap_bits": e8_res["exact_bpw"] - e8_res["k_eff"],
            "mse_ratio_vs_shannon": e8_res["mse"] / shannon_distortion(e8_res["exact_bpw"]),
            "e8_details": e8_res,
        })

    # 4-bit specialized scalar formats: FP4 E2M1, MXFP4, NVFP4, NF4
    fp4_cb = fp4_e2m1_codebook()
    _, fp4_mse_an = optimize_scale_analytical(fp4_cb, (0.1, 2.0))
    fp4_scale, _ = optimize_scale_analytical(fp4_cb, (0.1, 2.0))
    fp4_mse_emp = float(np.mean((x - quantize_codebook(x, fp4_cb * fp4_scale)) ** 2))
    results.append({
        "K": 4,
        "method": "FP4 E2M1 (optimal global scale)",
        "bpw": 4.0,
        "mse_analytical": fp4_mse_an,
        "mse_empirical": fp4_mse_emp,
        "k_eff": effective_bits(fp4_mse_an),
        "gap_bits": 4.0 - effective_bits(fp4_mse_an),
        "mse_ratio_vs_shannon": fp4_mse_an / shannon_distortion(4.0),
    })

    mxfp4_q = quantize_mxfp4_block(x, block_size=32)
    mxfp4_mse = float(np.mean((x[:mxfp4_q.size] - mxfp4_q) ** 2))
    results.append({
        "K": 4,
        "method": "OCP MXFP4 (blk-32 E8M0)",
        "bpw": 4.25,
        "mse_analytical": None,
        "mse_empirical": mxfp4_mse,
        "k_eff": effective_bits(mxfp4_mse),
        "gap_bits": 4.25 - effective_bits(mxfp4_mse),
        "mse_ratio_vs_shannon": mxfp4_mse / shannon_distortion(4.25),
    })

    nvfp4_q = quantize_nvfp4_block(x, block_size=16)
    nvfp4_mse = float(np.mean((x[:nvfp4_q.size] - nvfp4_q) ** 2))
    results.append({
        "K": 4,
        "method": "NVFP4 (blk-16 FP8 E4M3)",
        "bpw": 4.5,
        "mse_analytical": None,
        "mse_empirical": nvfp4_mse,
        "k_eff": effective_bits(nvfp4_mse),
        "gap_bits": 4.5 - effective_bits(nvfp4_mse),
        "mse_ratio_vs_shannon": nvfp4_mse / shannon_distortion(4.5),
    })

    nf4_cb = nf4_codebook()
    nf4_scale, nf4_mse_an = optimize_scale_analytical(nf4_cb, (0.5, 5.0))
    nf4_mse_emp = float(np.mean((x - quantize_codebook(x, nf4_cb * nf4_scale)) ** 2))
    results.append({
        "K": 4,
        "method": "NF4 (optimal global scale)",
        "bpw": 4.0,
        "mse_analytical": nf4_mse_an,
        "mse_empirical": nf4_mse_emp,
        "k_eff": effective_bits(nf4_mse_an),
        "gap_bits": 4.0 - effective_bits(nf4_mse_an),
        "mse_ratio_vs_shannon": nf4_mse_an / shannon_distortion(4.0),
    })

    nf4_blk_q = quantize_nf4_block(x, block_size=64)
    nf4_blk_mse = float(np.mean((x[:nf4_blk_q.size] - nf4_blk_q) ** 2))
    results.append({
        "K": 4,
        "method": "NF4 (blk-64 absmax)",
        "bpw": 4.25,
        "mse_analytical": None,
        "mse_empirical": nf4_blk_mse,
        "k_eff": effective_bits(nf4_blk_mse),
        "gap_bits": 4.25 - effective_bits(nf4_blk_mse),
        "mse_ratio_vs_shannon": nf4_blk_mse / shannon_distortion(4.25),
    })

    return {"n_samples": n_samples, "results": results}


if __name__ == "__main__":
    out = run_pathway_a()
    print(f"{'K':>2} | {'Method':<36} | {'BPW':>5} | {'MSE':>10} | {'K_eff':>6} | {'Gap(b)':>6} | {'MSE/Sh':>6}")
    print("-" * 88)
    for r in out["results"]:
        mse = r["mse_analytical"] if r["mse_analytical"] is not None else r["mse_empirical"]
        print(
            f"{r['K']:>2} | {r['method']:<36} | {r['bpw']:>5.2f} | {mse:>10.6f} | "
            f"{r['k_eff']:>6.3f} | {r['gap_bits']:>6.3f} | {r['mse_ratio_vs_shannon']:>6.2f}x"
        )
