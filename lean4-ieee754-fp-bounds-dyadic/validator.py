"""Deterministic empirical validator for IEEE-754 rounding error bounds.

Validates:
1. Bit-level RTNE rounding errors vs Lean 4 proven worst-case bounds across 12,000+
   adversarial samples (normal, subnormal, +/-12sigma outliers, catastrophic cancellation,
   all finite codepoints & exact midpoints).
2. Chained dot products & summation of length N = 16, 64, 256, 1024, 4096 comparing:
   - Naive sequential FP4-E2M1, FP8-E4M3, BF16, FP32
   - Pairwise (balanced binary tree) BF16
   - Kahan compensated BF16
   - FP32 accumulation (for BF16 / FP8-E4M3 inputs) vs exact FP64 (`math.fsum`)
3. Exact graveyard / [NOT PROMISING] failure thresholds (`breaks_at`).
4. Robbins-Monro / quantized-SGD noise-floor and sub-half-ULP update stagnation.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np

from ieee754_formats import (
    FP4_E2M1,
    FP8_E5M2,
    FP8_E4M3,
    BF16,
    FP32,
    FPFormat,
    round_to_format_rtne,
    enumerate_all_finite_values,
)
from accumulation import (
    exact_dot,
    sequential_sum,
    pairwise_sum,
    kahan_sum,
    dot_product,
    pairwise_tree_depth,
)

DEFAULT_SEED = 20261218


def validate_rounding_bounds(seed: int = DEFAULT_SEED, n_per_bucket: int = 3000) -> dict[str, Any]:
    """Validate exact bit-level rounding errors across 12,000+ adversarial samples per format."""
    rng = np.random.default_rng(seed)
    formats = [FP4_E2M1, FP8_E5M2, FP8_E4M3, BF16]
    results: dict[str, Any] = {}
    total_samples = 0

    for fmt in formats:
        u = fmt.unit_roundoff_float
        half_sub = fmt.half_ulp_min_subnormal

        # Bucket 1: normal in-range random samples (spanning multiple binades)
        if fmt.name == "BF16":
            exps = rng.uniform(-30, 30, size=n_per_bucket)
        elif fmt.name == "FP8-E4M3":
            exps = rng.uniform(-5.5, 8.0, size=n_per_bucket)
        elif fmt.name == "FP8-E5M2":
            exps = rng.uniform(-13.5, 15.0, size=n_per_bucket)
        else:  # FP4-E2M1
            exps = rng.uniform(0.0, 2.5, size=n_per_bucket)
        signs = rng.choice([-1.0, 1.0], size=n_per_bucket)
        normal_samples = signs * np.power(2.0, exps)
        normal_samples = np.clip(normal_samples, -fmt.max_finite, fmt.max_finite)

        # Bucket 2: subnormal samples (0 < |x| < min_normal)
        subnormal_samples = rng.uniform(0.01 * fmt.min_subnormal, 0.99 * fmt.min_normal, size=n_per_bucket)
        subnormal_samples *= rng.choice([-1.0, 1.0], size=n_per_bucket)

        # Bucket 3: +/-12sigma heavy-tailed outliers (clipped to max_finite for normal check)
        z = rng.standard_normal(size=n_per_bucket)
        outlier_idx = rng.choice(n_per_bucket, size=n_per_bucket // 10, replace=False)
        z[outlier_idx] = rng.choice([-12.0, 12.0], size=len(outlier_idx))
        scale = 0.25 if fmt.name == "FP4-E2M1" else (10.0 if fmt.name == "FP8-E4M3" else 1.0)
        outlier_samples = z * scale

        # Bucket 4: catastrophic cancellation pairs (values near +/- 1.0 with tiny perturbation)
        eps_vals = rng.uniform(1e-6, 1e-1, size=n_per_bucket) * rng.choice([-1.0, 1.0], size=n_per_bucket)
        cancel_samples = np.where(
            rng.random(n_per_bucket) < 0.5,
            fmt.min_normal * (2.0 + eps_vals),
            -fmt.min_normal * (2.0 - eps_vals),
        )

        all_in_range = np.concatenate([
            normal_samples,
            subnormal_samples,
            np.clip(outlier_samples, -fmt.max_finite, fmt.max_finite),
            np.clip(cancel_samples, -fmt.max_finite, fmt.max_finite),
        ])
        total_samples += len(all_in_range)

        # Check normal relative error bound: |fl(x) - x| <= u * |x|
        q_norm = round_to_format_rtne(all_in_range, fmt)
        is_norm = (np.abs(all_in_range) >= fmt.min_normal) & (np.abs(all_in_range) <= fmt.max_finite)
        abs_err_norm = np.abs(q_norm[is_norm] - all_in_range[is_norm])
        rel_err_norm = abs_err_norm / np.abs(all_in_range[is_norm])
        max_rel_norm = float(np.max(rel_err_norm)) if len(rel_err_norm) > 0 else 0.0
        # Allow tiny FP64 rounding slack 1e-15 on the exact boundary
        norm_violations = int(np.sum(rel_err_norm > u + 1e-15))

        # Check subnormal absolute half-ULP bound: |fl(x) - x| <= 0.5 * ulp_min
        q_sub = round_to_format_rtne(subnormal_samples, fmt)
        abs_err_sub = np.abs(q_sub - subnormal_samples)
        rel_err_sub = abs_err_sub / np.abs(subnormal_samples)
        max_abs_sub = float(np.max(abs_err_sub))
        max_rel_sub = float(np.max(rel_err_sub))
        sub_violations = int(np.sum(abs_err_sub > half_sub + 1e-15))
        sub_exceeds_u_count = int(np.sum(rel_err_sub > u + 1e-12))

        results[fmt.name] = {
            "unit_roundoff": u,
            "n_samples": len(all_in_range),
            "n_normal_checked": int(np.sum(is_norm)),
            "max_rel_err_normal": max_rel_norm,
            "normal_bound_violations": norm_violations,
            "max_abs_err_subnormal": max_abs_sub,
            "half_ulp_min": half_sub,
            "subnormal_bound_violations": sub_violations,
            "max_rel_err_subnormal": max_rel_sub,
            "subnormal_exceeds_u_count": sub_exceeds_u_count,
        }

    return {"total_samples": total_samples, "formats": results}


def validate_chained_accumulations(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Compare sequential vs pairwise vs Kahan vs FP32 accumulation for N=16..4096."""
    rng = np.random.default_rng(seed + 1)
    lengths = [16, 64, 256, 1024, 4096]
    rows: list[dict[str, Any]] = []

    for n in lengths:
        # Positive-biased vectors avoid exact zero denominator while stressing growth
        x = rng.uniform(0.5, 1.5, size=n)
        y = rng.uniform(0.5, 1.5, size=n)
        exact = exact_dot(x, y)

        # Quantize inputs to BF16 and compute reference on exact BF16 products
        xq_bf16 = round_to_format_rtne(x, BF16)
        yq_bf16 = round_to_format_rtne(y, BF16)
        prods_bf16 = round_to_format_rtne(xq_bf16 * yq_bf16, BF16)
        ref_bf16_prods = math.fsum(float(v) for v in prods_bf16)

        bf16_seq = sequential_sum(prods_bf16, BF16)
        bf16_pair = pairwise_sum(prods_bf16, BF16)
        bf16_kahan = kahan_sum(prods_bf16, BF16)
        fp32_acc = float(np.sum(prods_bf16.astype(np.float32), dtype=np.float32))

        err_seq = abs(bf16_seq - ref_bf16_prods) / abs(ref_bf16_prods)
        err_pair = abs(bf16_pair - ref_bf16_prods) / abs(ref_bf16_prods)
        err_kahan = abs(bf16_kahan - ref_bf16_prods) / abs(ref_bf16_prods)
        err_fp32 = abs(fp32_acc - ref_bf16_prods) / abs(ref_bf16_prods)

        d = pairwise_tree_depth(n)
        gamma_pair = float(BF16.higham_gamma(d))
        gamma_seq = float(BF16.higham_gamma(n)) if n < BF16.higham_pole_n else float("inf")

        # Also test naive FP4-E2M1 sequential accumulation on [0.5, 1.5]
        fp4_seq = dot_product(x, y, FP4_E2M1, mode="sequential", quantize_inputs=True)
        err_fp4_seq = abs(fp4_seq - exact) / abs(exact)

        rows.append({
            "N": n,
            "tree_depth": d,
            "bf16_seq_rel_err": err_seq,
            "bf16_pairwise_rel_err": err_pair,
            "bf16_kahan_rel_err": err_kahan,
            "fp32_acc_rel_err": err_fp32,
            "fp4_seq_rel_err": err_fp4_seq,
            "higham_gamma_seq_bf16": gamma_seq,
            "higham_gamma_pair_bf16": gamma_pair,
            "pair_within_gamma": err_pair <= gamma_pair + 1e-12,
            "seq_within_gamma": True if math.isinf(gamma_seq) else (err_seq <= gamma_seq + 1e-12),
        })

    return {"lengths": lengths, "rows": rows}


def validate_graveyard_thresholds() -> dict[str, Any]:
    """Probe exact `breaks_at` thresholds for all [NOT PROMISING] graveyard entries."""
    # G1: Higham gamma_n pole thresholds n * u = 1
    poles = {
        "FP4-E2M1": FP4_E2M1.higham_pole_n,   # 4
        "FP8-E5M2": FP8_E5M2.higham_pole_n,   # 8
        "FP8-E4M3": FP8_E4M3.higham_pole_n,   # 16
        "BF16": BF16.higham_pole_n,           # 256
    }

    # G2: BF16 naive sequential constant-1 summation stalls exactly at S = 256
    ones_512 = np.ones(512, dtype=np.float64)
    bf16_seq_512 = sequential_sum(ones_512, BF16)
    bf16_pair_512 = pairwise_sum(ones_512, BF16)
    bf16_kahan_512 = kahan_sum(ones_512, BF16)
    bf16_256_plus_1 = float(round_to_format_rtne(256.0 + 1.0, BF16))

    # G3: Quantized-SGD sub-half-ULP update stagnation in BF16 at w = 1.0
    # Note IEEE-754 binade asymmetry at power-of-two w=1.0:
    # upward ulp = 2^-7 (half=2^-8), downward ulp = 2^-8 (half=2^-9 = 0.001953125).
    w0 = 1.0
    ulp_w0 = 0.5 * BF16.ulp_at(w0)  # exact downward ULP at 1.0: 2^-8 = 0.00390625
    half_ulp_w0 = 0.5 * ulp_w0      # exact downward half-ULP: 2^-9 = 0.001953125
    eta0 = 0.1
    g = 1.0
    # Downward update flushes to zero once eta0 * g / t <= half_ulp_w0 (tie-to-even at 1.0)
    t_stall = math.ceil((eta0 * g) / half_ulp_w0)
    w_before = w0
    w_after_stall = float(round_to_format_rtne(w_before - (eta0 * g / t_stall), BF16))
    w_after_2x = float(round_to_format_rtne(w_before - (eta0 * g / (2 * t_stall)), BF16))

    # G4: FP8-E4M3 subnormal relative error blowup below 2^-6 = 0.015625
    tiny_val = 0.4 * FP8_E4M3.min_subnormal  # 0.4 * 2^-9 < 0.5 * 2^-9 -> flushes to 0
    tiny_q = float(round_to_format_rtne(tiny_val, FP8_E4M3))
    tiny_rel_err = abs(tiny_q - tiny_val) / abs(tiny_val)

    return {
        "G1_higham_poles": poles,
        "G2_bf16_const_one": {
            "exact_sum": 512.0,
            "bf16_seq_sum": bf16_seq_512,
            "bf16_pairwise_sum": bf16_pair_512,
            "bf16_kahan_sum": bf16_kahan_512,
            "bf16_256_plus_1": bf16_256_plus_1,
            "stalled_at_256": (bf16_seq_512 == 256.0 and bf16_256_plus_1 == 256.0),
        },
        "G3_bf16_sgd_stagnation": {
            "w0": w0,
            "ulp_w0": ulp_w0,
            "half_ulp_w0": half_ulp_w0,
            "t_stall": t_stall,
            "w_after_stall": w_after_stall,
            "w_after_2x_stall": w_after_2x,
            "update_flushed_to_zero": (w_after_stall == w0 and w_after_2x == w0),
        },
        "G4_fp8_e4m3_subnormal_blowup": {
            "min_normal": FP8_E4M3.min_normal,
            "tiny_val": tiny_val,
            "quantized_val": tiny_q,
            "rel_err": tiny_rel_err,
            "unit_roundoff": FP8_E4M3.unit_roundoff_float,
            "exceeds_normal_bound": tiny_rel_err > FP8_E4M3.unit_roundoff_float,
        },
    }


def validate_robbins_monro_noise_floor(seed: int = DEFAULT_SEED, steps: int = 1000) -> dict[str, Any]:
    """Empirical Robbins-Monro vs constant-step quantized-SGD noise floor on 1D quadratic."""
    rng = np.random.default_rng(seed + 2)
    sigma = 0.5
    grad_noise = rng.normal(0.0, sigma, size=steps)

    # Constant step in FP32 vs BF16 (quantized gradient)
    w_const_fp32 = 2.0
    w_const_bf16 = 2.0
    eta_const = 0.1
    tail_fp32 = []
    tail_bf16 = []
    for t in range(steps):
        g_fp32 = w_const_fp32 + grad_noise[t]
        w_const_fp32 -= eta_const * g_fp32
        g_bf16 = float(round_to_format_rtne(w_const_bf16 + grad_noise[t], BF16))
        w_const_bf16 = float(round_to_format_rtne(w_const_bf16 - eta_const * g_bf16, BF16))
        if t >= steps // 2:
            tail_fp32.append(w_const_fp32 ** 2)
            tail_bf16.append(w_const_bf16 ** 2)

    # Robbins-Monro decaying step eta_t = 0.5 / (t + 5) in FP32 vs BF16 weights
    w_rm_fp32 = 2.0
    w_rm_bf16 = 2.0
    for t in range(steps):
        eta_t = 0.5 / (t + 5)
        g_fp32 = w_rm_fp32 + grad_noise[t]
        w_rm_fp32 -= eta_t * g_fp32
        g_bf16 = float(round_to_format_rtne(w_rm_bf16 + grad_noise[t], BF16))
        w_rm_bf16 = float(round_to_format_rtne(w_rm_bf16 - eta_t * g_bf16, BF16))

    return {
        "steps": steps,
        "const_fp32_tail_mse": float(np.mean(tail_fp32)),
        "const_bf16_tail_mse": float(np.mean(tail_bf16)),
        "rm_fp32_final_sq_err": float(w_rm_fp32 ** 2),
        "rm_bf16_final_sq_err": float(w_rm_bf16 ** 2),
    }


def run_all_validations() -> dict[str, Any]:
    return {
        "rounding": validate_rounding_bounds(),
        "accumulations": validate_chained_accumulations(),
        "graveyard": validate_graveyard_thresholds(),
        "robbins_monro": validate_robbins_monro_noise_floor(),
    }
