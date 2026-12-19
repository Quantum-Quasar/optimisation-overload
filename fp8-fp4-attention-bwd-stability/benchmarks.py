"""Deterministic benchmark & falsification suite for FP8/FP4 FlashAttention backward stability.

Runs six fast (<5s total on CPU) deterministic experiments:
  1. Exact FP64 tiled vs dense FlashAttention backward parity (L=256).
  2. Long-context scaling sweep (L=1K, 4K, 16K, 64K) under ±12sigma attention-sink / outliers:
       FP64 Exact vs Naive Unscaled FP8-E4M3 vs Split-Format FP8 (E4M3 fwd + E5M2 bwd)
       vs Novel `LSE-Guard-AttnBwd`.
  3. Graveyard 1: E4M3 `dP` / `dS` / `P` underflow cliff across context length L & sink sigma.
  4. Graveyard 2: FP4-E2M1 unrotated `dQ` divergence vs orthogonal WHT-rotated FP4 + LSE-Guard
     under ±0..16sigma channel/sink outliers.
  5. Graveyard 3: Un-anchored LSE overflow at high logit temperature beta = 1/tau in FP8-E4M3
     (breaks_at max(S) > ln(448) = 6.105) and FP16 (breaks_at max(S) > ln(65504) = 11.090).
  6. Graveyard 4: Long-context `dK/dV` BF16 tile accumulator drift (deterministic RTNE vs
     unbiased Stochastic Rounding) across N_b = 16..1024 query blocks (L=1K..64K).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from attention_bwd import (
    compute_grad_metrics,
    fp4_attention_backward,
    fp64_exact_attention_backward,
    fp64_tiled_flash_backward,
    generate_attention_workload,
    lse_guard_attention_backward,
    naive_fp8_e4m3_backward,
    split_fp8_e4m3_e5m2_backward,
    unanchored_lse_attention_backward,
)
from fp_formats import quantize_bf16


def run_exact_tiling_parity(seq_len: int = 256, d: int = 64, seed: int = 100) -> Dict[str, float]:
    """Verify FP64 block-tiled FlashAttention backward matches dense FP64 reference to <1e-13."""
    Q, K, V, dO, beta = generate_attention_workload(
        n_q=seq_len, n_kv=seq_len, d=d, sink_sigma=12.0, seed=seed
    )
    ref = fp64_exact_attention_backward(Q, K, V, dO, beta)
    tiled = fp64_tiled_flash_backward(Q, K, V, dO, beta, block_r=32, block_c=64)
    return compute_grad_metrics(tiled, ref)


def run_long_context_sweep(
    lengths: List[int] | None = None,
    n_q_probe: int = 16,
    d: int = 64,
    sink_sigma: float = 12.0,
    seed: int = 200,
) -> List[Dict[str, Any]]:
    """Sweep L in {1024, 4096, 16384, 65536} with ±12sigma attention sinks and channel outliers.

    Uses exact full-context attention over all L KV tokens for `n_q_probe` query rows so that
    LSE_i = log sum_{j=1}^L exp(S_ij), 1/L tail probabilities, and sink dominance are 100% exact
    at L=64K while staying fast (<3s) on CPU.
    """
    if lengths is None:
        lengths = [1024, 4096, 16384, 65536]

    rows: List[Dict[str, Any]] = []
    for idx, L in enumerate(lengths):
        Q, K, V, dO, beta = generate_attention_workload(
            n_q=n_q_probe,
            n_kv=L,
            d=d,
            sink_sigma=sink_sigma,
            n_sinks=1,
            outlier_channels=2,
            seed=seed + idx,
        )
        ref = fp64_exact_attention_backward(Q, K, V, dO, beta)
        naive = naive_fp8_e4m3_backward(Q, K, V, dO, beta, block_r=n_q_probe, block_c=512)
        split = split_fp8_e4m3_e5m2_backward(
            Q, K, V, dO, beta, block_r=n_q_probe, block_c=512, bf16_accum=True
        )
        guard = lse_guard_attention_backward(
            Q, K, V, dO, beta, block_r=n_q_probe, block_c=512, micro_block=16, bf16_accum_sr=True, seed=seed + idx
        )

        rows.append(
            {
                "L": L,
                "naive_e4m3": compute_grad_metrics(naive, ref),
                "split_fp8": compute_grad_metrics(split, ref),
                "lse_guard": compute_grad_metrics(guard, ref),
            }
        )
    return rows


def run_e4m3_dp_underflow_cliff(seed: int = 300) -> List[Dict[str, Any]]:
    """Graveyard 1: Probe exact `breaks_at` threshold of E4M3 P/dP/dS underflow vs L and sink sigma."""
    configs = [
        (256, 0.0),
        (512, 0.0),
        (1024, 0.0),
        (4096, 0.0),
        (4096, 6.0),
        (4096, 12.0),
        (16384, 12.0),
    ]
    results: List[Dict[str, Any]] = []
    for idx, (L, sigma) in enumerate(configs):
        Q, K, V, dO, beta = generate_attention_workload(
            n_q=16, n_kv=L, d=64, sink_sigma=sigma, n_sinks=1 if sigma > 0 else 0,
            outlier_channels=2 if sigma > 0 else 0, seed=seed + idx
        )
        ref = fp64_exact_attention_backward(Q, K, V, dO, beta)
        naive = naive_fp8_e4m3_backward(Q, K, V, dO, beta, block_r=16, block_c=512)
        guard = lse_guard_attention_backward(
            Q, K, V, dO, beta, block_r=16, block_c=512, micro_block=16, bf16_accum_sr=True, seed=seed + idx
        )
        m_naive = compute_grad_metrics(naive, ref)
        m_guard = compute_grad_metrics(guard, ref)
        results.append(
            {
                "L": L,
                "sink_sigma": sigma,
                "naive_p_uf": m_naive["p_uf"],
                "naive_ds_uf": m_naive["ds_uf"],
                "naive_mean_rel_l2": m_naive["mean_rel_l2"],
                "guard_p_uf": m_guard["p_uf"],
                "guard_ds_uf": m_guard["ds_uf"],
                "guard_mean_rel_l2": m_guard["mean_rel_l2"],
            }
        )
    return results


def run_fp4_unrotated_dq_sweep(
    sigmas: List[float] | None = None,
    n_q: int = 32,
    n_kv: int = 1024,
    d: int = 64,
    seed: int = 400,
) -> List[Dict[str, Any]]:
    """Graveyard 2: FP4-E2M1 unrotated `dQ` divergence vs WHT-rotated FP4 + LSE-Guard."""
    if sigmas is None:
        sigmas = [0.0, 3.0, 6.0, 9.0, 12.0, 16.0]

    results: List[Dict[str, Any]] = []
    for idx, sigma in enumerate(sigmas):
        Q, K, V, dO, beta = generate_attention_workload(
            n_q=n_q, n_kv=n_kv, d=d, sink_sigma=sigma, n_sinks=1 if sigma > 0 else 0,
            outlier_channels=2 if sigma > 0 else 0, seed=seed + idx
        )
        ref = fp64_exact_attention_backward(Q, K, V, dO, beta)
        fp4_unrot = fp4_attention_backward(
            Q, K, V, dO, beta, use_wht_rotation=False, use_lse_guard=False,
            block_r=32, block_c=256, micro_block=16, seed=seed + idx
        )
        fp4_rot = fp4_attention_backward(
            Q, K, V, dO, beta, use_wht_rotation=True, use_lse_guard=True,
            block_r=32, block_c=256, micro_block=16, seed=seed + idx
        )
        guard_fp8 = lse_guard_attention_backward(
            Q, K, V, dO, beta, block_r=32, block_c=256, micro_block=16, bf16_accum_sr=True, seed=seed + idx
        )
        m_unrot = compute_grad_metrics(fp4_unrot, ref)
        m_rot = compute_grad_metrics(fp4_rot, ref)
        m_fp8 = compute_grad_metrics(guard_fp8, ref)
        results.append(
            {
                "sigma": sigma,
                "fp4_unrot_dQ_l2": m_unrot["dQ_rel_l2"],
                "fp4_unrot_dQ_cos": m_unrot["dQ_cos"],
                "fp4_rot_dQ_l2": m_rot["dQ_rel_l2"],
                "fp4_rot_dQ_cos": m_rot["dQ_cos"],
                "fp8_guard_dQ_l2": m_fp8["dQ_rel_l2"],
                "fp8_guard_dQ_cos": m_fp8["dQ_cos"],
            }
        )
    return results


def run_unanchored_lse_temperature_sweep(
    temp_multipliers: List[float] | None = None,
    n_q: int = 32,
    n_kv: int = 256,
    d: int = 64,
    seed: int = 500,
) -> List[Dict[str, Any]]:
    """Graveyard 3: Un-anchored LSE overflow as inverse temperature beta = mult / sqrt(d) rises."""
    if temp_multipliers is None:
        temp_multipliers = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]

    base_beta = 1.0 / math.sqrt(float(d))
    Q_base, K_base, V_base, dO_base, _ = generate_attention_workload(
        n_q=n_q, n_kv=n_kv, d=d, sink_sigma=4.0, n_sinks=1, outlier_channels=1, seed=seed
    )

    results: List[Dict[str, Any]] = []
    for mult in temp_multipliers:
        beta = mult * base_beta
        max_logit = float(np.max(beta * (Q_base @ K_base.T)))
        ref = fp64_exact_attention_backward(Q_base, K_base, V_base, dO_base, beta)
        unanch_e4m3 = unanchored_lse_attention_backward(
            Q_base, K_base, V_base, dO_base, beta, exp_dtype="e4m3"
        )
        unanch_fp16 = unanchored_lse_attention_backward(
            Q_base, K_base, V_base, dO_base, beta, exp_dtype="fp16"
        )
        guard = lse_guard_attention_backward(
            Q_base, K_base, V_base, dO_base, beta, block_r=32, block_c=128, bf16_accum_sr=True, seed=seed
        )
        m_guard = compute_grad_metrics(guard, ref)
        results.append(
            {
                "temp_mult": mult,
                "max_logit": max_logit,
                "e4m3_overflows": unanch_e4m3.overflow_count,
                "e4m3_nans": unanch_e4m3.nan_count,
                "fp16_overflows": unanch_fp16.overflow_count,
                "fp16_nans": unanch_fp16.nan_count,
                "guard_overflows": guard.overflow_count,
                "guard_mean_rel_l2": m_guard["mean_rel_l2"],
            }
        )
    return results


def run_dk_dv_accumulator_sr_vs_rtne(
    lengths: List[int] | None = None,
    block_r: int = 64,
    n_kv_probe: int = 16,
    d: int = 64,
    seed: int = 600,
) -> List[Dict[str, Any]]:
    """Graveyard 4: Long-context dK/dV BF16 tile accumulation across N_b = L/B_r query blocks.

    When a KV token receives one large early gradient block (magnitude ~1.0) followed by
    N_b - 1 small coherent query blocks (each < 0.5 * ulp_bf16(1.0) = 2^-8 = 0.00390625),
    BF16 RTNE swamps 100% of the tail blocks, whereas unbiased BF16 SR recovers the true sum.
    """
    if lengths is None:
        lengths = [1024, 4096, 16384, 65536]

    results: List[Dict[str, Any]] = []
    for idx, L in enumerate(lengths):
        rng = np.random.default_rng(seed + idx)
        n_blocks = L // block_r
        # Generate per-block dK_j updates for a target KV tile of shape (n_kv_probe, d)
        # Block 0 is a sink-dominated query block (~1.0); remaining N_b-1 blocks have small
        # coherent gradient signal (~0.0015 < 0.5 * ulp_bf16(1.0) = 0.00390625).
        base_dir = rng.choice([-1.0, 1.0], size=(n_kv_probe, d)).astype(np.float64)
        first_blk = base_dir * (1.0 + 0.1 * rng.standard_normal((n_kv_probe, d)))

        acc_fp64 = first_blk.copy()
        acc_rtne = quantize_bf16(first_blk, stochastic=False)
        acc_sr = quantize_bf16(first_blk, stochastic=True, rng=rng)

        per_blk_mag = 0.0015  # strictly below 0.5 * ulp_bf16(1.0) = 2^-8 = 0.00390625
        for _ in range(1, n_blocks):
            upd = base_dir * per_blk_mag * (1.0 + 0.2 * rng.standard_normal((n_kv_probe, d)))
            acc_fp64 = acc_fp64 + upd
            acc_rtne = quantize_bf16(acc_rtne + upd, stochastic=False)
            acc_sr = quantize_bf16(acc_sr + upd, stochastic=True, rng=rng)

        ref_norm = float(np.linalg.norm(acc_fp64))
        rtne_rel_l2 = float(np.linalg.norm(acc_rtne - acc_fp64) / ref_norm)
        sr_rel_l2 = float(np.linalg.norm(acc_sr - acc_fp64) / ref_norm)
        results.append(
            {
                "L": L,
                "n_blocks": n_blocks,
                "rtne_rel_l2": rtne_rel_l2,
                "sr_rel_l2": sr_rel_l2,
                "improvement_x": rtne_rel_l2 / max(sr_rel_l2, 1e-12),
            }
        )
    return results


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    print("=== 1. FP64 Exact Tiling Parity (L=256) ===")
    print(run_exact_tiling_parity())

    print("\n=== 2. Long-Context Sweep (L=1K..64K, +/-12sigma sink) ===")
    for row in run_long_context_sweep():
        print(
            f"L={row['L']:5d} | Naive E4M3 mean_l2={row['naive_e4m3']['mean_rel_l2']:.4f} (P_uf={row['naive_e4m3']['p_uf']*100:.1f}%, dS_uf={row['naive_e4m3']['ds_uf']*100:.1f}%) "
            f"| Split FP8 mean_l2={row['split_fp8']['mean_rel_l2']:.4f} (P_uf={row['split_fp8']['p_uf']*100:.1f}%, dS_uf={row['split_fp8']['ds_uf']*100:.1f}%) "
            f"| LSE-Guard mean_l2={row['lse_guard']['mean_rel_l2']:.4f} (P_uf={row['lse_guard']['p_uf']*100:.2f}%, dS_uf={row['lse_guard']['ds_uf']*100:.2f}%)"
        )

    print("\n=== 3. Graveyard 1: E4M3 dP/dS/P Underflow Cliff ===")
    for r in run_e4m3_dp_underflow_cliff():
        print(
            f"L={r['L']:5d} sigma={r['sink_sigma']:4.1f} | Naive P_uf={r['naive_p_uf']*100:6.2f}% dS_uf={r['naive_ds_uf']*100:6.2f}% l2={r['naive_mean_rel_l2']:.4f} "
            f"| Guard P_uf={r['guard_p_uf']*100:5.2f}% dS_uf={r['guard_ds_uf']*100:5.2f}% l2={r['guard_mean_rel_l2']:.4f}"
        )

    print("\n=== 4. Graveyard 2: FP4 Unrotated dQ Divergence ===")
    for r in run_fp4_unrotated_dq_sweep():
        print(
            f"sigma={r['sigma']:4.1f} | FP4-Unrot dQ_l2={r['fp4_unrot_dQ_l2']:.4f} (cos={r['fp4_unrot_dQ_cos']:.4f}) "
            f"| FP4-WHT+Guard dQ_l2={r['fp4_rot_dQ_l2']:.4f} (cos={r['fp4_rot_dQ_cos']:.4f}) "
            f"| FP8-Guard dQ_l2={r['fp8_guard_dQ_l2']:.4f}"
        )

    print("\n=== 5. Graveyard 3: Un-anchored LSE Overflow ===")
    for r in run_unanchored_lse_temperature_sweep():
        print(
            f"beta_mult={r['temp_mult']:3.1f} max_S={r['max_logit']:6.2f} | E4M3 ovf={r['e4m3_overflows']:4d} NaN={r['e4m3_nans']:5d} "
            f"| FP16 ovf={r['fp16_overflows']:4d} NaN={r['fp16_nans']:5d} | Guard ovf={r['guard_overflows']} l2={r['guard_mean_rel_l2']:.4f}"
        )

    print("\n=== 6. Graveyard 4: dK/dV BF16 Accumulator RTNE vs SR ===")
    for r in run_dk_dv_accumulator_sr_vs_rtne():
        print(
            f"L={r['L']:5d} (N_b={r['n_blocks']:4d}) | BF16-RTNE l2={r['rtne_rel_l2']:.4f} | BF16-SR l2={r['sr_rel_l2']:.4f} | gain={r['improvement_x']:.1f}x"
        )

    print(f"\nTotal benchmark runtime: {time.perf_counter() - t0:.2f}s")
