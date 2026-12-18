"""
Deterministic Benchmark Suite for Subquadratic Kernelized Attention:
  1. Sharp Needle-in-a-Haystack (NIAH) across beta in {1, 4, 8, 12}
  2. SA-FMM-Attn Subquadratic Exact-Key Fraction Scaling across L in {256, 512, 1024}
  3. FAVOR+ Empirical vs Theoretical Variance Explosion check
  4. Causal Decoding & Streaming Prefix-Sum Drift / Overflow check
  5. H100 & B200 FlashAttention-3 Tensor-Core Roofline Crossover L*
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List, Tuple

import numpy as np

from .attention_methods import (
    _sample_orthogonal_gaussian,
    causal_linear_attention_log_stabilized,
    causal_linear_attention_naive,
    exact_softmax_attention,
    favor_plus_attention,
    favor_plus_kernel_variance_theoretical,
    fmm_1d_tree_attention,
    hedgehog_attention,
    hyper_attention,
    rc_hyper_hedgehog_attention,
    sa_fmm_attention,
)
from .roofline_model import run_roofline_sweep


def make_niah_workload(
    L: int = 512,
    d: int = 64,
    beta: float = 8.0,
    num_clusters: int = 8,
    num_needles: int = 16,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Construct a realistic clustered KV-cache + 1-token Needle-in-a-Haystack workload."""
    rng = np.random.default_rng(seed)

    centers = rng.standard_normal((num_clusters, d))
    centers /= np.linalg.norm(centers, axis=-1, keepdims=True)
    bg_scale = (d ** 0.25) * 0.65
    centers *= bg_scale

    assign_q = rng.integers(0, num_clusters, size=L)
    assign_k = rng.integers(0, num_clusters, size=L)
    Q = centers[assign_q] + rng.normal(0.0, 0.08 * bg_scale, size=(L, d))
    K = centers[assign_k] + rng.normal(0.0, 0.08 * bg_scale, size=(L, d))
    V = rng.standard_normal((L, d)) * 0.5

    needle_pairs: List[Tuple[int, int]] = []
    target_norm = math.sqrt(beta) * (d ** 0.25)

    for idx in range(num_needles):
        q_pos = (idx * (L // num_needles)) % L
        k_pos = (q_pos + L // 2 + idx * 3) % L
        u = rng.standard_normal(d)
        u /= np.linalg.norm(u)
        Q[q_pos] = u * target_norm
        K[k_pos] = u * target_norm
        v_needle = rng.standard_normal(d)
        v_needle = (v_needle / np.linalg.norm(v_needle)) * 3.0
        V[k_pos] = v_needle
        needle_pairs.append((q_pos, k_pos))

    return Q, K, V, needle_pairs


def _rel_l2_error(approx: np.ndarray, exact: np.ndarray) -> float:
    denom = float(np.linalg.norm(exact))
    if denom < 1e-15:
        return 0.0
    return float(np.linalg.norm(approx - exact) / denom)


def _needle_recall(
    approx: np.ndarray,
    exact: np.ndarray,
    needle_pairs: List[Tuple[int, int]],
    cos_threshold: float = 0.95,
) -> float:
    hits = 0
    for q_pos, _ in needle_pairs:
        a = approx[q_pos]
        e = exact[q_pos]
        na = float(np.linalg.norm(a))
        ne = float(np.linalg.norm(e))
        if na > 1e-12 and ne > 1e-12:
            cos = float(np.dot(a, e) / (na * ne))
            if cos >= cos_threshold:
                hits += 1
    return hits / float(max(len(needle_pairs), 1))


def run_niah_benchmark(
    betas: Tuple[float, ...] = (1.0, 4.0, 8.0, 12.0),
    L: int = 512,
    d: int = 64,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Run all attention methods across beta in {1, 4, 8, 12} on NIAH."""
    rows = []
    for beta in betas:
        Q, K, V, needle_pairs = make_niah_workload(L=L, d=d, beta=beta, seed=seed)
        O_exact, W_exact = exact_softmax_attention(Q, K, V, causal=False, return_weights=True)
        needle_mass = float(np.mean([W_exact[qp, kp] for qp, kp in needle_pairs]))

        O_favor = favor_plus_attention(Q, K, V, num_features=256, causal=False, seed=seed)
        O_hedge = hedgehog_attention(Q, K, V, rank=64, causal=False, seed=seed)
        O_hyper = hyper_attention(Q, K, V, block_size=64, num_samples=64, num_bits=12, seed=seed)
        O_fmm1d = fmm_1d_tree_attention(Q, K, V, leaf_size=32, near_blocks=1)
        O_safmm, safmm_stats = sa_fmm_attention(
            Q, K, V, leaf_size=16, multipole_tol=0.55, mass_eps=1e-4, return_stats=True
        )
        O_rchh = rc_hyper_hedgehog_attention(Q, K, V, heavy_hitter_k=32, block_size=32)

        q_idx = [qp for qp, _ in needle_pairs]
        methods = {
            "favor_plus": O_favor,
            "hedgehog": O_hedge,
            "hyper_attn": O_hyper,
            "fmm_1d": O_fmm1d,
            "sa_fmm": O_safmm,
            "rc_hyper_hedgehog": O_rchh,
        }

        row: Dict[str, object] = {
            "beta": beta,
            "exact_needle_mass": round(needle_mass, 4),
            "sa_fmm_exact_frac": round(safmm_stats["exact_fraction"], 4),
            "sa_fmm_avg_mp_nodes": round(safmm_stats["avg_multipole_nodes_per_query"], 2),
        }
        for name, O_m in methods.items():
            row[f"{name}_rel_l2"] = round(_rel_l2_error(O_m, O_exact), 5)
            row[f"{name}_needle_l2"] = round(_rel_l2_error(O_m[q_idx], O_exact[q_idx]), 5)
            row[f"{name}_needle_recall"] = round(_needle_recall(O_m, O_exact, needle_pairs), 4)
        rows.append(row)
    return rows


def run_safmm_scaling_benchmark(
    seq_lengths: Tuple[int, ...] = (256, 512, 1024),
    beta: float = 12.0,
    d: int = 64,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Verify SA-FMM-Attn subquadratic exact-key evaluation fraction shrinks with L."""
    rows = []
    for L in seq_lengths:
        Q, K, V, needle_pairs = make_niah_workload(L=L, d=d, beta=beta, num_needles=16, seed=seed)
        O_exact, _ = exact_softmax_attention(Q, K, V, causal=False)
        O_safmm, stats = sa_fmm_attention(
            Q, K, V, leaf_size=16, multipole_tol=0.55, mass_eps=1e-4, return_stats=True
        )
        rows.append({
            "L": L,
            "exact_fraction": round(stats["exact_fraction"], 4),
            "avg_exact_keys": round(stats["avg_exact_keys_per_query"], 2),
            "avg_mp_nodes": round(stats["avg_multipole_nodes_per_query"], 2),
            "rel_l2": round(_rel_l2_error(O_safmm, O_exact), 5),
            "needle_recall": round(_needle_recall(O_safmm, O_exact, needle_pairs), 4),
        })
    return rows


def run_favor_variance_benchmark(
    betas: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 12.0),
    d: int = 64,
    m: int = 256,
    trials: int = 200,
    seed: int = 123,
) -> List[Dict[str, float]]:
    """Verify exact theoretical FAVOR+ relative variance explosion (exp(4*beta) - 1) / m."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)
    results = []

    for beta in betas:
        norm_val = math.sqrt(beta) * (d ** 0.25)
        q = u * norm_val
        k = u * norm_val
        theo_rel_var = favor_plus_kernel_variance_theoretical(q, k, m)
        true_k = math.exp(beta)

        qs = q * (d ** -0.25)
        ks = k * (d ** -0.25)
        sq = 0.5 * (float(np.sum(qs * qs)) + float(np.sum(ks * ks)))
        ests = np.zeros(trials, dtype=np.float64)
        for t in range(trials):
            W = rng.standard_normal((m, d))
            proj = W @ (qs + ks) - sq
            ests[t] = float(np.mean(np.exp(proj)))
        emp_rel_var = float(np.var(ests) / (true_k ** 2))
        emp_mean_ratio = float(np.mean(ests) / true_k)
        results.append({
            "beta": beta,
            "theo_rel_var": theo_rel_var,
            "emp_rel_var": emp_rel_var,
            "emp_mean_over_true": round(emp_mean_ratio, 4),
        })
    return results


def run_causal_stability_benchmark(
    seq_lengths: Tuple[int, ...] = (512, 1024),
    betas: Tuple[float, ...] = (1.0, 4.0, 8.0, 12.0, 20.0),
    d: int = 32,
    m: int = 64,
    seed: int = 7,
) -> List[Dict[str, object]]:
    """Compare naive FP16/FP32 causal FAVOR+ prefix sum (overflows at high beta)
    vs log-space stabilized causal prefix-sum (zero overflow, <1e-11 parity with FP64).
    """
    rng = np.random.default_rng(seed)
    omega = _sample_orthogonal_gaussian(m, d, rng)
    rows = []

    for L in seq_lengths:
        for beta in betas:
            Q = rng.standard_normal((L, d))
            Q = Q / np.linalg.norm(Q, axis=-1, keepdims=True) * (math.sqrt(beta) * (d ** 0.25))
            K = rng.standard_normal((L, d))
            K = K / np.linalg.norm(K, axis=-1, keepdims=True) * (math.sqrt(beta) * (d ** 0.25))
            V = rng.standard_normal((L, d))

            _, naive_fp16_bad = causal_linear_attention_naive(Q, K, V, omega, dtype=np.float16)
            _, naive_fp32_bad = causal_linear_attention_naive(Q, K, V, omega, dtype=np.float32)
            O_stab, stab_bad = causal_linear_attention_log_stabilized(Q, K, V, omega)

            O_ref_fp64, ref_bad = causal_linear_attention_naive(Q, K, V, omega, dtype=np.float64)
            if not ref_bad:
                stab_parity = _rel_l2_error(O_stab, O_ref_fp64)
            else:
                stab_parity = 0.0

            rows.append({
                "L": L,
                "beta": beta,
                "naive_fp16_nonfinite": naive_fp16_bad,
                "naive_fp32_nonfinite": naive_fp32_bad,
                "naive_fp64_nonfinite": ref_bad,
                "log_stab_nonfinite": stab_bad,
                "log_stab_rel_l2_vs_fp64": float(f"{stab_parity:.3e}"),
            })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print("=== 1. Sharp NIAH Benchmark (L=512, d=64) ===")
    for r in run_niah_benchmark():
        print(json.dumps(r))

    print("\n=== 2. SA-FMM-Attn Subquadratic Scaling (beta=12) ===")
    for r in run_safmm_scaling_benchmark():
        print(json.dumps(r))

    print("\n=== 3. FAVOR+ Variance Explosion ===")
    for r in run_favor_variance_benchmark():
        print(json.dumps(r))

    print("\n=== 4. Causal Prefix-Sum Numerical Stability ===")
    for r in run_causal_stability_benchmark():
        print(json.dumps(r))

    print("\n=== 5. H100 & B200 FA3 Roofline Crossover L* ===")
    roof = run_roofline_sweep()
    for hw_name, data in roof.items():
        print(f"Hardware: {hw_name} | Crossovers L*: {data['crossovers']}")
        for row in data["rows"]:
            print("  ", row)

    print(f"\nCompleted in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
